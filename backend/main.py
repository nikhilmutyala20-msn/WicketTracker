import asyncio, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from .database import Base, engine, get_db
from .models import User, Match
from .schemas import RegisterIn, LoginIn, UserOut, TokenOut, MatchIn, MatchOut
from .security import hash_password, verify_password, create_access_token, get_current_user

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Wicket Tracker API", version="1.0.0")

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Wicket Tracker API"}

@app.post("/api/auth/register", response_model=UserOut, status_code=201)
def register(payload: RegisterIn, db: Session = Depends(get_db)):
    email = payload.email.lower().strip()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = User(name=payload.name.strip(), email=email, hashed_password=hash_password(payload.password))
    db.add(user); db.commit(); db.refresh(user)
    return user

@app.post("/api/auth/login", response_model=TokenOut)
def login(payload: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower().strip()).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return {"access_token": create_access_token(user.id), "token_type": "bearer"}

@app.get("/api/auth/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user

@app.post("/api/matches", response_model=MatchOut, status_code=201)
def create_match(payload: MatchIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    match = Match(**payload.model_dump(), owner_id=user.id)
    db.add(match); db.commit(); db.refresh(match)
    return match

@app.get("/api/matches", response_model=list[MatchOut])
def list_matches(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return db.query(Match).filter(Match.owner_id == user.id).order_by(Match.created_at.desc()).all()

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR = Path("outputs")
JOBS_DIR = OUTPUTS_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

def _run_analysis_pipeline(video_path: Path, job_dir: Path, original_filename: str, user_id: int, size: int) -> dict:
    job_dir.mkdir(parents=True, exist_ok=True)
    job_id = job_dir.name
    pitch_model = Path("models/pitch_detector/best.pt")
    ball_model = Path("models/ball_detector/ball_detector.pt")
    traj_script = Path("delivery-analyzer/trajectories_v2.py")
    heat_script = Path("delivery-analyzer/heatmaps_v2.py")
    if not pitch_model.exists() or not ball_model.exists():
        summary = {"job_id": job_id, "user_id": user_id, "filename": original_filename, "stored_as": video_path.name, "bytes": size, "created_at": datetime.now(timezone.utc).isoformat(), "analysis_status": "error", "delivery": {}, "charts": {}, "error": "YOLO model weights missing under models/."}
        (job_dir / "job_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    log_path = job_dir / "job.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        traj_cmd = [sys.executable, str(traj_script), "--video", str(video_path), "--pitch-model", str(pitch_model), "--ball-model", str(ball_model), "--out-dir", str(job_dir)]
        traj_res = subprocess.run(traj_cmd, stdout=log_file, stderr=subprocess.STDOUT)
        deliveries_file = job_dir / "deliveries.json"
        if deliveries_file.exists() and heat_script.exists():
            subprocess.run([sys.executable, str(heat_script), str(deliveries_file), "-o", str(job_dir / "analytics")], stdout=log_file, stderr=subprocess.STDOUT)
    for mp4 in job_dir.glob("*_overlay.mp4"):
        mp4.unlink(missing_ok=True)
    delivery = {}
    deliveries_file = job_dir / "deliveries.json"
    if deliveries_file.exists():
        try:
            data = json.loads(deliveries_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                delivery = data[0]
        except Exception:
            pass
    analytics_dir = job_dir / "analytics"
    (analytics_dir / "pitch_map_3d.png").unlink(missing_ok=True)
    charts = {}
    for key, fname in [("density", "heatmap_density.png"), ("zone_matrix", "zone_matrix_6x5.png")]:
        if (analytics_dir / fname).exists():
            charts[key] = f"/outputs/jobs/{job_id}/analytics/{fname}"
    status = delivery.get("status") or ("completed" if traj_res.returncode == 0 else "error")
    err_text = None
    if traj_res.returncode != 0 and log_path.exists():
        err_text = log_path.read_text(encoding="utf-8", errors="ignore")[-500:]
    summary = {"job_id": job_id, "user_id": user_id, "filename": original_filename, "stored_as": video_path.name, "bytes": size, "created_at": datetime.now(timezone.utc).isoformat(), "analysis_status": status, "delivery": delivery, "charts": charts, "error": err_text}
    (job_dir / "job_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

@app.post("/api/videos/upload")
async def upload_video(file: UploadFile = File(...), user: User = Depends(get_current_user)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Only MP4, MOV and MKV files are supported")
    safe_name = f"user{user.id}_{os.urandom(8).hex()}{suffix}"
    destination = UPLOAD_DIR / safe_name
    size = 0
    try:
        with destination.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > 500 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Video exceeds 500 MB")
                out.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    job_id = Path(safe_name).stem
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    initial = {"job_id": job_id, "user_id": user.id, "filename": file.filename or safe_name, "stored_as": safe_name, "bytes": size, "created_at": datetime.now(timezone.utc).isoformat(), "analysis_status": "processing", "delivery": {}, "charts": {}, "error": None}
    (job_dir / "job_summary.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
    asyncio.create_task(asyncio.to_thread(_run_analysis_pipeline, destination, job_dir, file.filename or safe_name, user.id, size))
    return initial

@app.get("/api/videos/jobs/{job_id}")
def get_video_job(job_id: str, user: User = Depends(get_current_user)):
    if not job_id.startswith(f"user{user.id}_"):
        raise HTTPException(status_code=403, detail="Access denied")
    job_dir = JOBS_DIR / job_id
    summary_file = job_dir / "job_summary.json"
    if not summary_file.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    log_path = job_dir / "job.log"
    if data.get("analysis_status") == "processing" and log_path.exists():
        lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if lines:
            data["progress"] = lines[-1][-120:]
    return data

@app.get("/api/videos/jobs")
def list_video_jobs(user: User = Depends(get_current_user)):
    prefix = f"user{user.id}_"
    jobs = []
    for summary_file in JOBS_DIR.glob(f"{prefix}*/job_summary.json"):
        try:
            jobs.append(json.loads(summary_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    jobs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return jobs

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
