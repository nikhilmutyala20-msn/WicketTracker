import os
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
def health(): return {"status": "ok", "service": "Wicket Tracker API"}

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
def me(user: User = Depends(get_current_user)): return user

@app.post("/api/matches", response_model=MatchOut, status_code=201)
def create_match(payload: MatchIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    match = Match(**payload.model_dump(), owner_id=user.id)
    db.add(match); db.commit(); db.refresh(match)
    return match

@app.get("/api/matches", response_model=list[MatchOut])
def list_matches(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return db.query(Match).filter(Match.owner_id == user.id).order_by(Match.created_at.desc()).all()

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads")); UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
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
    return {"message": "Video uploaded", "filename": file.filename, "stored_as": safe_name, "bytes": size, "analysis_status": "uploaded_pending_ocr"}

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
