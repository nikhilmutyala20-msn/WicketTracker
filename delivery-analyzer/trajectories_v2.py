#!/usr/bin/env python3
"""
cricket_pitching_point.py
=========================
Ball trajectory + vertical-velocity pitching-point detector + MCC-compliant
pitch-heatmap extractor for single-view broadcast delivery clips.

Uses ONLY the two existing YOLO models (pitch_detector.pt, ball_detector.pt)
plus OpenCV / NumPy / SciPy.  No new ML models.

Usage
-----
python trajectories_de2d4044.py --video clip.mp4 \
    --pitch-model pitch_detector.pt --ball-model ball_detector.pt \
    --out-dir out [--debug] [--batter-end top|bottom] [--far-ratio 0.45]
    [--start N --end M] [--ref-frame K]

Outputs (in --out-dir):
    <stem>_overlay.mp4   broadcast-style overlay (only drawn when status == ok)
    <stem>_debug.mp4     optional debug rendering (--debug)
    <stem>_heatmap.json  tagged MCC heatmap data
    deliveries.json      combined manifest list of all processed clips

Assumptions you may need to tune (all are CLI flags / Cfg fields)
-----------------------------------------------------------------
* pitch_detector's box spans stump-to-stump (Y 0 .. 20.12 m) and full width.
* --batter-end : which end of the pitch is the batter's end in the IMAGE
  ("top" = camera behind the bowler, the usual end-on view).
* --far-ratio  : far-end width / near-end width of the pitch trapezoid used
  as the fallback and as the search prior for crease detection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from scipy.stats import theilslopes

# --------------------------------------------------------------------------
# MCC constants (Laws 6, 7, 8)
# --------------------------------------------------------------------------
PITCH_HALF_W = 1.524          # Law 6: 3.05 m wide
PITCH_LEN = 20.12             # Law 6: 22 yards
STUMP_HALF_W = 0.1143         # Law 8: 0.2286 m total width
STUMP_H = 0.711               # Law 8
MCC_CREASE_CORNERS_M = np.array([
    [-1.3208, 18.8976],       # Bowler's popping crease x Left return crease
    [+1.3208, 18.8976],       # Bowler's popping crease x Right return crease
    [+1.3208,  1.2192],       # Batter's popping crease x Right return crease
    [-1.3208,  1.2192],       # Batter's popping crease x Left return crease
], dtype=np.float32)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


@dataclass
class Cfg:
    # detectors
    ball_conf: float = 0.15
    pitch_conf: float = 0.25
    # step 1
    jump_tol: float = 0.20
    orb_min_inliers: int = 15
    mask_pad: float = 0.40
    batter_end: str = "top"
    far_ratio: float = 0.45
    # step 2
    corridor_pad: float = 0.15
    max_w_ratio: float = 0.08
    motion_thr: float = 6.0
    # step 3
    max_miss: int = 3
    max_spawn: int = 8
    gate_base: float = 14.0       # px at 700 px pitch height
    gate_speed: float = 0.45
    gate_miss: float = 18.0
    max_step_frac: float = 0.25
    reverse_tol_frac: float = 0.03
    speed_ms: Tuple[float, float] = (12.0, 90.0)
    jitter_lambda: float = 0.25
    reverse_zone_m: float = 2.5
    # step 4
    rescue_win: int = 40
    diff_thr: int = 15
    # step 5
    outlier_px: float = 10.0
    min_points: int = 5
    resid_frac: float = 0.012
    full_toss_ratio: float = 1.25


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def norm_H(H):
    return H / H[2, 2]


def to_pt(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def proj(M, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, M.astype(np.float64)).reshape(-1, 2)


def box_corners(b):
    x1, y1, x2, y2 = b
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------
def run_detectors(frames, pitch_path, ball_path, cfg):
    from ultralytics import YOLO
    pm, bm = YOLO(pitch_path), YOLO(ball_path)
    names = bm.names if hasattr(bm, "names") else {}
    ball_cls = [k for k, v in names.items() if "ball" in str(v).lower()] or None
    raw_pitch = np.full((len(frames), 4), np.nan, np.float64)
    raw_ball: List[np.ndarray] = []
    for i, f in enumerate(frames):
        r = pm.predict(f, conf=cfg.pitch_conf, verbose=False)[0]
        if len(r.boxes):
            k = int(r.boxes.conf.argmax())
            raw_pitch[i] = r.boxes.xyxy[k].cpu().numpy()
        r = bm.predict(f, conf=cfg.ball_conf, verbose=False)[0]
        xy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        cl = r.boxes.cls.cpu().numpy().astype(int)
        keep = np.ones(len(cf), bool) if ball_cls is None else np.isin(cl, ball_cls)
        raw_ball.append(np.hstack([xy[keep], cf[keep, None]]) if keep.any()
                        else np.zeros((0, 5)))
    return raw_pitch, raw_ball


# --------------------------------------------------------------------------
# STEP 1a: pitch-box smoothing
# --------------------------------------------------------------------------
def reject_and_interp(raw, cfg):
    """Reject single-frame jumps (>20% size/position), interpolate gaps."""
    N = len(raw)
    valid = ~np.isnan(raw).any(1)
    if not valid.any():
        raise RuntimeError("pitch_detector found no pitch in any frame")
    med = np.median(raw[valid], 0)
    vidx = np.where(valid)[0]
    seed = vidx[np.argmin(np.abs(raw[vidx] - med).sum(1))]
    ok = np.zeros(N, bool)
    ok[seed] = True

    def walk(order):
        last, li = raw[seed], seed
        for i in order:
            if not valid[i]:
                continue
            b, gap = raw[i], abs(i - li)
            tol = cfg.jump_tol * min(gap, 3)
            w, h = last[2] - last[0], last[3] - last[1]
            bw, bh = b[2] - b[0], b[3] - b[1]
            dcx = abs((b[0] + b[2]) / 2 - (last[0] + last[2]) / 2)
            dcy = abs((b[1] + b[3]) / 2 - (last[1] + last[3]) / 2)
            if dcx > tol * w or dcy > tol * h or abs(bw - w) > tol * w or abs(bh - h) > tol * h:
                continue
            ok[i] = True
            last, li = b, i
    walk(range(seed + 1, N))
    walk(range(seed - 1, -1, -1))
    idx = np.where(ok)[0]
    out = np.stack([np.interp(np.arange(N), idx, raw[idx, c]) for c in range(4)], 1)
    return out, ok


def smooth_boxes(boxes):
    m = median_filter(boxes, size=(5, 1), mode="nearest")

    def ema(a, al=0.6):
        f, b = a.copy(), a.copy()
        for i in range(1, len(a)):
            f[i] = al * a[i] + (1 - al) * f[i - 1]
        for i in range(len(a) - 2, -1, -1):
            b[i] = al * a[i] + (1 - al) * b[i + 1]
        return 0.5 * (f + b)
    return ema(m)


# --------------------------------------------------------------------------
# STEP 1b: stabilisation (ORB + RANSAC homography chain)
# --------------------------------------------------------------------------
def orb_features(grays, boxes, cfg):
    orb = cv2.ORB_create(2000)
    kps, dess = [], []
    for g, b in zip(grays, boxes):
        mask = np.full(g.shape, 255, np.uint8)
        w, h = b[2] - b[0], b[3] - b[1]
        x1, y1 = int(max(0, b[0] - cfg.mask_pad * w)), int(max(0, b[1] - cfg.mask_pad * h))
        x2, y2 = int(b[2] + cfg.mask_pad * w), int(b[3] + cfg.mask_pad * h)
        mask[y1:y2, x1:x2] = 0          # mask players / central pitch region
        kp, de = orb.detectAndCompute(g, mask)
        kps.append(kp)
        dess.append(de)
    return kps, dess


def consecutive_H(kps, dess, boxes, cfg):
    """Hc[i] maps frame i -> frame i-1."""
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    N = len(kps)
    Hc = [np.eye(3)] * N
    inl = [0] * N
    for i in range(1, N):
        H = None
        if dess[i] is not None and dess[i - 1] is not None:
            m = sorted(bf.match(dess[i], dess[i - 1]), key=lambda x: x.distance)[:500]
            if len(m) >= 15:
                src = np.float32([kps[i][x.queryIdx].pt for x in m])
                dst = np.float32([kps[i - 1][x.trainIdx].pt for x in m])
                Hh, mk = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                if Hh is not None and mk is not None and int(mk.sum()) >= cfg.orb_min_inliers:
                    sc = math.sqrt(abs(np.linalg.det(Hh[:2, :2])))
                    if np.isfinite(Hh).all() and 0.7 < sc < 1.4:
                        H, inl[i] = norm_H(Hh), int(mk.sum())
        if H is None:     # fallback: smoothed pitch_box alignment
            H = norm_H(cv2.getPerspectiveTransform(box_corners(boxes[i]), box_corners(boxes[i - 1])).astype(np.float64))
        Hc[i] = H
    return Hc, inl


def chain_to_ref(Hc, ref):
    N = len(Hc)
    Hr = [None] * N
    Hr[ref] = np.eye(3)
    for i in range(ref + 1, N):
        Hr[i] = norm_H(Hr[i - 1] @ Hc[i])
    for i in range(ref - 1, -1, -1):
        Hr[i] = norm_H(Hr[i + 1] @ np.linalg.inv(Hc[i + 1]))
    return Hr


# --------------------------------------------------------------------------
# STEP 1c: MCC pitch homography (crease snapping, trapezoid fallback)
# --------------------------------------------------------------------------
def _seg_line_dist(p, a, b):
    d = b - a
    n = np.hypot(*d) + 1e-9
    return abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n


def _intersect(l1, l2):
    def hom(l):
        vx, vy, x0, y0 = [float(v) for v in l]
        p, q = np.array([x0, y0, 1.0]), np.array([x0 + vx, y0 + vy, 1.0])
        return np.cross(p, q)
    c = np.cross(hom(l1), hom(l2))
    return None if abs(c[2]) < 1e-9 else np.array([c[0] / c[2], c[1] / c[2]])


def detect_crease_corners(frame, box, H0m2i, cfg):
    """Return 4 image corners ordered like MCC_CREASE_CORNERS_M, or None."""
    exp = proj(H0m2i, MCC_CREASE_CORNERS_M)         # expected corners [BL,BR,tR,tL]
    x1, y1, x2, y2 = [int(v) for v in box]
    pw, ph = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - int(.1 * pw)), max(0, y1 - int(.1 * ph))
    X2, Y2 = min(frame.shape[1], x2 + int(.1 * pw)), min(frame.shape[0], y2 + int(.1 * ph))
    crop = frame[Y1:Y2, X1:X2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    vthr = float(np.clip(np.percentile(hsv[..., 2], 94), 150, 230))
    white = cv2.inRange(hsv, (0, 0, int(vthr)), (180, 70, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(white, 50, 150)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, 30, minLineLength=max(15, int(.10 * min(pw, ph))), maxLineGap=12)
    if segs is None:
        return None
    segs = segs.reshape(-1, 4).astype(np.float64) + np.array([X1, Y1, X1, Y1])
    lines_def = [("pop_bowl", exp[0], exp[1], 0.06 * ph),
                 ("pop_bat", exp[3], exp[2], 0.06 * ph),
                 ("ret_left", exp[0], exp[3], 0.07 * pw),
                 ("ret_right", exp[1], exp[2], 0.07 * pw)]
    fitted = {}
    for name, a, b, tol in lines_def:
        ea = (b - a) / (np.hypot(*(b - a)) + 1e-9)
        pts = []
        for s in segs:
            p, q = s[:2], s[2:]
            d = (q - p) / (np.hypot(*(q - p)) + 1e-9)
            ang = math.degrees(math.acos(min(1.0, abs(float(d @ ea)))))
            if ang > 12:
                continue
            if _seg_line_dist(p, a, b) < tol and _seg_line_dist(q, a, b) < tol:
                pts += [p, q]
        if len(pts) < 4:
            return None
        fitted[name] = cv2.fitLine(np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    corners = [_intersect(fitted["pop_bowl"], fitted["ret_left"]),
               _intersect(fitted["pop_bowl"], fitted["ret_right"]),
               _intersect(fitted["pop_bat"], fitted["ret_right"]),
               _intersect(fitted["pop_bat"], fitted["ret_left"])]
    if any(c is None for c in corners):
        return None
    corners = np.float32(corners)
    if (np.abs(corners - exp) > np.array([.25 * pw, .25 * ph])).any():
        return None
    return corners


def build_pitch_homography(frame_ref, box, cfg):
    x1, y1, x2, y2 = box
    cx, nw = (x1 + x2) / 2, x2 - x1
    fw = cfg.far_ratio * nw
    hw, L = PITCH_HALF_W, PITCH_LEN
    if cfg.batter_end == "top":
        img = [(cx - fw / 2, y1), (cx + fw / 2, y1), (cx + nw / 2, y2), (cx - nw / 2, y2)]
        met = [(-hw, 0), (hw, 0), (hw, L), (-hw, L)]
    else:   # batter at the bottom; view from batter's end => X axis flips
        img = [(cx - fw / 2, y1), (cx + fw / 2, y1), (cx + nw / 2, y2), (cx - nw / 2, y2)]
        met = [(hw, L), (-hw, L), (-hw, 0), (hw, 0)]
    H0 = cv2.getPerspectiveTransform(np.float32(met), np.float32(img)).astype(np.float64)   # metric->image
    corners = detect_crease_corners(frame_ref, box, H0, cfg)
    detected = corners is not None
    if not detected:
        corners = proj(H0, MCC_CREASE_CORNERS_M)           # calibrated trapezoid fallback
    H_i2m = cv2.getPerspectiveTransform(np.float32(corners), MCC_CREASE_CORNERS_M).astype(np.float64)
    return dict(H_i2m=H_i2m, H_m2i=np.linalg.inv(H_i2m), corners=np.float32(corners), crease_detected=detected)


# --------------------------------------------------------------------------
# Context object
# --------------------------------------------------------------------------
class Ctx:
    pass


def build_diffs(grays, Hc):
    N = len(grays)
    h, w = grays[0].shape
    fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    Dp, Dn = [None] * N, [None] * N
    for i in range(N):
        if i > 0:
            wp = cv2.warpPerspective(grays[i - 1], Hc[i], (w, h), flags=fl, borderMode=cv2.BORDER_REPLICATE)
            Dp[i] = cv2.absdiff(grays[i], wp)
        if i < N - 1:
            wn = cv2.warpPerspective(grays[i + 1], np.linalg.inv(Hc[i + 1]), (w, h), flags=fl, borderMode=cv2.BORDER_REPLICATE)
            Dn[i] = cv2.absdiff(grays[i], wn)
    return Dp, Dn


def motion_mask(ctx, i, thr):
    a, b = ctx.Dp[i], ctx.Dn[i]
    if a is None:
        m = b > thr
    elif b is None:
        m = a > thr
    else:
        m = (a > thr) & (b > thr)         # 3-frame temporal difference
    return m.astype(np.uint8) * 255


def metric_of(ctx, x, y):
    return to_pt(ctx.H_i2m, x, y)


def local_pitch_width(ctx, i, cx, cy):
    G = ctx.H_i2m @ ctx.Hr[i]
    _, Y = to_pt(G, cx, cy)
    Y = float(np.clip(Y, 0, PITCH_LEN))
    p = proj(np.linalg.inv(G), [(-PITCH_HALF_W, Y), (PITCH_HALF_W, Y)])
    return float(np.hypot(*(p[1] - p[0])))


# --------------------------------------------------------------------------
# STEP 2: candidate filtering
# --------------------------------------------------------------------------
@dataclass
class Cand:
    i: int
    fx: float
    fy: float
    w: float
    h: float
    conf: float
    src: str
    x: float = 0.0
    y: float = 0.0


def make_cand(ctx, i, cx, cy, w, h, conf, src):
    x, y = to_pt(ctx.Hr[i], cx, cy)
    return Cand(i, cx, cy, w, h, conf, src, x, y)


def filter_candidates(ctx, raw_ball, cfg):
    out = [[] for _ in range(ctx.N)]
    for i, dets in enumerate(raw_ball):
        b = ctx.boxes[i]
        bw, bh = b[2] - b[0], b[3] - b[1]
        gx1, gx2 = b[0] - cfg.corridor_pad * bw, b[2] + cfg.corridor_pad * bw
        gy1, gy2 = b[1] - cfg.corridor_pad * bh, b[3] + cfg.corridor_pad * bh
        D = ctx.Dp[i] if ctx.Dp[i] is not None else ctx.Dn[i]
        for d in dets:
            x1, y1, x2, y2, cf = d
            w, h = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if w <= 0 or h <= 0 or not (gx1 <= cx <= gx2 and gy1 <= cy <= gy2):
                continue                                                  # (a) corridor
            if not 0.5 <= w / h <= 2.0:
                continue                                                  # (b) aspect
            if w > cfg.max_w_ratio * local_pitch_width(ctx, i, cx, cy):
                continue                                                  # (b) scale
            roi = D[max(0, int(y1) - 2):int(y2) + 3, max(0, int(x1) - 2):int(x2) + 3]
            if roi.size == 0 or float(roi.mean()) < cfg.motion_thr:
                continue                                                  # (c) static
            out[i].append(make_cand(ctx, i, cx, cy, w, h, float(cf), "yolo"))
    return out


def motion_candidates(ctx, cfg, per_frame=8):
    """Fallback seeder: scan the whole pitch corridor with the 3-frame mask."""
    out = [[] for _ in range(ctx.N)]
    for i in range(ctx.N):
        b = ctx.boxes[i]
        bw, bh = b[2] - b[0], b[3] - b[1]
        m = motion_mask(ctx, i, cfg.diff_thr)
        cm = np.zeros_like(m)
        cm[int(max(0, b[1] - cfg.corridor_pad * bh)):int(b[3] + cfg.corridor_pad * bh),
           int(max(0, b[0] - cfg.corridor_pad * bw)):int(b[2] + cfg.corridor_pad * bw)] = 255
        m = cv2.morphologyEx(cv2.bitwise_and(m, cm), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            cx, cy = x + w / 2, y + h / 2
            lw = local_pitch_width(ctx, i, cx, cy)
            if area < 4 or w > cfg.max_w_ratio * lw or not 0.5 <= w / max(h, 1) <= 2.0:
                continue
            if area / max(w * h, 1) < 0.4:
                continue
            found.append((area, cx, cy, w, h))
        for area, cx, cy, w, h in sorted(found, reverse=True)[:per_frame]:
            out[i].append(make_cand(ctx, i, cx, cy, w, h, 0.1, "seed"))
    return out


# --------------------------------------------------------------------------
# STEP 3: Kalman-gated tracklet linking
# --------------------------------------------------------------------------
def make_kf(x, y, vx=0.0, vy=0.0, s=1.0):
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = (np.diag([1, 1, 6, 6]) * s * s).astype(np.float32)
    kf.measurementNoiseCov = (np.eye(2) * 9 * s * s).astype(np.float32)
    kf.statePost = np.array([[x], [y], [vx], [vy]], np.float32)
    kf.errorCovPost = (np.diag([9, 9, 100, 100]) * s * s).astype(np.float32)
    return kf


class Tracklet:
    def __init__(self, c, s):
        self.pts = [c]
        self.s = s
        self.kf = make_kf(c.x, c.y, s=s)
        self.misses = 0
        self.dead = False
        self.term = None

    def predict(self):
        p = self.kf.predict()
        return float(p[0, 0]), float(p[1, 0])

    def speed(self):
        st = self.kf.statePost
        return float(math.hypot(st[2, 0], st[3, 0]))

    def update(self, c):
        self.kf.correct(np.array([[c.x], [c.y]], np.float32))
        self.pts.append(c)
        self.misses = 0

    def miss(self):
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.misses += 1


def _speed_ok(ctx, a, b, gap, cfg):
    ma, mb = metric_of(ctx, a.x, a.y), metric_of(ctx, b.x, b.y)
    sp = math.hypot(mb[0] - ma[0], mb[1] - ma[1]) * ctx.fps / gap
    return cfg.speed_ms[0] <= sp <= cfg.speed_ms[1]


def build_tracklets(ctx, cands, cfg):
    s = ctx.Href / 700.0
    active: List[Tracklet] = []
    done: List[Tracklet] = []
    for i in range(ctx.N):
        cl = cands[i]
        nxt = []
        for tr in active:
            px, py = tr.predict()
            last = tr.pts[-1]
            gap = i - last.i
            if len(tr.pts) == 1:
                gate = cfg.max_step_frac * ctx.Href * gap
            else:
                gate = (cfg.gate_base + cfg.gate_miss * tr.misses) * s + cfg.gate_speed * tr.speed()
            best, bd = None, 1e18
            for c in cl:
                d = math.hypot(c.x - px, c.y - py)
                if d > gate:
                    continue
                if (c.y - last.y) * ctx.travel < -cfg.reverse_tol_frac * ctx.Href * gap:
                    continue                                   # monotonic bowler -> batter
                if not _speed_ok(ctx, last, c, gap, cfg):
                    continue
                if d < bd:
                    best, bd = c, d
            if best is not None:
                tr.update(best)
                Ym = metric_of(ctx, best.x, best.y)[1]
                if Ym < -1.5:
                    tr.term, tr.dead = "crease", True
                elif len(tr.pts) >= 3 and Ym < cfg.reverse_zone_m:
                    c0, a, b = tr.pts[-3], tr.pts[-2], tr.pts[-1]
                    v1 = np.array([a.x - c0.x, a.y - c0.y])
                    v2 = np.array([b.x - a.x, b.y - a.y])
                    n1, n2 = np.hypot(*v1), np.hypot(*v2)
                    if n1 > 3 * s and n2 > 3 * s and float(v1 @ v2) / (n1 * n2) < -0.5:
                        tr.pts.pop()
                        tr.term, tr.dead = "reversal", True
            else:
                tr.miss()
                if tr.misses > cfg.max_miss:
                    tr.dead = True
            (done if tr.dead else nxt).append(tr)
        for c in sorted(cl, key=lambda c: -c.conf)[:cfg.max_spawn]:
            nxt.append(Tracklet(c, s))
        active = nxt
    return done + active


def score_tracklet(ctx, tr, cfg):
    p = tr.pts
    if len(p) < 3:
        return -1e9
    path = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(p, p[1:]))
    net = (p[-1].y - p[0].y) * ctx.travel
    if path < 0.10 * ctx.Href or net < -0.10 * ctx.Href:
        return -1e9
    pen = 0.0
    for a, b, c in zip(p, p[1:], p[2:]):
        if b.i - a.i == 1 and c.i - b.i == 1:
            pen += math.hypot(c.x - 2 * b.x + a.x, c.y - 2 * b.y + a.y) / (0.01 * ctx.Href)
    return len(p) - cfg.jitter_lambda * pen


def pick_best(ctx, trs, cfg):
    scored = [(score_tracklet(ctx, t, cfg), t) for t in trs]
    scored = [x for x in scored if x[0] > -1e8]
    return max(scored, key=lambda x: x[0])[1] if scored else None


# --------------------------------------------------------------------------
# STEP 4: missed-frame rescue
# --------------------------------------------------------------------------
def try_rescue(ctx, i, px, py, area_ref, cfg):
    cx, cy = to_pt(ctx.Hrt[i], px, py)
    r = cfg.rescue_win // 2
    H_, W_ = ctx.H, ctx.W
    x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
    x1, y1 = int(min(W_, cx + r)), int(min(H_, cy + r))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    m = motion_mask(ctx, i, cfg.diff_thr)[y0:y1, x0:x1]
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    amin, amax = max(3.0, 0.15 * area_ref), max(12.0, 5.0 * area_ref)
    best, bd = None, 1e18
    for c in cnts:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if not amin <= a <= amax or a / max(w * h, 1) < 0.35 or not 0.4 <= w / max(h, 1) <= 2.5:
            continue
        mu = cv2.moments(c)
        if mu["m00"] == 0:
            continue
        ccx, ccy = mu["m10"] / mu["m00"] + x0, mu["m01"] / mu["m00"] + y0
        d = math.hypot(ccx - cx, ccy - cy)
        if d < bd:
            best, bd = (ccx, ccy), d
    if best is None:
        return None
    rx, ry = to_pt(ctx.Hr[i], *best)
    return rx, ry, best


def rescue_pass(ctx, tr, cfg):
    """Replay Kalman along the winning tracklet, rescuing missed frames."""
    s = ctx.Href / 700.0
    pts = sorted(tr.pts, key=lambda c: c.i)
    by_i = {c.i: c for c in pts}
    area_ref = float(np.median([c.w * c.h for c in pts])) if pts else 80.0
    i0, i1 = pts[0].i, pts[-1].i
    out = [dict(i=c.i, x=c.x, y=c.y, src=c.src, fx=c.fx, fy=c.fy) for c in pts]
    if len(pts) >= 2:
        dt = max(1, pts[1].i - pts[0].i)
        v0 = ((pts[1].x - pts[0].x) / dt, (pts[1].y - pts[0].y) / dt)
    else:
        v0 = (0.0, 0.0)

    def step(kf, i, hit):
        kf.predict()
        px, py = float(kf.statePre[0, 0]), float(kf.statePre[1, 0])
        if hit is not None:
            kf.correct(np.array([[hit[0]], [hit[1]]], np.float32))
            return True
        r = try_rescue(ctx, i, px, py, area_ref, cfg)
        if r is not None:
            rx, ry, (fx, fy) = r
            kf.correct(np.array([[rx], [ry]], np.float32))
            out.append(dict(i=i, x=rx, y=ry, src="rescued", fx=fx, fy=fy))
            return True
        kf.statePost = kf.statePre.copy()
        kf.errorCovPost = kf.errorCovPre.copy()
        return False

    # forward: fill gaps, then up to 2 frames past the end (unless a terminating impact)
    kf = make_kf(pts[0].x, pts[0].y, v0[0], v0[1], s)
    end = i1 if tr.term else min(i1 + 2, ctx.N - 1)
    for i in range(i0 + 1, end + 1):
        c = by_i.get(i)
        if i > i1 and metric_of(ctx, out[-1]["x"], out[-1]["y"])[1] < -1.0:
            break
        step(kf, i, (c.x, c.y) if c else None)
    # backward: up to 2 frames before the first detection
    bkf = make_kf(pts[0].x, pts[0].y, -v0[0], -v0[1], s)
    for j in (1, 2):
        i = i0 - j
        if i < 0:
            break
        step(bkf, i, None)
    out.sort(key=lambda d: d["i"])
    ded = {}
    for d in out:
        ded.setdefault(d["i"], d)
    return [ded[k] for k in sorted(ded)]


# --------------------------------------------------------------------------
# STEP 5: vertical-velocity sign change + two-piece sub-frame fit
# --------------------------------------------------------------------------
def robust_poly(t, v, deg):
    deg = max(1, min(deg, len(t) - 2))
    w = np.ones(len(t))
    c = np.polyfit(t, v, deg)
    for _ in range(8):
        c = np.polyfit(t, v, deg, w=np.sqrt(w))
        r = v - np.polyval(c, t)
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1.0)
        k = 1.345 * s
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-9))
    return np.poly1d(c)


def huber(r, d=4.0):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d))


class Curve:
    def __init__(self, kind, px, py, qx=None, qy=None, t_b=None, toff=0.0):
        self.kind, self.px, self.py, self.qx, self.qy, self.t_b, self.toff = kind, px, py, qx, qy, t_b, toff

    def at(self, i):
        t = i - self.toff
        if self.kind == "single" or t <= self.t_b:
            return float(self.px(t)), float(self.py(t))
        return float(self.qx(t)), float(self.qy(t))


def vertical_velocity(t, y):
    """Detrended 'up-positive' height proxy and its velocity (image y points down)."""
    tt = np.arange(np.floor(t[0]), np.ceil(t[-1]) + 1.0)
    yy = np.interp(tt, t, y)
    n = len(tt)
    w = min(5, n if n % 2 else n - 1)
    ys = savgol_filter(yy, w, 2) if w >= 3 else yy
    slope, icpt = theilslopes(ys, tt)[:2]        # baseline forward-perspective drift
    h = -(ys - (icpt + slope * tt))               # up = positive, drift removed
    v = np.gradient(h, tt)
    cross = [float(tt[k] - v[k] * 1.0 / (v[k + 1] - v[k])) for k in range(n - 1) if v[k] < 0 <= v[k + 1]]
    return tt, h, v, float(slope), cross


def fit_two_piece(t, X, Y, k):
    pre, post = slice(0, k + 1), slice(k, None)
    f = dict(px=robust_poly(t[pre], X[pre], 2), py=robust_poly(t[pre], Y[pre], 2),
             qx=robust_poly(t[post], X[post], 2), qy=robust_poly(t[post], Y[post], 2), k=k)
    f["cost"] = float(huber(X[pre] - f["px"](t[pre])).sum() + huber(Y[pre] - f["py"](t[pre])).sum()
                      + huber(X[post] - f["qx"](t[post])).sum() + huber(Y[post] - f["qy"](t[post])).sum())
    return f


def choose_split(t, X, Y, slope, center=None, radius=None):
    n = len(t)
    ks = list(range(3, n - 2)) or list(range(2, n - 2))     # exclude first 3 / last 2 points
    best, best_any = None, None
    for k in ks:
        if center is not None and abs(t[k] - center) > radius:
            continue
        f = fit_two_piece(t, X, Y, k)
        vpre = -(f["py"].deriv()(t[k]) - slope)
        vpost = -(f["qy"].deriv()(t[k]) - slope)
        f["flip"] = bool(vpre < 0 < vpost)                  # neg -> pos = physical bounce
        if best_any is None or f["cost"] < best_any["cost"]:
            best_any = f
        if f["flip"] and (best is None or f["cost"] < best["cost"]):
            best = f
    return best, best_any


def intersect_curves(f, ts):
    d = f["py"] - f["qy"]
    tb = ts
    if d.order >= 1:
        roots = [r.real for r in np.roots(d.coeffs) if abs(r.imag) < 1e-9 and abs(r.real - ts) <= 1.5]
        if roots:
            tb = min(roots, key=lambda r: abs(r - ts))
    xb = 0.5 * (f["px"](tb) + f["qx"](tb))
    yb = 0.5 * (f["py"](tb) + f["qy"](tb))
    return float(tb), float(xb), float(yb)


def _curve_dist(curve, T, X, Y):
    return np.array([math.hypot(x - curve.at(i)[0], y - curve.at(i)[1]) for i, x, y in zip(T, X, Y)])


def fit_bounce(T, X, Y, cfg, Href):
    T, X, Y = np.asarray(T, float), np.asarray(X, float), np.asarray(Y, float)
    n = len(T)
    res = dict(kind="needs_review", reason="", curve=None, point_count=n, fit_residual=None,
               keep=np.ones(n, bool), t_b=None, x_b=None, y_b=None, t_sc=None)
    if n < cfg.min_points:
        res["reason"] = "too_few_points"
        return res
    toff = T[0]
    t = T - toff
    tt, h, v, slope, cross = vertical_velocity(t, Y)
    t_sc = None
    if cross:
        t_min = tt[int(np.argmin(h))]
        t_sc = min(cross, key=lambda c: abs(c - t_min))
        res["t_sc"] = t_sc + toff
    best, any_best = choose_split(t, X, Y, slope, t_sc, 3.0 if t_sc is not None else None)
    if any_best is None:
        any_best = choose_split(t, X, Y, slope)[1]
    sx, sy = robust_poly(t, X, 2), robust_poly(t, Y, 2)
    single_cost = float(huber(X - sx(t)).sum() + huber(Y - sy(t)).sum())
    two_cost = best["cost"] if best else (any_best["cost"] if any_best else np.inf)
    thr = max(6.0, cfg.resid_frac * Href)

    if t_sc is None and single_cost <= cfg.full_toss_ratio * two_cost:
        curve = Curve("single", sx, sy, toff=toff)
        d = _curve_dist(curve, T, X, Y)
        res.update(kind="full_toss", curve=curve, fit_residual=float(np.sqrt((d ** 2).mean())))
        res["status"] = "ok" if res["fit_residual"] <= thr else "needs_review"
        return res
    if best is None:
        res["reason"] = "no_confirmed_bounce"
        return res

    tb, xb, yb = intersect_curves(best, t[best["k"]])
    curve = Curve("two_piece", best["px"], best["py"], best["qx"], best["qy"], tb, toff)
    d = _curve_dist(curve, T, X, Y)
    keep = d <= cfg.outlier_px
    if (~keep).any():
        if keep.sum() < cfg.min_points:
            res["reason"] = "too_many_outliers"
            return res
        t2, X2, Y2 = t[keep], X[keep], Y[keep]
        b2, _ = choose_split(t2, X2, Y2, slope, tb, 2.5)       # refit cleanly once
        if b2 is not None:
            tb, xb, yb = intersect_curves(b2, t2[b2["k"]])
            curve = Curve("two_piece", b2["px"], b2["py"], b2["qx"], b2["qy"], tb, toff)
    d = _curve_dist(curve, T[keep], X[keep], Y[keep])
    rms = float(np.sqrt((d ** 2).mean()))
    res.update(kind="pitched", curve=curve, keep=keep, fit_residual=rms, point_count=int(keep.sum()),
               t_b=tb + toff, x_b=xb, y_b=yb)
    res["status"] = "ok" if (rms <= thr and keep.sum() >= cfg.min_points) else "needs_review"
    if res["status"] != "ok":
        res["reason"] = "fit_residual_exceeds_threshold" if rms > thr else "too_few_points"
    return res


# --------------------------------------------------------------------------
# STEP 6: heatmap data + rendering
# --------------------------------------------------------------------------
def classify(X, Y):
    if abs(X) <= STUMP_HALF_W:
        line = "in_line_stumps"
    elif abs(X) > PITCH_HALF_W:
        line = "off_pitch"
    else:
        line = "outside_stumps"
    if Y < 0.0 or Y > 18.90:
        length = "out_of_range"
    elif Y < 2.0:
        length = "yorker"
    elif Y < 6.0:
        length = "full"
    elif Y < 8.0:
        length = "good"
    else:
        length = "short"
    return line, length


def _full_toss_crease_crossing(ctx, curve, tracks):
    """Find sub-frame time t_cross where metric Y crosses 0.00 m (striker's bowling crease)."""
    if curve is None:
        return None
    t0 = float(tracks[0]["i"]) if tracks else 0.0
    t1 = float(tracks[-1]["i"]) if tracks else float(ctx.N - 1)
    lo_t = max(t0 - 2.0, t1 - 20.0)
    hi_t = t1 + 25.0
    ts = np.linspace(t0, hi_t, max(50, int((hi_t - t0) * 4) + 1))
    ys = np.array([metric_of(ctx, *curve.at(t))[1] for t in ts], dtype=np.float64)
    crossings = []
    for k in range(len(ts) - 1):
        y0, y1 = ys[k], ys[k + 1]
        if (y0 >= 0.0 and y1 <= 0.0) or (y0 <= 0.0 and y1 >= 0.0):
            if y0 == y1:
                tc = float(ts[k])
            else:
                a, b = float(ts[k]), float(ts[k + 1])
                fa = y0
                for _ in range(32):
                    m = 0.5 * (a + b)
                    fm = metric_of(ctx, *curve.at(m))[1]
                    if (fa >= 0.0 and fm <= 0.0) or (fa <= 0.0 and fm >= 0.0):
                        b = m
                    else:
                        a, fa = m, fm
                tc = 0.5 * (a + b)
            crossings.append((abs(tc - t1), tc))
    if crossings:
        t_cross = min(crossings, key=lambda item: item[0])[1]
    else:
        idx = int(np.argmin(np.abs(ys)))
        t_cross = float(ts[idx])
    X_cross, _ = metric_of(ctx, *curve.at(t_cross))
    if not math.isfinite(X_cross):
        return None
    return float(t_cross), float(X_cross)


def _resolve_video_path(args, video_path=None):
    vp = video_path if video_path is not None else args.video
    if isinstance(vp, (list, tuple)):
        vp = vp[0]
    return vp


def build_json(args, ctx, pitch, fit, cfg, start, video_path=None, overlay_path=None,
               clip_id=None, tracks=None):
    status = fit.get("status", "needs_review")
    vpath = os.path.abspath(_resolve_video_path(args, video_path))
    cid = clip_id if clip_id is not None else (getattr(args, "clip_id", None) or Path(vpath).stem)
    is_ft = fit["kind"] == "full_toss"
    out = dict(
        clip_id=cid,
        video=os.path.basename(vpath),
        video_path=vpath,
        trajectory_overlay_path=os.path.abspath(overlay_path) if (status == "ok" and overlay_path) else None,
        status=status,
        delivery_type=fit["kind"],
        is_full_toss=bool(is_ft),
        pitching_point=None,
        crossing_point_batting_crease=None,
        line_zone=None,
        length_zone=None,
        fit_residual=fit["fit_residual"],
        point_count=fit["point_count"],
        t_ref=start + ctx.ref,
        crease_detected=bool(pitch["crease_detected"]),
        fps=ctx.fps,
        reason=fit.get("reason", ""),
        match_id=getattr(args, "match_id", None),
        innings=getattr(args, "innings", None),
        over_ball=getattr(args, "over_ball", None),
        bowler=getattr(args, "bowler", None),
        batter_hand=getattr(args, "batter_hand", None) or "unknown",
        bowling_style=getattr(args, "bowling_style", None),
        dismissal_type=getattr(args, "dismissal_type", None),
    )
    if is_ft:
        out["length_zone"] = "full_toss"
        crossing = _full_toss_crease_crossing(ctx, fit.get("curve"), tracks or [])
        if crossing is not None:
            _, X_cross = crossing
            line, _ = classify(X_cross, 0.0)
            cp = dict(x_meters=round(X_cross, 4), y_meters=0.0)
            if status == "ok":
                out.update(crossing_point_batting_crease=cp, line_zone=line)
            else:
                out["candidate_crossing_point"] = cp
    if fit["kind"] == "pitched" and fit["x_b"] is not None:
        X, Y = metric_of(ctx, fit["x_b"], fit["y_b"])
        line, length = classify(X, Y)
        t_bounce_frame = round(fit["t_b"] + start, 2)
        t_bounce_sec = round((fit["t_b"] + start) / ctx.fps, 3)
        pp = dict(x_meters=round(X, 4), y_meters=round(Y, 4), x_px_ref=round(fit["x_b"], 2),
                  y_px_ref=round(fit["y_b"], 2), t_bounce=t_bounce_sec,
                  t_bounce_frame=t_bounce_frame)
        if status == "ok":
            out.update(pitching_point=pp, line_zone=line, length_zone=length)
        else:
            out["candidate_pitching_point"] = pp          # kept for review, never drawn
    return out


def _ring(ctx, i, X, Y, r=0.30, n=64):
    th = np.linspace(0, 2 * np.pi, n)
    m = np.stack([X + r * np.cos(th), Y + r * np.sin(th)], 1)
    M = ctx.Hrt[i] @ ctx.H_m2i
    return proj(M, m).astype(np.int32).reshape(-1, 1, 2)


def render(path, frames, ctx, fit, tracks, debug, raw_ball, pitch, status_ok):
    h, w = frames[0].shape[:2]
    sc = max(1, round(w / 960))
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), ctx.fps, (w, h))
    curve = fit.get("curve")
    pts = tracks or []
    T0 = pts[0]["i"] if pts else 0
    T1 = pts[-1]["i"] if pts else 0
    for i, f in enumerate(frames):
        img = f.copy()
        M = ctx.Hrt[i]
        if status_ok and curve is not None and i >= T0:
            te = min(i, T1)
            ts = np.linspace(T0, te, max(2, int((te - T0) * 8) + 1))
            q = proj(M, [curve.at(x) for x in ts]).astype(np.int32).reshape(-1, 1, 2)
            glow = img.copy()
            cv2.polylines(glow, [q], False, (0, 140, 255), 9 * sc, cv2.LINE_AA)
            img = cv2.addWeighted(glow, 0.35, img, 0.65, 0)
            cv2.polylines(img, [q], False, (255, 255, 255), max(1, sc), cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in q[-1, 0]), 3 * sc, (255, 255, 255), -1, cv2.LINE_AA)
            if fit["kind"] == "pitched" and i >= fit["t_b"]:
                X, Y = metric_of(ctx, fit["x_b"], fit["y_b"])
                for r, th in ((0.30, 2), (0.15, 1)):
                    cv2.polylines(img, [_ring(ctx, i, X, Y, r)], True, (255, 120, 0), th * sc, cv2.LINE_AA)
        if debug:
            for d in raw_ball[i]:                                         # raw YOLO (red)
                cv2.circle(img, (int((d[0] + d[2]) / 2), int((d[1] + d[3]) / 2)), 4 * sc, (0, 0, 255), 1, cv2.LINE_AA)
            for d in pts:                                                 # rescued (yellow)
                if d["i"] <= i and d["src"] != "yolo":
                    p = proj(M, [(d["x"], d["y"])])[0]
                    cv2.circle(img, (int(p[0]), int(p[1])), 4 * sc, (0, 255, 255), -1, cv2.LINE_AA)
            if curve is not None and i >= T0:                             # fitted curve (green)
                te = min(i, T1)
                ts = np.linspace(T0, te, max(2, int((te - T0) * 8) + 1))
                q = proj(M, [curve.at(x) for x in ts]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [q], False, (0, 255, 0), sc, cv2.LINE_AA)
            for c in proj(M, proj(ctx.H_m2i, MCC_CREASE_CORNERS_M)):      # crease corners (cyan)
                cv2.circle(img, (int(c[0]), int(c[1])), 5 * sc, (255, 255, 0), 2, cv2.LINE_AA)
            if fit.get("t_sc") is not None and curve is not None and i >= fit["t_sc"]:   # sign change
                p = proj(M, [curve.at(fit["t_sc"])])[0]
                cv2.drawMarker(img, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_DIAMOND, 12 * sc, 2 * sc)
            if fit["kind"] == "pitched" and fit.get("x_b") is not None and i >= fit["t_b"]:   # pitching_point
                p = proj(M, [(fit["x_b"], fit["y_b"])])[0]
                cv2.drawMarker(img, (int(p[0]), int(p[1])), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 16 * sc, 3 * sc)
            cv2.putText(img, f"f{i} status={fit.get('status', 'needs_review')} {fit['kind']}", (10, 25 * sc),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * sc, (255, 255, 255), sc, cv2.LINE_AA)
        vw.write(img)
    vw.release()


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def process(args, video_path=None, clip_id=None):
    vpath = _resolve_video_path(args, video_path)
    cfg = Cfg(batter_end=args.batter_end, far_ratio=args.far_ratio)
    cap = cv2.VideoCapture(vpath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    frames = []
    idx = args.start
    while True:
        if args.end is not None and idx >= args.end:
            break
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        idx += 1
    cap.release()
    N = len(frames)
    if N < 8:
        raise SystemExit("clip window too short")
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    raw_pitch, raw_ball = run_detectors(frames, args.pitch_model, args.ball_model, cfg)

    # ---- Step 1
    interp, ok = reject_and_interp(raw_pitch, cfg)
    kps, dess = orb_features(grays, interp, cfg)
    Hc, inl = consecutive_H(kps, dess, interp, cfg)
    ref = args.ref_frame if args.ref_frame is not None else N // 2
    Hr = chain_to_ref(Hc, ref)
    filled = interp.copy()
    Hrt = [np.linalg.inv(H) for H in Hr]
    for i in np.where(~ok)[0]:                       # project t_ref polygon via inv(H_t_to_ref)
        p = proj(Hrt[i], box_corners(interp[ref]))
        filled[i] = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
    boxes = smooth_boxes(filled)
    pitch = build_pitch_homography(frames[ref], boxes[ref], cfg)

    ctx = Ctx()
    ctx.N, ctx.H, ctx.W, ctx.fps, ctx.ref = N, frames[0].shape[0], frames[0].shape[1], fps, ref
    ctx.Hr, ctx.Hrt, ctx.boxes, ctx.grays = Hr, Hrt, boxes, grays
    ctx.H_i2m, ctx.H_m2i = pitch["H_i2m"], pitch["H_m2i"]
    ctx.Href = float(boxes[ref][3] - boxes[ref][1])
    p_bat, p_bowl = proj(ctx.H_m2i, [(0, 0), (0, PITCH_LEN)])
    ctx.travel = 1.0 if p_bat[1] > p_bowl[1] else -1.0       # image-y sign of bowler -> batter
    ctx.Dp, ctx.Dn = build_diffs(grays, Hc)

    # ---- Step 2/3
    cands = filter_candidates(ctx, raw_ball, cfg)
    best = pick_best(ctx, build_tracklets(ctx, cands, cfg), cfg)
    if best is None or len(best.pts) < 4:                    # ---- Step 4 fallback seeder
        seeds = motion_candidates(ctx, cfg)
        merged = [cands[i] + seeds[i] for i in range(N)]
        b2 = pick_best(ctx, build_tracklets(ctx, merged, cfg), cfg)
        if b2 is not None and (best is None or len(b2.pts) > len(best.pts)):
            best = b2

    tracks = []
    if best is not None:
        tracks = rescue_pass(ctx, best, cfg)                 # ---- Step 4 rescue
    if len(tracks) >= 1:
        fit = fit_bounce([d["i"] for d in tracks], [d["x"] for d in tracks], [d["y"] for d in tracks], cfg, ctx.Href)
    else:
        fit = dict(kind="needs_review", reason="no_tracklet", curve=None, point_count=0, fit_residual=None,
                   t_b=None, x_b=None, y_b=None, t_sc=None, status="needs_review")
    fit.setdefault("status", "needs_review")

    # ---- Step 6
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(vpath))[0]
    overlay_path = os.path.join(args.out_dir, f"{stem}_overlay.mp4")
    ok_draw = fit["status"] == "ok"
    out = build_json(args, ctx, pitch, fit, cfg, args.start, video_path=vpath,
                     overlay_path=overlay_path, clip_id=clip_id, tracks=tracks)
    render(overlay_path, frames, ctx, fit, tracks, False, raw_ball, pitch, ok_draw)
    if args.debug:
        render(os.path.join(args.out_dir, f"{stem}_debug.mp4"), frames, ctx, fit, tracks, True, raw_ball, pitch, ok_draw)
    with open(os.path.join(args.out_dir, f"{stem}_heatmap.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return out


def _collect_videos(args) -> List[str]:
    videos: List[str] = []
    if args.video:
        videos.extend(args.video)
    if args.video_dir:
        d = Path(args.video_dir)
        if not d.is_dir():
            raise SystemExit(f"--video-dir is not a directory: {args.video_dir}")
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                videos.append(str(p))
    return videos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", nargs="+", default=None, help="one or more input video paths")
    ap.add_argument("--video-dir", default=None, help="directory of input video clips")
    ap.add_argument("--clip-id", default=None, help="clip_id override (single-video mode)")
    ap.add_argument("--pitch-model", default="pitch_detector.pt")
    ap.add_argument("--ball-model", default="ball_detector.pt")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--ref-frame", type=int, default=None, help="window-relative index of t_ref (default mid)")
    ap.add_argument("--batter-end", choices=["top", "bottom"], default="top")
    ap.add_argument("--far-ratio", type=float, default=0.45)
    ap.add_argument("--debug", action="store_true")
    # passthrough metadata flags for heatmaps_c8481591.py
    ap.add_argument("--match-id", default=None)
    ap.add_argument("--innings", default=None)
    ap.add_argument("--over-ball", default=None)
    ap.add_argument("--bowler", default=None)
    ap.add_argument("--batter-hand", choices=["RHB", "LHB", "unknown"], default=None)
    ap.add_argument("--bowling-style", choices=["pace", "spin"], default=None)
    ap.add_argument("--dismissal-type", default=None)
    args = ap.parse_args()

    videos = _collect_videos(args)
    if not videos:
        ap.error("provide --video or --video-dir")

    manifest = []
    for vp in videos:
        cid = args.clip_id if (args.clip_id and len(videos) == 1) else None
        if len(videos) > 1:
            try:
                manifest.append(process(args, video_path=vp, clip_id=cid))
            except (SystemExit, Exception) as exc:
                print(f"[WARN] skipping {os.path.basename(vp)}: {exc}", file=sys.stderr)
                vpath_abs = os.path.abspath(vp)
                manifest.append(dict(
                    clip_id=cid or Path(vpath_abs).stem,
                    video=os.path.basename(vpath_abs),
                    video_path=vpath_abs,
                    trajectory_overlay_path=None,
                    status="needs_review",
                    is_full_toss=False,
                    pitching_point=None,
                    crossing_point_batting_crease=None,
                    reason=str(exc),
                    match_id=getattr(args, "match_id", None),
                    innings=getattr(args, "innings", None),
                    over_ball=getattr(args, "over_ball", None),
                    bowler=getattr(args, "bowler", None),
                    batter_hand=getattr(args, "batter_hand", None) or "unknown",
                    bowling_style=getattr(args, "bowling_style", None),
                    dismissal_type=getattr(args, "dismissal_type", None),
                ))
        else:
            manifest.append(process(args, video_path=vp, clip_id=cid))

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "deliveries.json")
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)


if __name__ == "__main__":
    main()