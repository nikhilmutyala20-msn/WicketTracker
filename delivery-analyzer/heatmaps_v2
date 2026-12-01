#!/usr/bin/env python3
"""
MCC-compliant Cricket Pitch Analytics & Visualization
=====================================================

Consumes the JSON output of the ball-trajectory pipeline and produces three
synchronized visuals from ONE filtered dataset, plus a summary JSON:

  1. heatmap_density.(png|svg)   Top-down 2D Gaussian KDE bounce heatmap
  2. zone_matrix_6x5.(png|svg)   6 (length) x 5 (line) broadcast wicket grid
  3. pitch_map_3d.(png|svg)      Perspective "beehive" pitch map (bowler's end view)
  +  summary_stats.json

World frame (MCC Laws 6, 7, 8): origin at centre of the striker's middle stump,
X across the pitch (metres), Y down the pitch toward the bowler (metres).
Y = 0 is drawn at the TOP in every view (the view from the bowler's end looking
at the striker), so left/right is identical in all three outputs.

Usage
-----
  python heatmaps_c8481591.py deliveries.json -o out/
  python heatmaps_c8481591.py out_dir/ -o analytics_out/
  python heatmaps_c8481591.py clip1_heatmap.json clip2_heatmap.json -o out/
  python heatmaps_c8481591.py deliveries.json -o out/ --orientation camera \
         --bowler "A. Khan" --bowling-style pace --full-pitch
  python heatmaps_c8481591.py --demo -o out/            # synthetic data
  python heatmaps_c8481591.py deliveries.json --interactive

Requires: numpy, matplotlib (>= 3.5)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from matplotlib import patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

# --------------------------------------------------------------------------- #
# MCC geometry constants (metres)
# --------------------------------------------------------------------------- #
PITCH_HALF_W = 1.524            # Law 6: 3.05 m wide
PITCH_LEN = 20.12               # Law 6: 22 yards
HALFWAY = 10.06
POPPING_NEAR = 1.2192           # Law 7
POPPING_FAR = 18.8976           # Law 7
RETURN_X = 1.3208               # Law 7: return creases 2.6416 m apart
STUMP_HALF = 0.1143             # Law 8: 0.2286 m total width
STUMP_H = 0.711                 # 28 in
STUMP_R = 0.0191                # 38 mm diameter
SHORT_MAX = PITCH_LEN
LINE_EDGE = 0.50
HALF_ZOOM_Y = 12.5
KDE_SX, KDE_SY, KDE_RES = 0.15, 0.35, 0.02
DEFAULT_MAP_Y = 14.0

LENGTH_ROWS = [  # (name, lo, hi)  hi exclusive except last
    ("Full Toss", None, None),
    ("Yorker", 0.0, 2.0),
    ("Full Length", 2.0, 6.0),
    ("Good Length", 6.0, 8.0),
    ("Short of good length", 8.0, HALFWAY),
    ("Short Length", HALFWAY, SHORT_MAX),
]
LENGTH_RANGES = ["no bounce (at crease)", "0.00-2.00 m", "2.00-6.00 m", "6.00-8.00 m",
                 "8.00-10.06 m", "10.06-20.12 m"]
LINE_NAMES = {
    "batter": ["Wide Outside Off", "Outside Off", "Stumps", "Outside Leg", "Wide Outside Leg"],
    "camera": ["Far Left", "Left", "Stumps", "Right", "Far Right"],
}

GRASS_A, GRASS_B, TURF = "#2e6b34", "#37793c", "#cdb88a"
ORANGE_CMAP = LinearSegmentedColormap.from_list("zone", ["#fff1e0", "#ffb066", "#f76707", "#c2410c"])
HEAT_CMAP = LinearSegmentedColormap.from_list("heat", [
    (0.15, 0.40, 1.00, 0.00), (0.15, 0.45, 0.95, 0.35), (0.35, 0.80, 0.95, 0.55),
    (1.00, 0.93, 0.20, 0.78), (1.00, 0.55, 0.05, 0.90), (0.85, 0.05, 0.05, 0.96)])
HEAT_CMAP_BAR = LinearSegmentedColormap.from_list("heat_bar", [
    "#2f6bff", "#4fc3f7", "#ffee32", "#ff8c0d", "#d90d0d"])


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def classify_line(x: float) -> int:
    """0..4 = wide off, off, stumps, leg, wide leg (in whichever frame x is in)."""
    if abs(x) <= STUMP_HALF:
        return 2
    if x < -LINE_EDGE:
        return 0
    if x < -STUMP_HALF:
        return 1
    if x <= LINE_EDGE:
        return 3
    return 4


def classify_length(y: float) -> Optional[int]:
    """1..5 for turf bounces (0 = full toss is decided by the flag). None if beyond 20.12 m."""
    for i in range(1, 6):
        _, lo, hi = LENGTH_ROWS[i]
        if i == 5:
            if lo <= y <= hi:
                return i
        elif lo <= y < hi:
            return i
    return None


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


@dataclass
class Delivery:
    raw: dict
    clip_id: str
    status: str
    is_full_toss: bool
    batter_hand: str
    # derived by place()
    placed: bool = False
    reason: Optional[str] = None
    x_raw: Optional[float] = None
    x: Optional[float] = None          # display X (after orientation handling)
    y: Optional[float] = None
    hand_used: str = "unknown"
    line_idx: Optional[int] = None
    len_idx: Optional[int] = None

    @classmethod
    def from_raw(cls, raw: dict, i: int) -> "Delivery":
        hand = str(raw.get("batter_hand") or "unknown").upper()
        hand = hand if hand in ("RHB", "LHB") else "unknown"
        if "is_full_toss" in raw and raw["is_full_toss"] is not None:
            is_ft = bool(raw["is_full_toss"])
        else:
            is_ft = raw.get("delivery_type") == "full_toss"
        return cls(raw=raw, clip_id=str(raw.get("clip_id", f"clip_{i}")),
                   status=str(raw.get("status", "needs_review")).lower(),
                   is_full_toss=is_ft, batter_hand=hand)

    def get(self, k: str, default: Any = None) -> Any:
        v = self.raw.get(k)
        return default if v is None else v

    @property
    def over_ball(self) -> str:
        return str(self.get("over_ball", "-"))

    @property
    def clip_path(self) -> Optional[str]:
        return self.raw.get("trajectory_overlay_path") or self.raw.get("video_path")

    def category(self, color_by: str) -> str:
        if color_by == "none":
            return "Wicket"
        key = {"dismissal_type": "dismissal_type", "style": "bowling_style", "bowler": "bowler"}[color_by]
        return str(self.get(key, "unknown"))

    def zone_label(self, view: "ViewOptions") -> str:
        if self.len_idx is None:
            return f"Beyond {SHORT_MAX:.2f} m"
        return f"{LENGTH_ROWS[self.len_idx][0]} / {LINE_NAMES[view.orientation][self.line_idx]}"


@dataclass
class Filters:
    match_id: Optional[list] = None
    innings: Optional[list] = None
    bowler: Optional[list] = None
    bowling_style: Optional[list] = None
    batter_hand: Optional[list] = None
    dismissal_type: Optional[list] = None

    def matches(self, d: Delivery) -> bool:
        for key, wanted in self.__dict__.items():
            if not wanted:
                continue
            val = d.raw.get(key)
            if key == "batter_hand":
                val = d.batter_hand
            if val is None or str(val).lower() not in {str(w).lower() for w in wanted}:
                return False
        return True

    def active(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v}


@dataclass
class ViewOptions:
    orientation: str = "batter"            # "batter" | "camera"
    unknown_hand_as: Optional[str] = None  # None | "RHB" | "LHB"  (quick toggle)
    zoom: str = "half"                     # "half" (0..12.5 m) | "full" (0..20.12 m)
    show_dots: bool = True
    color_by: str = "dismissal_type"       # dismissal_type | style | bowler | none
    map_full_tosses: bool = True


def place(d: Delivery, view: ViewOptions) -> None:
    """Derive placement (X/Y metres, zone indices) for one delivery."""
    d.placed, d.reason = False, None
    if d.is_full_toss:
        cp = d.raw.get("crossing_point_batting_crease")
        x = _num(cp.get("x_meters")) if isinstance(cp, dict) else None
        if x is None:
            d.reason = "full_toss_missing_crossing_point"
            return
        y = 0.0
    else:
        pp = d.raw.get("pitching_point")
        x = _num(pp.get("x_meters")) if isinstance(pp, dict) else None
        y = _num(pp.get("y_meters")) if isinstance(pp, dict) else None
        if x is None or y is None:
            d.reason = "missing_pitching_point"
            return
        if -0.25 <= y < 0:
            y = 0.0                                  # tolerate tiny calibration jitter
        if y < 0 or y > PITCH_LEN:
            d.reason = "out_of_pitch_range_y"
            return
    d.x_raw, d.y = x, y
    d.hand_used = d.batter_hand
    if view.orientation == "batter":
        if d.hand_used == "unknown" and view.unknown_hand_as:
            d.hand_used = view.unknown_hand_as
        d.x = -x if d.hand_used == "LHB" else x
    else:
        d.x = x
    d.line_idx = classify_line(d.x)
    d.len_idx = 0 if d.is_full_toss else classify_length(d.y)
    d.placed = True


@dataclass
class Dataset:
    view: ViewOptions
    filters: Filters
    total_input: int
    ok_all: int
    review_all: int
    ok: list
    review: list
    placed: list = field(default_factory=list)
    unplaced: list = field(default_factory=list)

    @property
    def bounce(self):
        return [d for d in self.placed if not d.is_full_toss]

    @property
    def full_toss(self):
        return [d for d in self.placed if d.is_full_toss]

    @property
    def untagged(self):
        if self.view.orientation != "batter" or self.view.unknown_hand_as:
            return []
        return [d for d in self.ok if d.batter_hand == "unknown"]

    @property
    def line_names(self):
        return LINE_NAMES[self.view.orientation]


def _extract_records_from_data(data: Any, strict: bool = True) -> Optional[list]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("deliveries", "wickets", "clips", "items"):
            if isinstance(data.get(k), list):
                return data[k]
        if "status" in data or "clip_id" in data:
            return [data]
        if not strict:
            return None
        raise ValueError("JSON object has no deliveries/wickets/clips list or clip record fields")
    if not strict:
        return None
    raise ValueError(f"Unsupported JSON root type: {type(data).__name__}")


def _load_file(path: Path, strict: bool = True) -> list:
    if path.name == "summary_stats.json":
        return []
    data = json.loads(path.read_text())
    extracted = _extract_records_from_data(data, strict=strict)
    return extracted if extracted is not None else []


def load_records(paths: str | Path | Sequence[str | Path]) -> list:
    if isinstance(paths, (str, Path)):
        items = [paths]
    else:
        items = list(paths)
    records: list = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            heatmap_files = sorted(p.rglob("*_heatmap.json"))
            if heatmap_files:
                for hf in heatmap_files:
                    records.extend(_load_file(hf, strict=False))
            else:
                for jf in sorted(p.rglob("*.json")):
                    if jf.name == "summary_stats.json":
                        continue
                    records.extend(_load_file(jf, strict=False))
        else:
            records.extend(_load_file(p, strict=True))
    return records


def build_dataset(records: list, filters: Filters, view: ViewOptions) -> Dataset:
    dels = [Delivery.from_raw(r, i) for i, r in enumerate(records)]
    ok_all = [d for d in dels if d.status == "ok"]
    rv_all = [d for d in dels if d.status == "needs_review"]
    ok = [d for d in ok_all if filters.matches(d)]
    rv = [d for d in rv_all if filters.matches(d)]
    ds = Dataset(view, filters, len(dels), len(ok_all), len(rv_all), ok, rv)
    for d in ok:
        place(d, view)
        (ds.placed if d.placed else ds.unplaced).append(d)
    return ds


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def gaussian_kde_grid(xs, ys, x_range, y_range, res=KDE_RES, sx=KDE_SX, sy=KDE_SY):
    """Separable 2D Gaussian KDE on a regular grid, normalised to 0..1. Safe for N == 0."""
    gx = np.arange(x_range[0], x_range[1] + res / 2, res)
    gy = np.arange(y_range[0], y_range[1] + res / 2, res)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.size == 0:
        return gx, gy, np.zeros((gy.size, gx.size))
    Gx = np.exp(-0.5 * ((gx[None, :] - xs[:, None]) / sx) ** 2)
    Gy = np.exp(-0.5 * ((gy[None, :] - ys[:, None]) / sy) ** 2)
    Z = Gy.T @ Gx
    m = Z.max()
    return gx, gy, (Z / m if m > 0 else Z)


def zone_counts(ds: Dataset) -> np.ndarray:
    M = np.zeros((6, 5), int)
    for d in ds.placed:
        if d.len_idx is not None:
            M[d.len_idx, d.line_idx] += 1
    return M


# --------------------------------------------------------------------------- #
# Shared drawing helpers
# --------------------------------------------------------------------------- #
@dataclass
class Hit:
    kind: str                      # "point" | "cell"
    items: list
    xy: Optional[tuple] = None
    radius: float = 0.0            # data units (point)
    min_px: float = 7.0
    bbox: Optional[tuple] = None   # (x0, y0, x1, y1) data (cell)
    label: str = ""

    def contains(self, ax, px, py) -> bool:
        if self.kind == "point":
            c = ax.transData.transform(self.xy)
            scale = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
            return math.hypot(px - c[0], py - c[1]) <= max(self.min_px, self.radius * scale)
        x, y = ax.transData.inverted().transform((px, py))
        x0, y0, x1, y1 = self.bbox
        return x0 <= x <= x1 and y0 <= y <= y1

    def anchor(self):
        if self.kind == "point":
            return self.xy
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2, (y0 + y1) / 2)


def _mix(color, other, f):
    a, b = np.array(to_rgb(color)), np.array(to_rgb(other))
    return tuple(a * (1 - f) + b * f)


def _palette(categories):
    base = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#17becf", "#e377c2",
            "#bcbd22", "#2ca02c", "#8c564b", "#f2d600", "#3b3b98", "#00a896"]
    out, i = {}, 0
    for c in sorted(categories):
        if str(c).lower() in ("unknown", "none", ""):
            out[c] = "#8c8c8c"
        else:
            out[c] = base[i % len(base)]
            i += 1
    return out


def _badges(ax, ds: Dataset, extra: Optional[list] = None, below: bool = False):
    items = []
    if ds.review:
        items.append((f"NEEDS REVIEW: {len(ds.review)} (excluded)", "#b91c1c"))
    if ds.untagged:
        items.append((f"UNTAGGED HANDEDNESS: {len(ds.untagged)} (raw X)", "#7e22ce"))
    if ds.unplaced:
        items.append((f"NO COORDS: {len(ds.unplaced)} (not plotted)", "#475569"))
    items += extra or []
    for i, (txt, col) in enumerate(items):
        x, y = (0.0, -0.012 - i * 0.024) if below else (0.015, 0.995 - i * 0.033)
        ax.text(x, y, txt, transform=ax.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold", color="white", zorder=200,
                bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none", alpha=0.95))


def _empty_note(ax, ds, x=0.5, y=0.5):
    if not ds.placed:
        ax.text(x, y, "No deliveries match the current filters", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color="#222", zorder=150,
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#999", alpha=0.9))


def _subtitle(ds: Dataset) -> str:
    v = ds.view
    o = "Batter-relative (Off/Stumps/Leg)" if v.orientation == "batter" else "Camera view (raw X)"
    if v.orientation == "batter" and v.unknown_hand_as:
        o += f" | untagged -> {v.unknown_hand_as}"
    return f"{o}  |  N = {len(ds.placed)} wickets"


# --------------------------------------------------------------------------- #
# OUTPUT 1: top-down Gaussian density heatmap
# --------------------------------------------------------------------------- #
def render_heatmap(ax, ds: Dataset) -> list:
    v = ds.view
    ymax = PITCH_LEN if v.zoom == "full" else HALF_ZOOM_Y
    ax.set_facecolor(GRASS_A)
    ax.add_patch(Rectangle((-PITCH_HALF_W, 0), 2 * PITCH_HALF_W, ymax, fc=TURF, ec="none", zorder=1))

    pts = ds.bounce
    gx, gy, Z = gaussian_kde_grid([d.x for d in pts], [d.y for d in pts],
                                  (-PITCH_HALF_W, PITCH_HALF_W), (0.0, ymax))
    im = ax.imshow(Z, extent=(gx[0], gx[-1], gy[-1], gy[0]), origin="upper", cmap=HEAT_CMAP,
                   vmin=0, vmax=1, interpolation="bicubic", aspect="equal", zorder=2)

    w = dict(color="white", lw=1.6, zorder=4, solid_capstyle="butt")
    ends = [0.0] + ([PITCH_LEN] if v.zoom == "full" else [])
    for e in ends:                                    # bowling creases + stumps
        ax.plot([-RETURN_X, RETURN_X], [e, e], **w)
        for sx in (-STUMP_HALF, 0, STUMP_HALF):
            ax.add_patch(Circle((sx, e), STUMP_R, fc="#222", ec="white", lw=0.6, zorder=6))
    for pc in (POPPING_NEAR,) + ((POPPING_FAR,) if v.zoom == "full" else ()):
        ax.plot([-PITCH_HALF_W, PITCH_HALF_W], [pc, pc], **w)
    for rx in (-RETURN_X, RETURN_X):                  # return creases
        ax.plot([rx, rx], [0, ymax], **w)
    for sx in (-STUMP_HALF, STUMP_HALF):              # dashed stump corridor
        ax.plot([sx, sx], [0, ymax], color="#222", lw=1.0, ls=(0, (4, 3)), zorder=4)
    # length dividers + labels
    dividers = [2.0, 6.0, 8.0, HALFWAY]
    for dy in dividers:
        if dy < ymax:
            ax.plot([-PITCH_HALF_W, PITCH_HALF_W + 0.1], [dy, dy], color="#222", lw=0.9,
                    ls=(0, (6, 3)), zorder=4)
    edges = [0.0] + dividers + [min(SHORT_MAX, ymax)]
    names = ["Yorker", "Full Length", "Good Length", "Short of good\nlength", "Short Length"]
    for i, n in enumerate(names):
        lo, hi = edges[i], edges[i + 1]
        if lo < ymax:
            ax.text(PITCH_HALF_W + 0.15, (lo + min(hi, ymax)) / 2, n, color="white", fontsize=8,
                    va="center", ha="left", fontweight="bold", zorder=5,
                    path_effects=[pe.withStroke(linewidth=2, foreground="#1b3a1e")])
    ax.text(0, -0.22, "STRIKER'S END", ha="center", va="bottom", color="white", fontsize=8, zorder=5)
    ax.text(-PITCH_HALF_W - 0.1, ymax * 0.5, "OFF" if v.orientation == "batter" else "LEFT",
            rotation=90, ha="right", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(PITCH_HALF_W + 0.05, -0.22, "LEG" if v.orientation == "batter" else "RIGHT",
            ha="left", va="bottom", color="white", fontsize=9, fontweight="bold")

    hits = []
    if v.show_dots:
        for d in pts:
            ax.scatter([d.x], [d.y], s=26, fc="white", ec="#111", lw=0.9, zorder=8)
            hits.append(Hit("point", [d], xy=(d.x, d.y)))

    ax.set_xlim(-1.95, 3.0)
    ax.set_ylim(ymax + 0.3, -0.5)
    ax.set_xticks([])
    ax.set_yticks(np.arange(0, ymax + 0.1, 2.0 if v.zoom == "half" else 4.0))
    ax.set_ylabel("Y from striker's stumps (m)")
    for s in ax.spines.values():
        s.set_visible(False)
    cax = ax.inset_axes([1.03, 0.25, 0.035, 0.5])
    cax.imshow(np.linspace(1, 0, 256)[:, None], aspect="auto", cmap=HEAT_CMAP_BAR, extent=(0, 1, 0, 1))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([0, 0.5, 1])
    cax.set_yticklabels(["0", "0.5", "1.0 (peak)"], fontsize=8)
    cax.set_title("Density", fontsize=8)
    ax.set_title(f"Bounce Density (Gaussian KDE σx={KDE_SX} m, σy={KDE_SY} m)\n{_subtitle(ds)}",
                 fontsize=10)
    _badges(ax, ds, [(f"FULL TOSS: {len(ds.full_toss)} (not in density)", "#c2410c")],
            below=True)
    _empty_note(ax, ds)
    return hits


# --------------------------------------------------------------------------- #
# OUTPUT 2: 6x5 zone matrix
# --------------------------------------------------------------------------- #
def render_zone_matrix(ax, ds: Dataset) -> list:
    M = zone_counts(ds)
    mx = M.max() if M.size else 0
    cells: dict = {}
    for d in ds.placed:
        if d.len_idx is not None:
            cells.setdefault((d.len_idx, d.line_idx), []).append(d)
    hits = []
    for r in range(6):
        for c in range(5):
            n = int(M[r, c])
            fc = "white" if n == 0 else ORANGE_CMAP(0.18 + 0.82 * n / mx)
            ax.add_patch(Rectangle((c, r), 1, 1, fc=fc, ec="#d6d6d6", lw=0.8, zorder=2))
            if n:
                t = n / mx
                ax.text(c + 0.5, r + 0.5, f"{n}W", ha="center", va="center", fontsize=15,
                        fontweight="bold", color="white" if t > 0.45 else "#5a2a00", zorder=5)
                hits.append(Hit("cell", cells[(r, c)], bbox=(c, r, c + 1, r + 1),
                                label=f"{LENGTH_ROWS[r][0]} / {ds.line_names[c]}: {n}W"))
    for r in range(0, 7):                              # dashed dividers incl. label axis
        ax.plot([-2.45, 5], [r, r], color="#444", lw=1.0, ls=(0, (5, 3)), zorder=6)
    for r in range(6):
        ax.text(-0.12, r + 0.42, LENGTH_ROWS[r][0], ha="right", va="center", fontsize=11,
                fontweight="bold", color="#222")
        ax.text(-0.12, r + 0.72, LENGTH_RANGES[r], ha="right", va="center", fontsize=8, color="#777")
    for c, name in enumerate(ds.line_names):
        ax.text(c + 0.5, -0.18, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color="#222")
    ax.text(0.0, -0.78, "←  OFF" if ds.view.orientation == "batter" else "←  LEFT",
            fontsize=8, color="#666", ha="left")
    ax.text(5.0, -0.78, "LEG  →" if ds.view.orientation == "batter" else "RIGHT  →",
            fontsize=8, color="#666", ha="right")
    ax.set_xlim(-2.5, 5.05)
    ax.set_ylim(6.05, -1.05)
    ax.axis("off")
    ax.set_title(f"Pitch Zone Matrix: Length × Line\n{_subtitle(ds)}\nCell shade ∝ share of wickets",
                 fontsize=10)
    _badges(ax, ds)
    _empty_note(ax, ds, x=0.62, y=0.5)
    return hits


# --------------------------------------------------------------------------- #
# OUTPUT 3: perspective pitch map
# --------------------------------------------------------------------------- #
CANVAS_W, CANVAS_H = 1000, 1100


class Perspective:
    """Fixed projective map M_mcc_to_perspective: MCC plane (X, Y metres) -> canvas px."""

    def __init__(self, ymax: float):
        self.ymax = ymax
        far_y, near_y, cx = 170.0, 1010.0, CANVAS_W / 2
        src = [(-PITCH_HALF_W, 0), (PITCH_HALF_W, 0), (PITCH_HALF_W, ymax), (-PITCH_HALF_W, ymax)]
        dst = [(cx - 125, far_y), (cx + 125, far_y), (cx + 380, near_y), (cx - 380, near_y)]
        A, b = [], []
        for (x, y), (u, v) in zip(src, dst):
            A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
            A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
        h = np.linalg.solve(np.array(A, float), np.array(b, float))
        self.M = np.append(h, 1.0).reshape(3, 3)

    def project(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        p = self.M @ np.vstack([x.ravel(), y.ravel(), np.ones(x.size)])
        return (p[0] / p[2]).reshape(x.shape), (p[1] / p[2]).reshape(x.shape), p[2].reshape(x.shape)

    def px_per_m(self, y) -> float:
        u0, _, _ = self.project(-PITCH_HALF_W, y)
        u1, _, _ = self.project(PITCH_HALF_W, y)
        return float(u1 - u0) / (2 * PITCH_HALF_W)

    def poly(self, pts):
        arr = np.array(pts, float)
        u, v, w = self.project(arr[:, 0], arr[:, 1])
        return None if np.any(w <= 0.05) else np.column_stack([u, v])


_BATTER_PARTS = [  # (dx, height) metres; right-handed silhouette, leg side = +dx
    [(-0.18, 0), (-0.06, 0), (-0.03, 0.85), (-0.15, 0.85)],
    [(0.04, 0), (0.16, 0), (0.15, 0.85), (0.03, 0.85)],
    [(-0.22, 0.85), (0.20, 0.85), (0.26, 1.45), (0.12, 1.53), (-0.12, 1.53), (-0.26, 1.45)],
    [(-0.34, 0.02), (-0.28, 0.02), (-0.18, 0.80), (-0.25, 0.83)],
]


def _draw_sphere(ax, u, v, r, color, z):
    ax.add_patch(Ellipse((u + 0.25 * r, v + 0.9 * r), 2.3 * r, 0.8 * r, fc="black", ec="none",
                         alpha=0.28, zorder=z))
    ax.add_patch(Circle((u, v), r, fc=_mix(color, "black", 0.28), ec=_mix(color, "black", 0.5),
                        lw=0.6, zorder=z + 0.01))
    n = 6
    for k in range(n):                                # radial-gradient highlight
        t = k / (n - 1)
        ax.add_patch(Circle((u - 0.30 * r * t, v - 0.32 * r * t), r * (0.95 - 0.72 * t),
                            fc=_mix(color, "white", 0.04 + 0.7 * t ** 1.3), ec="none",
                            zorder=z + 0.02 + 0.005 * k))
    ax.add_patch(Circle((u - 0.36 * r, v - 0.40 * r), 0.17 * r, fc="white", ec="none", alpha=0.85,
                        zorder=z + 0.06))


def render_pitch_map(ax, ds: Dataset) -> list:
    v = ds.view
    pts = [d for d in ds.placed if not d.is_full_toss or v.map_full_tosses]
    ymax = max([DEFAULT_MAP_Y] + [d.y + 0.5 for d in pts])      # auto-expand for long balls
    P = Perspective(ymax)
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), CANVAS_W, CANVAS_H, fc=GRASS_A, ec="none", zorder=0))
    # mowing stripes projected through the same matrix
    y_lo, y_hi, step = -12.0, ymax * 1.25, 2.0
    for i, y0 in enumerate(np.arange(y_lo, y_hi, step)):
        if i % 2:
            q = P.poly([(-40, y0), (40, y0), (40, y0 + step), (-40, y0 + step)])
            if q is not None:
                ax.add_patch(Polygon(q, fc=GRASS_B, ec="none", zorder=0.5))
    # turf, stump channel
    ax.add_patch(Polygon(P.poly([(-PITCH_HALF_W, 0), (PITCH_HALF_W, 0), (PITCH_HALF_W, ymax),
                                 (-PITCH_HALF_W, ymax)]), fc=TURF, ec="#a89468", lw=1, zorder=1))
    ax.add_patch(Polygon(P.poly([(-STUMP_HALF, 0), (STUMP_HALF, 0), (STUMP_HALF, ymax),
                                 (-STUMP_HALF, ymax)]), fc="#6b5a3a", ec="none", alpha=0.28, zorder=2))
    # creases
    ln = dict(color="white", lw=2.2, zorder=3, solid_capstyle="butt")
    segs = [((-RETURN_X, 0), (RETURN_X, 0)), ((-PITCH_HALF_W, POPPING_NEAR), (PITCH_HALF_W, POPPING_NEAR)),
            ((-RETURN_X, 0), (-RETURN_X, ymax)), ((RETURN_X, 0), (RETURN_X, ymax))]
    if ymax >= POPPING_FAR:
        segs.append(((-PITCH_HALF_W, POPPING_FAR), (PITCH_HALF_W, POPPING_FAR)))
    for (x0, y0), (x1, y1) in segs:
        u, w, _ = P.project([x0, x1], [y0, y1])
        ax.plot(u, w, **ln)
    # distance ticks on the left edge
    for lab, ym in [("STUMPS-", 0.0), ("2M-", 2.0), ("4M-", 4.0), ("6M-", 6.0), ("8M-", 8.0),
                    ("HALFWAY-", HALFWAY)]:
        if ym <= ymax:
            u, w, _ = P.project(-PITCH_HALF_W, ym)
            ax.text(float(u) - 8, float(w), lab, ha="right", va="center", fontsize=12,
                    fontweight="bold", color="white", zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="#14301a")])
    # batter silhouette: mirrored automatically with handedness
    hands = [d.hand_used for d in ds.placed if d.hand_used in ("RHB", "LHB")]
    if v.orientation == "batter":
        sign = 1
    else:
        sign = -1 if hands.count("LHB") > hands.count("RHB") else 1
    bu, bv, _ = P.project(sign * 0.75, 0.9)
    s = P.px_per_m(0.9)
    for part in _BATTER_PARTS:
        ax.add_patch(Polygon([(float(bu) + sign * dx * s, float(bv) - h * s) for dx, h in part],
                             fc="black", ec="black", alpha=0.20, lw=0.8, zorder=3.5))
    ax.add_patch(Ellipse((float(bu), float(bv) - 1.67 * s), 0.26 * s, 0.30 * s, fc="black",
                         ec="black", alpha=0.20, zorder=3.5))
    # 3D-style stumps at Y = 0
    su, sv, _ = P.project(0, 0)
    s0 = P.px_per_m(0.0)
    ax.add_patch(Ellipse((float(su), float(sv) + 2), 0.55 * s0, 0.07 * s0, fc="black", alpha=0.25,
                         ec="none", zorder=4))
    for sx in (-STUMP_HALF, 0, STUMP_HALF):
        cu = float(P.project(sx, 0)[0])
        wdt = 0.036 * s0 * 1.6
        ax.add_patch(Rectangle((cu - wdt / 2, float(sv) - STUMP_H * s0), wdt / 2, STUMP_H * s0,
                               fc="#fff8e1", ec="none", zorder=4.1))
        ax.add_patch(Rectangle((cu, float(sv) - STUMP_H * s0), wdt / 2, STUMP_H * s0,
                               fc="#cdbf94", ec="none", zorder=4.1))
    for sx0 in (-STUMP_HALF / 2, STUMP_HALF / 2):
        cu = float(P.project(sx0, 0)[0])
        ax.add_patch(Rectangle((cu - 0.055 * s0, float(sv) - STUMP_H * s0 - 0.02 * s0),
                               0.11 * s0, 0.02 * s0, fc="#8b5a2b", ec="none", zorder=4.2))

    # markers, far -> near
    cats = sorted({d.category(v.color_by) for d in pts})
    pal = _palette(cats)
    hits = []
    for i, d in enumerate(sorted(pts, key=lambda q: q.y)):
        u, w, _ = P.project(d.x, d.y)
        u, w = float(u), float(w)
        r = 0.05 * P.px_per_m(d.y) + 3.0                     # mild growth with depth
        _draw_sphere(ax, u, w, r, pal[d.category(v.color_by)], 10 + i * 0.2)
        hits.append(Hit("point", [d], xy=(u, w), radius=r, min_px=6))
    if cats and pts:
        handles = [Line2D([0], [0], marker="o", ls="", mfc=pal[c], mec=_mix(pal[c], "black", 0.4),
                          ms=9, label=f"{c} ({sum(1 for d in pts if d.category(v.color_by) == c)})")
                   for c in cats]
        leg = ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.92,
                        title={"dismissal_type": "Dismissal", "style": "Bowling style",
                               "bowler": "Bowler", "none": ""}[v.color_by] or None)
        leg.set_zorder(300)
    ax.set_title(f"Pitch Map (bowler's end view, Y 0-{ymax:.0f} m)\n{_subtitle(ds)}", fontsize=10)
    _badges(ax, ds, [(f"FULL TOSS at crease: {len(ds.full_toss)}", "#c2410c")] if v.map_full_tosses
            and ds.full_toss else [])
    _empty_note(ax, ds)
    ax._persp = P  # exposed for summary / debugging
    return hits


# --------------------------------------------------------------------------- #
# Hover text
# --------------------------------------------------------------------------- #
def describe(d: Delivery, view: ViewOptions) -> str:
    return (f"Over {d.over_ball}  |  {d.get('bowler', 'unknown bowler')} ({d.get('bowling_style', '?')})\n"
            f"X {d.x:+.2f} m   Y {d.y:.2f} m   [{'bat-rel' if view.orientation == 'batter' else 'camera'}]"
            f"{'  FULL TOSS' if d.is_full_toss else ''}\n"
            f"Zone: {d.zone_label(view)}\n"
            f"Dismissal: {d.get('dismissal_type', 'unknown')}   Hand: {d.hand_used}\n"
            f"Clip: {d.clip_id}  (click to play)")


def describe_hit(h: Hit, view: ViewOptions) -> str:
    if h.kind == "point":
        return describe(h.items[0], view)
    lines = [h.label] + [f"  {d.over_ball}  {d.get('bowler', '?')}  ({d.get('dismissal_type', '?')})"
                         for d in h.items[:8]]
    if len(h.items) > 8:
        lines.append(f"  +{len(h.items) - 8} more")
    lines.append("click: open clip (click again to cycle)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Summary JSON
# --------------------------------------------------------------------------- #
def _clip_ref(d: Delivery) -> dict:
    return {"clip_id": d.clip_id, "match_id": d.get("match_id"), "over_ball": d.get("over_ball"),
            "video_path": d.raw.get("video_path"),
            "trajectory_overlay_path": d.raw.get("trajectory_overlay_path")}


def _dist(items, keyfn) -> dict:
    out: dict = {}
    for d in items:
        out[str(keyfn(d))] = out.get(str(keyfn(d)), 0) + 1
    n = max(len(items), 1)
    return {k: {"count": c, "share_pct": round(100 * c / n, 1)} for k, c in sorted(out.items())}


def build_summary(ds: Dataset, files: Optional[dict] = None) -> dict:
    M = zone_counts(ds)
    total = int(M.sum())
    bounce = ds.bounce
    ys = np.array([d.y for d in bounce]) if bounce else np.array([])
    xs = np.array([d.x for d in bounce]) if bounce else np.array([])
    gx, gy, Z = gaussian_kde_grid(xs, ys, (-PITCH_HALF_W, PITCH_HALF_W),
                                  (0.0, PITCH_LEN if ds.view.zoom == "full" else HALF_ZOOM_Y))
    peak = None
    if bounce and Z.max() > 0:
        iy, ix = np.unravel_index(int(Z.argmax()), Z.shape)
        peak = [round(float(gx[ix]), 3), round(float(gy[iy]), 3)]
    P = Perspective(max([DEFAULT_MAP_Y] + [d.y + 0.5 for d in ds.placed]))
    f = lambda a, fn: round(float(fn(a)), 3) if len(a) else None  # noqa: E731
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "view": {"orientation": ds.view.orientation, "unknown_hand_as": ds.view.unknown_hand_as,
                 "zoom": ds.view.zoom, "color_by": ds.view.color_by},
        "filters": ds.filters.active(),
        "counts": {"input_total": ds.total_input, "status_ok": ds.ok_all,
                   "needs_review_total": ds.review_all, "needs_review_after_filters": len(ds.review),
                   "ok_after_filters": len(ds.ok), "plotted": len(ds.placed),
                   "full_toss": len(ds.full_toss), "turf_bounces": len(bounce),
                   "in_zone_matrix": total, "unplaced": len(ds.unplaced),
                   "untagged_handedness": len(ds.untagged)},
        "needs_review": [_clip_ref(d) for d in ds.review],
        "unplaced": [{**_clip_ref(d), "reason": d.reason} for d in ds.unplaced],
        "zone_matrix": {"rows": [r[0] for r in LENGTH_ROWS], "columns": ds.line_names,
                        "counts": M.tolist(),
                        "share_pct": (np.round(100 * M / total, 1).tolist() if total else M.tolist())},
        "length_distribution": _dist([d for d in ds.placed if d.len_idx is not None],
                                     lambda d: LENGTH_ROWS[d.len_idx][0]),
        "line_distribution": _dist(ds.placed, lambda d: ds.line_names[d.line_idx]),
        "pitch_stats_turf_bounces": {"mean_y_m": f(ys, np.mean), "median_y_m": f(ys, np.median),
                                     "std_y_m": f(ys, np.std), "mean_x_m": f(xs, np.mean),
                                     "std_x_m": f(xs, np.std)},
        "heatmap": {"kde_sigma_x_m": KDE_SX, "kde_sigma_y_m": KDE_SY, "grid_res_m": KDE_RES,
                    "peak_xy_m": peak},
        "pitch_map": {"y_extent_m": round(P.ymax, 2), "M_mcc_to_perspective": P.M.round(6).tolist()},
        "by_bowler": _dist(ds.placed, lambda d: d.get("bowler", "unknown")),
        "by_bowling_style": _dist(ds.placed, lambda d: d.get("bowling_style", "unknown")),
        "by_dismissal_type": _dist(ds.placed, lambda d: d.get("dismissal_type", "unknown")),
        "files": files or {},
    }


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_all(records: list, filters: Filters, view: ViewOptions, out_dir: str | Path,
               formats=("png", "svg"), dpi: int = 300) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(records, filters, view)
    ymax = PITCH_LEN if view.zoom == "full" else HALF_ZOOM_Y
    specs = [("heatmap_density", render_heatmap, (5.6, min(16, 2.4 + 0.72 * ymax))),
             ("zone_matrix_6x5", render_zone_matrix, (10, 7.6)),
             ("pitch_map_3d", render_pitch_map, (9, 9.9))]
    files = {}
    for name, fn, size in specs:
        fig = Figure(figsize=size, dpi=dpi, facecolor="white")
        ax = fig.add_axes([0.07, 0.04, 0.80, 0.86] if name == "heatmap_density" else [0.03, 0.03, 0.94, 0.88])
        fn(ax, ds)
        for fmt in formats:
            p = out / f"{name}.{fmt}"
            fig.savefig(p, dpi=dpi, bbox_inches="tight" if name != "pitch_map_3d" else None)
            files.setdefault(name, []).append(str(p))
    summary = build_summary(ds, files)
    (out / "summary_stats.json").write_text(json.dumps(summary, indent=2))
    files["summary_stats"] = [str(out / "summary_stats.json")]
    return summary


# --------------------------------------------------------------------------- #
# Interactive UI (matplotlib): hover tooltips, click-to-play, toggles
# --------------------------------------------------------------------------- #
def default_opener(path: str) -> None:
    sysname = platform.system()
    try:
        if sysname == "Windows":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sysname == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        webbrowser.open(Path(path).resolve().as_uri() if Path(path).exists() else path)


def run_interactive(records: list, filters: Filters, view: ViewOptions,
                    opener: Callable[[str], None] = default_opener) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import CheckButtons, RadioButtons

    fig = plt.figure(figsize=(22, 11))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.75, 1.3, 1.1], wspace=0.28, left=0.04, right=0.98,
                          top=0.9, bottom=0.05)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    renderers = [render_heatmap, render_zone_matrix, render_pitch_map]
    state = {"hits": [[], [], []], "ann": [None] * 3, "cycle": {}, "ds": None}

    ctrl = plt.figure(figsize=(4.6, 9))
    ctrl.suptitle("Controls", fontweight="bold")
    keep = []

    def clip_open(d: Delivery):
        if d.clip_path:
            print(f"[open] {d.clip_id}: {d.clip_path}")
            opener(d.clip_path)
        else:
            print(f"[open] {d.clip_id}: no video_path / trajectory_overlay_path")

    def redraw():
        ds = build_dataset(records, filters, view)
        state["ds"] = ds
        for i, (ax, fn) in enumerate(zip(axes, renderers)):
            for c in list(ax.child_axes):
                c.remove()
            ax.clear()
            ax.set_axis_on()
            state["hits"][i] = fn(ax, ds)
            ann = ax.annotate("", xy=(0, 0), xytext=(14, 14), textcoords="offset points", fontsize=8,
                              bbox=dict(boxstyle="round", fc="#fffbe6", ec="#555", alpha=0.97), zorder=999,
                              annotation_clip=False)
            ann.set_visible(False)
            state["ann"][i] = ann
        fig.suptitle(f"Cricket Pitch Analytics: {len(ds.placed)} wickets plotted | "
                     f"{len(ds.review)} need review", fontsize=13, fontweight="bold")
        fig.canvas.draw_idle()
        # quick-jump list for unverified clips
        rax.clear(); rax.axis("off")
        rax.set_title(f"Needs review ({len(ds.review)}): click to open", fontsize=9, loc="left",
                      color="#b91c1c")
        for j, d in enumerate(ds.review[:14]):
            t = rax.text(0.0, 1 - j * 0.07, f"• {d.clip_id}  {d.over_ball}", fontsize=8, picker=True,
                         va="top", transform=rax.transAxes)
            t._delivery = d
        ctrl.canvas.draw_idle()

    def find(i, ev):
        for h in reversed(state["hits"][i]):
            if h.contains(axes[i], ev.x, ev.y):
                return h
        return None

    def on_move(ev):
        for i, ax in enumerate(axes):
            if ev.inaxes is ax:
                h = find(i, ev)
                ann = state["ann"][i]
                if h:
                    ann.xy = h.anchor()
                    ann.set_text(describe_hit(h, view))
                    ann.set_visible(True)
                    fig.canvas.draw_idle()
                elif ann.get_visible():
                    ann.set_visible(False)
                    fig.canvas.draw_idle()
                return

    def on_click(ev):
        for i, ax in enumerate(axes):
            if ev.inaxes is ax:
                h = find(i, ev)
                if h:
                    key = (i, id(h.items[0]), len(h.items), h.bbox)
                    k = state["cycle"].get(key, 0)
                    clip_open(h.items[k % len(h.items)])
                    state["cycle"][key] = k + 1
                return

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("button_press_event", on_click)
    ctrl.canvas.mpl_connect("pick_event", lambda e: clip_open(e.artist._delivery)
                            if hasattr(e.artist, "_delivery") else None)

    def radio(rect, title, labels, current, setter):
        a = ctrl.add_axes(rect)
        a.set_title(title, fontsize=9, loc="left", fontweight="bold")
        r = RadioButtons(a, labels, active=labels.index(current))
        r.on_clicked(lambda lab: (setter(lab), redraw()))
        keep.append(r)

    radio([0.05, 0.82, 0.9, 0.11], "Orientation", ["batter", "camera"], view.orientation,
          lambda s: setattr(view, "orientation", s))
    radio([0.05, 0.66, 0.9, 0.13], "Untagged handedness as", ["none", "RHB", "LHB"],
          view.unknown_hand_as or "none",
          lambda s: setattr(view, "unknown_hand_as", None if s == "none" else s))
    radio([0.05, 0.54, 0.9, 0.10], "Heatmap zoom", ["half", "full"], view.zoom,
          lambda s: setattr(view, "zoom", s))
    radio([0.05, 0.37, 0.9, 0.15], "Colour map dots by", ["dismissal_type", "style", "bowler", "none"],
          view.color_by, lambda s: setattr(view, "color_by", s))
    cax = ctrl.add_axes([0.05, 0.27, 0.9, 0.08])
    cb = CheckButtons(cax, ["Bounce dots", "Full tosses on map"], [view.show_dots, view.map_full_tosses])

    def on_check(lab):
        if lab == "Bounce dots":
            view.show_dots = not view.show_dots
        else:
            view.map_full_tosses = not view.map_full_tosses
        redraw()
    cb.on_clicked(on_check)
    keep.append(cb)
    rax = ctrl.add_axes([0.05, 0.02, 0.9, 0.23])
    redraw()
    plt.show()


# --------------------------------------------------------------------------- #
# Demo data & CLI
# --------------------------------------------------------------------------- #
def make_demo(n: int = 80, seed: int = 7) -> list:
    rng = np.random.default_rng(seed)
    bowlers = [("A. Khan", "pace"), ("J. Smith", "pace"), ("R. Patel", "spin"), ("M. Lee", "spin")]
    dism = ["bowled", "lbw", "caught", "caught behind", "stumped"]
    out = []
    for i in range(n):
        b, style = bowlers[rng.integers(len(bowlers))]
        hand = rng.choice(["RHB", "LHB", "unknown"], p=[0.68, 0.25, 0.07])
        ft = rng.random() < 0.08
        y = float(np.clip(rng.normal(5.6 if style == "pace" else 6.4, 1.9), 0.2, 12))
        if rng.random() < 0.05:
            y = float(rng.uniform(14.5, 17.5))                       # exercise auto-expansion
        x = float(rng.normal(-0.15, 0.38))
        rec = {"clip_id": f"clip_{i:03d}", "video_path": f"clips/clip_{i:03d}.mp4",
               "trajectory_overlay_path": f"clips/clip_{i:03d}_overlay.mp4",
               "status": "needs_review" if rng.random() < 0.08 else "ok", "is_full_toss": bool(ft),
               "pitching_point": None if ft else {"x_meters": x, "y_meters": y, "x_px_ref": 0.0,
                                                  "y_px_ref": 0.0, "t_bounce": float(rng.uniform(0.2, 0.6))},
               "crossing_point_batting_crease": {"x_meters": x, "y_meters": 0.0} if ft else None,
               "match_id": f"M{rng.integers(1, 4)}", "innings": int(rng.integers(1, 3)),
               "over_ball": f"{rng.integers(1, 50)}.{rng.integers(1, 7)}", "bowler": b,
               "batter_hand": str(hand), "bowling_style": style,
               "dismissal_type": str(rng.choice(dism, p=[0.3, 0.2, 0.25, 0.15, 0.1]))}
        out.append(rec)
    out.append({"clip_id": "clip_nocoords", "status": "ok", "is_full_toss": False,
                "pitching_point": None, "bowler": "A. Khan", "bowling_style": "pace"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="*", help="pipeline JSON file(s), directory, or deliveries.json")
    ap.add_argument("-o", "--out", default="pitch_analytics_out")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--orientation", choices=["batter", "camera"], default="batter")
    ap.add_argument("--unknown-hand-as", choices=["RHB", "LHB"], default=None)
    ap.add_argument("--full-pitch", action="store_true", help="heatmap Y 0..20.12 m (default 0..12.5 m)")
    ap.add_argument("--no-dots", action="store_true")
    ap.add_argument("--color-by", choices=["dismissal_type", "style", "bowler", "none"],
                    default="dismissal_type")
    ap.add_argument("--no-map-full-tosses", action="store_true")
    ap.add_argument("--formats", nargs="+", default=["png", "svg"])
    ap.add_argument("--dpi", type=int, default=300)
    for f in ("match-id", "innings", "bowler", "bowling-style", "batter-hand", "dismissal-type"):
        ap.add_argument(f"--{f}", nargs="+")
    a = ap.parse_args(argv)

    if a.demo:
        records = make_demo()
    elif a.input:
        records = load_records(a.input)
    else:
        ap.error("provide INPUT json/dir or --demo")
    filters = Filters(a.match_id, a.innings, a.bowler, a.bowling_style, a.batter_hand, a.dismissal_type)
    view = ViewOptions(a.orientation, a.unknown_hand_as, "full" if a.full_pitch else "half",
                       not a.no_dots, a.color_by, not a.no_map_full_tosses)
    if a.interactive:
        run_interactive(records, filters, view)
        return 0
    s = export_all(records, filters, view, a.out, tuple(a.formats), a.dpi)
    c = s["counts"]
    print(f"plotted {c['plotted']} | full toss {c['full_toss']} | needs_review {c['needs_review_after_filters']}"
          f" | untagged {c['untagged_handedness']} | unplaced {c['unplaced']}")
    print(f"wrote outputs to {Path(a.out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())