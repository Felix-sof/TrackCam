"""
Scene normality model: what "normal" looks like for ONE fixed camera view,
learned from people's trajectories -- no labels, no hand-drawn zones, no
hand-written rules, and no images or identities stored. Only aggregate
statistics over a coarse grid of the frame.

For every grid cell it accumulates:
  - occupancy           how often a person's ground point is here
  - direction histogram  which way moving people go through here
  - speed statistics     log-speed (in box-heights/s, so perspective cancels)
  - height statistics    how tall a person appears here (learned perspective)
  - dwell histogram      how long people stay put once they stop here
and, for the whole scene, a histogram of how many people are present,
separately per time-of-day bucket (so "3 a.m." and "rush hour" each get
their own idea of normal).

Every query returns a TAIL PROBABILITY -- "how often is something at least
this unusual seen here?" -- plus the evidence it's based on, so the anomaly
layer can explain itself ("99% of people here leave within 40 s") and can
refuse to judge where it hasn't seen enough data yet.

Queries use a 3x3 spatially smoothed copy of the statistics, so a cell's
judgement draws on its neighbours (a path one cell wider than it was during
learning is not "a never-visited area").

ViewManager handles cameras that change view (PTZ presets, tourist webcams
cycling through angles, day/night): each distinct view gets its own model,
recognized by aligning keypoints of the static scene against the view's
reference picture (a small edge-map signature is the fallback, and detects
a camera in motion).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

MODEL_VERSION = 1

DIR_BINS = 16
# Dwell bins (seconds): bin i covers [edges[i], edges[i+1]); the last bin is open-ended.
DWELL_EDGES_S = np.array([0, 2, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560], dtype=np.float64)
N_DWELL = len(DWELL_EDGES_S)
COUNT_BINS = 128
TOD_BUCKETS = 6                 # 4-hour buckets of the local day
TOD_UNKNOWN = TOD_BUCKETS       # extra slot used when no wall-clock time is known
MOVING_SPEED_HS = 0.4           # box-heights/s; below this a person counts as standing

_KERNEL = np.array([[0.25, 0.5, 0.25],
                    [0.5, 1.0, 0.5],
                    [0.25, 0.5, 0.25]])


def tod_bucket(wall_time: datetime | None) -> int:
    if wall_time is None:
        return TOD_UNKNOWN
    return wall_time.hour // (24 // TOD_BUCKETS)


def tod_label(bucket: int) -> str:
    if bucket == TOD_UNKNOWN:
        return "overall"
    span = 24 // TOD_BUCKETS
    return f"{bucket * span:02d}:00-{(bucket + 1) * span:02d}:00"


def _blur(a: np.ndarray) -> np.ndarray:
    """3x3 weighted neighbourhood SUM over the first two (spatial) axes,
    zero-padded. Sums (not averages) so the result still reads as an
    amount of evidence."""
    h, w = a.shape[:2]
    pad = [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2)
    p = np.pad(a, pad)
    out = np.zeros_like(a, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            out += _KERNEL[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def dir_bin(angle_rad: float) -> int:
    return int(round((angle_rad % (2 * math.pi)) / (2 * math.pi) * DIR_BINS)) % DIR_BINS


def dir_name(angle_rad: float) -> str:
    """Image-space direction in words (y grows downward = toward the camera
    for a typical elevated CCTV view)."""
    names = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]
    return names[int(round((angle_rad % (2 * math.pi)) / (math.pi / 4))) % 8]


class SceneModel:
    def __init__(self, grid_w: int = 32, grid_h: int = 18):
        self.grid_w = grid_w
        self.grid_h = grid_h
        shape = (grid_h, grid_w)
        self.occ = np.zeros(shape)
        self.dir_hist = np.zeros(shape + (DIR_BINS,))
        self.spd = np.zeros(shape + (3,))      # n, sum(log v), sum(log v ^ 2)  (moving samples)
        self.hgt = np.zeros(shape + (3,))      # n, sum(log h), sum(log h ^ 2)
        self.dwell = np.zeros(shape + (N_DWELL,))
        self.count_hist = np.zeros((TOD_BUCKETS + 1, COUNT_BINS))
        self.exposure_s = np.zeros(TOD_BUCKETS + 1)
        # Separate days seen per time-of-day bucket: one morning is not
        # "what mornings are like" (a live camera's first morning fired a
        # crowd alarm every few minutes as the street filled up as usual).
        self.count_days = np.zeros(TOD_BUCKETS + 1)       # days with enough watching
        self.count_day = np.full(TOD_BUCKETS + 1, -1.0)    # day (ordinal) being counted
        self.count_day_s = np.zeros(TOD_BUCKETS + 1)       # ... and its watching so far
        self.total_samples = 0.0
        # Spots where something person-shaped never moves (statue, poster,
        # mannequin): [u, v, h_norm] -- loitering is never reported there.
        self.fixtures: list[list[float]] = []
        self.signature: np.ndarray | None = None
        # Small grayscale pictures of this view, under different light.
        self.references: list[np.ndarray] = []
        self._dirty = True
        self._smooth = None

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def cell_of(self, u: float, v: float) -> tuple[int, int]:
        c = min(self.grid_w - 1, max(0, int(u * self.grid_w)))
        r = min(self.grid_h - 1, max(0, int(v * self.grid_h)))
        return r, c

    def add_sample(self, u: float, v: float, h_norm: float, speed_hs: float | None,
                   direction_rad: float | None, weight: float = 1.0) -> None:
        """One observation of one person: ground point (u, v) in [0, 1]
        frame coordinates, apparent height as a fraction of frame height,
        and (if known) speed in box-heights/s and direction of travel."""
        r, c = self.cell_of(u, v)
        self.occ[r, c] += weight
        self.total_samples += weight
        if h_norm > 0:
            lh = math.log(h_norm)
            self.hgt[r, c] += weight * np.array([1.0, lh, lh * lh])
        if speed_hs is not None and speed_hs >= MOVING_SPEED_HS:
            ls = math.log(speed_hs)
            self.spd[r, c] += weight * np.array([1.0, ls, ls * ls])
            if direction_rad is not None:
                self.dir_hist[r, c, dir_bin(direction_rad)] += weight
        self._dirty = True

    def add_dwell(self, u: float, v: float, seconds: float, weight: float = 1.0) -> None:
        r, c = self.cell_of(u, v)
        b = int(np.searchsorted(DWELL_EDGES_S, seconds, side="right") - 1)
        self.dwell[r, c, max(0, min(N_DWELL - 1, b))] += weight
        self._dirty = True

    def add_count(self, count: int, bucket: int, seconds: float, day: int | None = None,
                  min_day_s: float = 1800.0) -> None:
        """One periodic sample of how many people are in view. `day` (a date
        ordinal) counts separate days: a day counts once this bucket was
        watched for `min_day_s` on it."""
        self.count_hist[bucket, min(COUNT_BINS - 1, max(0, int(count)))] += 1
        self.exposure_s[bucket] += seconds
        if day is not None:
            if self.count_day[bucket] != day:
                self.count_day[bucket], self.count_day_s[bucket] = day, 0.0
            before = self.count_day_s[bucket]
            self.count_day_s[bucket] += seconds
            if before < min_day_s <= self.count_day_s[bucket]:
                self.count_days[bucket] += 1
        self._dirty = True

    def add_fixture(self, u: float, v: float, h_norm: float) -> None:
        self.fixtures.append([float(u), float(v), float(h_norm)])

    def is_fixture(self, u: float, v: float, h_norm: float) -> bool:
        for fu, fv, fh in self.fixtures:
            if abs(fu - u) < 0.6 * fh and abs(fv - v) < 0.6 * fh:
                return True
        return False

    def decay(self, factor: float) -> None:
        """Exponential forgetting, so the model follows a scene that
        changes for good (new path, moved bench) instead of flagging it
        forever."""
        for name in ("occ", "dir_hist", "spd", "hgt", "dwell", "count_hist", "exposure_s"):
            setattr(self, name, getattr(self, name) * factor)
        self.total_samples *= factor
        self._dirty = True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def _smoothed(self):
        if self._dirty or self._smooth is None:
            occ = _blur(self.occ)
            q = occ + 0.05   # small prior: an unvisited cell is rare, not impossible
            q = q / q.sum()
            order = np.sort(q.ravel())
            self._smooth = {
                "occ": occ,
                "q": q,
                "q_sorted": order,
                "q_cum": np.cumsum(order),
                "dir": _blur(self.dir_hist),
                "spd": _blur(self.spd),
                "hgt": _blur(self.hgt),
                "dwell": _blur(self.dwell),
            }
            self._dirty = False
        return self._smooth

    def location_tail(self, u: float, v: float, radius_cells: int = 0) -> tuple[float, float]:
        """(p, n): p = share of all activity that happens in places at most
        as busy as this one. ~1 on a main path, tiny in never-used areas.
        n = total evidence.

        radius_cells: judge by the BUSIEST cell within this radius instead
        of the cell itself -- so stepping a little off a path (onto the
        verge, between two lanes) isn't "a rarely used spot". Callers
        scale it with the person's apparent size, which makes the tolerance
        roughly constant in metres across the frame."""
        s = self._smoothed()
        r, c = self.cell_of(u, v)
        k = max(0, int(radius_cells))
        qc = s["q"][max(0, r - k):r + k + 1, max(0, c - k):c + k + 1].max()
        idx = int(np.searchsorted(s["q_sorted"], qc, side="right")) - 1
        p = float(s["q_cum"][idx]) if idx >= 0 else float(qc)
        return p, self.total_samples

    def direction_prob(self, u: float, v: float, direction_rad: float):
        """(p, n, dominant_rad): p = share of moving people here whose
        direction is within ~34 degrees of this one."""
        s = self._smoothed()
        r, c = self.cell_of(u, v)
        hist = s["dir"][r, c]
        n = float(hist.sum())
        b = dir_bin(direction_rad)
        near = hist[b] + hist[(b - 1) % DIR_BINS] + hist[(b + 1) % DIR_BINS]
        a = 0.05
        p = float((near + 3 * a) / (n + DIR_BINS * a))
        angles = np.arange(DIR_BINS) * (2 * math.pi / DIR_BINS)
        vx, vy = float((hist * np.cos(angles)).sum()), float((hist * np.sin(angles)).sum())
        dominant = math.atan2(vy, vx) if n > 0 else None
        return p, n, dominant

    def speed_stats(self, u: float, v: float):
        """(n, typical_speed_hs, log_std) of MOVING people here."""
        s = self._smoothed()
        r, c = self.cell_of(u, v)
        n, s1, s2 = s["spd"][r, c]
        if n <= 0:
            return 0.0, None, None
        mean = s1 / n
        std = math.sqrt(max(s2 / n - mean * mean, 0.0))
        return float(n), math.exp(mean), std

    def speed_z(self, u: float, v: float, speed_hs: float, min_log_std: float = 0.25):
        """(z, n, typical): how many standard deviations FASTER than the
        people who usually move through here (log-speed)."""
        n, typical, std = self.speed_stats(u, v)
        if n <= 0 or speed_hs <= 0:
            return 0.0, n, typical
        z = (math.log(speed_hs) - math.log(typical)) / max(std, min_log_std)
        return z, n, typical

    def expected_height(self, u: float, v: float):
        """(n, h_norm, log_std): learned apparent person height here."""
        s = self._smoothed()
        r, c = self.cell_of(u, v)
        n, s1, s2 = s["hgt"][r, c]
        if n <= 0:
            return 0.0, None, None
        mean = s1 / n
        return float(n), math.exp(mean), math.sqrt(max(s2 / n - mean * mean, 0.0))

    def perspective_height(self, v: float):
        """Apparent person height expected at image row `v` from the GROUND
        PLANE alone: on level ground a pinhole camera shows people's height
        roughly linearly in the row their feet are on, so one line fitted to
        every cell people were seen in predicts heights where none were.
        Returns (h_norm, log_std, within_observed_rows) or None when there's
        too little to fit or the line says nobody could stand here (at or
        above the horizon)."""
        fit = self._perspective_fit()
        if fit is None:
            return None
        a, b, log_std, v_lo, v_hi = fit
        h = a * v + b
        if h <= 0.005:
            return None
        return h, log_std, v_lo <= v <= v_hi

    def _perspective_fit(self):
        key = int(self.total_samples // 500)
        if getattr(self, "_persp_key", None) == key:
            return self._persp
        n, s1, s2 = self.hgt[..., 0], self.hgt[..., 1], self.hgt[..., 2]
        ok = n >= 5
        fit = None
        if ok.sum() >= 4:
            rows = (np.arange(self.grid_h) + 0.5) / self.grid_h
            v = np.broadcast_to(rows[:, None], n.shape)[ok]
            w = n[ok]
            mean_log = s1[ok] / w
            h = np.exp(mean_log)
            A = np.stack([v, np.ones_like(v)], axis=1) * np.sqrt(w)[:, None]
            (a, b), *_ = np.linalg.lstsq(A, h * np.sqrt(w), rcond=None)
            pred = np.clip(a * v + b, 1e-4, None)
            within = np.clip(s2[ok] / w - mean_log ** 2, 0.0, None)        # spread inside a cell
            between = (mean_log - np.log(pred)) ** 2                        # misfit of the line
            log_std = float(np.sqrt(np.sum(w * (within + between)) / np.sum(w)))
            fit = (float(a), float(b), log_std, float(v.min()), float(v.max()))
        self._persp_key, self._persp = key, fit
        return fit

    def dwell_tail(self, u: float, v: float, seconds: float):
        """(p, n, p99_s): p = share of stops here that lasted at least about
        this long; p99_s = time within which 99% of stops here ended."""
        s = self._smoothed()
        r, c = self.cell_of(u, v)
        hist = s["dwell"][r, c]
        n = float(hist.sum())
        # Count the bin CONTAINING `seconds` as ">= seconds" (conservative:
        # errs toward "not unusual").
        b = int(np.searchsorted(DWELL_EDGES_S, seconds, side="right") - 1)
        b = max(0, min(N_DWELL - 1, b))
        ge = float(hist[b:].sum())
        p = (ge + 0.5) / (n + 1.0)
        p99 = None
        if n > 0:
            cum = np.cumsum(hist) / n
            k = int(np.searchsorted(cum, 0.99))
            p99 = float(DWELL_EDGES_S[k + 1]) if k + 1 < N_DWELL else float(DWELL_EDGES_S[-1])
        return p, n, p99

    def count_tail(self, count: int, bucket: int):
        """(p, exposure_s, p95_count) for "at least `count` people in view"
        in this time-of-day bucket."""
        hist = self.count_hist[bucket]
        total = float(hist.sum())
        k = min(COUNT_BINS - 1, max(0, int(count)))
        p = (float(hist[k:].sum()) + 0.5) / (total + 1.0)
        p95 = None
        if total > 0:
            p95 = int(np.searchsorted(np.cumsum(hist) / total, 0.95))
        return p, float(self.exposure_s[bucket]), p95

    def normal_map(self):
        """For visualization: (occupancy grid, dominant direction per cell
        or NaN, flow coherence 0..1 per cell, moving evidence per cell)."""
        s = self._smoothed()
        hist = s["dir"]
        n = hist.sum(axis=2)
        angles = np.arange(DIR_BINS) * (2 * math.pi / DIR_BINS)
        vx = (hist * np.cos(angles)).sum(axis=2)
        vy = (hist * np.sin(angles)).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            coherence = np.where(n > 0, np.hypot(vx, vy) / n, 0.0)
        dominant = np.where(n > 0, np.arctan2(vy, vx), np.nan)
        return s["occ"], dominant, coherence, n

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": MODEL_VERSION, "grid_w": self.grid_w, "grid_h": self.grid_h,
                "total_samples": self.total_samples, "fixtures": self.fixtures,
                "saved": datetime.now().isoformat(timespec="seconds")}
        arrays = dict(occ=self.occ, dir_hist=self.dir_hist, spd=self.spd, hgt=self.hgt,
                      dwell=self.dwell, count_hist=self.count_hist, exposure_s=self.exposure_s,
                      count_days=self.count_days, count_day=self.count_day,
                      count_day_s=self.count_day_s)
        if self.signature is not None:
            arrays["signature"] = self.signature
        if self.references:
            arrays["reference"] = np.stack(self.references)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "SceneModel":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("version") != MODEL_VERSION:
                raise ValueError(f"{path}: unsupported scene model version {meta.get('version')}")
            m = cls(meta["grid_w"], meta["grid_h"])
            for name in ("occ", "dir_hist", "spd", "hgt", "dwell", "count_hist", "exposure_s"):
                setattr(m, name, data[name].astype(np.float64))
            for name in ("count_days", "count_day", "count_day_s"):   # newer files only
                if name in data:
                    setattr(m, name, data[name].astype(np.float64))
            m.signature = data["signature"] if "signature" in data else None
            if "reference" in data:
                ref = data["reference"].astype(np.uint8)
                m.references = [ref] if ref.ndim == 2 else list(ref)
        m.total_samples = float(meta["total_samples"])
        m.fixtures = meta.get("fixtures", [])
        return m


def merge_models(models: list["SceneModel"], max_references: int = 6) -> "SceneModel":
    """One model from several views of the SAME place (a camera that split
    its picture into "night" and "day" views before views learned to follow
    the light): statistics add up, fixtures and pictures are pooled."""
    if not models:
        raise ValueError("nothing to merge")
    g = (models[0].grid_w, models[0].grid_h)
    if any((m.grid_w, m.grid_h) != g for m in models):
        raise ValueError("models have different grids")
    out = SceneModel(*g)
    for name in ("occ", "dir_hist", "spd", "hgt", "dwell", "count_hist", "exposure_s"):
        setattr(out, name, sum(getattr(m, name) for m in models))
    out.total_samples = float(sum(m.total_samples for m in models))
    # Days: the views were watched on the same days, so they don't add up.
    out.count_days = np.max([m.count_days for m in models], axis=0)
    out.count_day = np.max([m.count_day for m in models], axis=0)
    out.count_day_s = np.sum([np.where(m.count_day == out.count_day, m.count_day_s, 0.0)
                              for m in models], axis=0)
    out.fixtures = [f for m in models for f in m.fixtures]
    biggest = max(models, key=lambda m: m.total_samples)
    out.signature = biggest.signature
    # Pictures: take them in turns from each view (biggest first), so every
    # kind of light is kept when there are more than fit.
    queues = [list(m.references) for m in sorted(models, key=lambda m: -m.total_samples)]
    while len(out.references) < max_references and any(queues):
        for q in queues:
            if q and len(out.references) < max_references:
                out.references.append(q.pop(0))
    return out


# ----------------------------------------------------------------------
# Camera views
# ----------------------------------------------------------------------
def view_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Small, lighting-tolerant fingerprint of what the camera is looking
    at: a blurred edge-magnitude map at 96x54, zero-mean, unit-norm (so a
    dot product of two signatures is their normalized cross-correlation).
    Edges of the static scene (buildings, kerbs) dominate it; people are
    too small at this resolution to move it much."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0).ravel()
    mag -= mag.mean()
    norm = float(np.linalg.norm(mag))
    return mag / norm if norm > 1e-6 else mag


REF_SIZE = (480, 270)
_orb = None
_matcher = None


def view_thumbnail(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    return cv2.resize(gray, REF_SIZE, interpolation=cv2.INTER_AREA)


_clahe = None


def _features(thumb: np.ndarray):
    """ORB keypoints of a view picture, after local contrast equalization
    (CLAHE): the same street at dawn, noon and under Christmas lights then
    yields corners in the same places. Measured on a live street camera: dawn
    vs. day went from 54 inliers spanning 29% of the picture (just under the
    30% needed, so a duplicate view was made) to 163 spanning 55%; night vs.
    day from 6-12 to 24-27 inliers. Other cities stayed at <= 6."""
    global _orb, _clahe
    if _orb is None:
        _orb = cv2.ORB_create(3000)
        _clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return _orb.detectAndCompute(_clahe.apply(thumb), None)


def align_views(ref_features, thumb_features):
    """Similarity transform taking the reference picture onto the current
    one, from ORB keypoints + RANSAC: (inliers, dx, dy, scale, spread) with
    dx, dy as fractions of the picture size and spread = how much of the
    picture the inliers span (the smaller of width/height share), or None. Keypoints on buildings,
    poles and kerbs survive what fooled the edge signature -- low sun with
    long shadows, a car filling the foreground -- while a PTZ move shows up
    as a real shift or zoom."""
    global _matcher
    (ka, da), (kb, db) = ref_features, thumb_features
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    if _matcher is None:
        _matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [p[0] for p in _matcher.knnMatch(da, db, k=2)
            if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 8:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    pts = dst[inliers.ravel() == 1]
    spread = min(float(np.ptp(pts[:, 0])) / REF_SIZE[0], float(np.ptp(pts[:, 1])) / REF_SIZE[1])
    return (int(inliers.sum()), float(M[0, 2]) / REF_SIZE[0], float(M[1, 2]) / REF_SIZE[1],
            float(math.hypot(M[0, 0], M[1, 0])), spread)


class ViewManager:
    """
    Keeps one SceneModel per distinct camera view. Call observe() every
    couple of seconds of stream time:

      - while the picture matches the active view, nothing changes (the
        view's reference signature slowly follows lighting drift);
      - while the camera is visibly MOVING (consecutive signatures
        disagree), `stable` is False -- callers should neither learn nor
        judge anything in that window;
      - once a different picture has held steady for `switch_after`
        checks, it is matched against the known views, or becomes a new one.
        Until then `matched` is False: the active view's statistics no
        longer describe what the camera shows, so callers must not judge
        or learn with them. (Live PTZ cameras tour between presets: judging
        the first seconds after a move with the previous preset's map put a
        'rare zone' alarm on a sign that the old map placed in an empty
        corner.)
    """

    # Thresholds are normalized cross-correlations of two signatures. Measured
    # on real footage, 2 s apart: a FIXED camera over a busy corridor (large
    # people moving through, slight compression/lighting flicker) scores
    # 0.56-0.71; a slowly flying/orbiting camera 0.14-0.36. People-masking
    # the signature didn't widen that gap, so both thresholds sit between.
    def __init__(self, directory: str | Path | None = None, grid_w: int = 32, grid_h: int = 18,
                 match_threshold: float = 0.45, stable_threshold: float = 0.45,
                 switch_after: int = 3, max_views: int = 12,
                 min_inliers: int = 12, max_shift: float = 0.02, max_zoom: float = 0.03,
                 min_spread: float = 0.3, max_references: int = 6, confident_inliers: int = 40):
        self.directory = Path(directory) if directory else None
        self.grid_w, self.grid_h = grid_w, grid_h
        self.match_threshold = match_threshold
        self.stable_threshold = stable_threshold
        self.switch_after = switch_after
        self.max_views = max_views
        # Measured on a live PTZ street camera: same preset in morning sun
        # vs a noon reference -> 64 inliers, 0.1% shift; into the sun with
        # haze and a crowd -> only 16 inliers but still 0.05% shift, 1.000
        # zoom; the other preset -> 14 inliers at 17% shift, 0.67x zoom;
        # another city -> 6. The geometry is the strong signal: chance
        # matches don't agree on "no shift, no zoom". Inliers must also span
        # the picture, so a burned-in timestamp or logo (identical in every
        # view) can't make all views look the same.
        self.min_inliers, self.max_shift, self.max_zoom = min_inliers, max_shift, max_zoom
        self.min_spread = min_spread
        # A view keeps up to max_references pictures; one matched with fewer
        # than confident_inliers (new light, new season) is added, so
        # recognition gets easier over the day instead of harder.
        self.max_references, self.confident_inliers = max_references, confident_inliers
        self._ref_features: dict[int, tuple] = {}
        self.views: list[SceneModel] = []
        self.active = -1
        self.stable = True
        self.matched = True
        self._last_sig = None
        self._mismatches = 0
        self._last_good = None        # keypoints of the latest picture that matched the active view
        if self.directory is not None and self.directory.exists():
            for p in sorted(self.directory.glob("view_*.npz")):
                if p.name.endswith(".tmp.npz"):
                    continue
                self.views.append(SceneModel.load(p))

    @property
    def model(self) -> SceneModel | None:
        return self.views[self.active] if self.active >= 0 else None

    def observe(self, frame_bgr: np.ndarray) -> bool:
        """Returns True if the active view CHANGED with this observation."""
        sig = view_signature(frame_bgr)
        self.stable = self._last_sig is None or float(sig @ self._last_sig) >= self.stable_threshold
        self._last_sig = sig
        thumb = view_thumbnail(frame_bgr)
        feats = _features(thumb)

        if self.active < 0:
            self.active = self._best_match(sig, feats)
            if self.active < 0:
                self.active = self._new_view(sig, thumb)
            self.matched = True
            self._last_good = feats
            return True

        current = self.views[self.active]
        if current.signature is None:
            current.signature = sig
        if self._score(current, sig, feats) is not None:
            self._mismatches = 0
            self.matched = True
            if self.stable:
                ref = 0.97 * current.signature + 0.03 * sig
                current.signature = ref / max(float(np.linalg.norm(ref)), 1e-6)
                self._maybe_add_reference(current, thumb)
            self._last_good = feats
            return False

        # Not like any stored picture of this view -- but if it lines up
        # exactly (no shift, no zoom) with what this camera showed a moment
        # ago, the camera hasn't moved: the light changed (dusk, dawn, a
        # cloud, street lights). Same view; remember this look too.
        if self._last_good is not None and self._aligned(self._last_good, feats):
            self._mismatches = 0
            self.matched = True
            self._add_reference(current, thumb, feats)
            self._last_good = feats
            return False

        self.matched = False
        if not self.stable:
            return False
        self._mismatches += 1
        if self._mismatches < self.switch_after:
            return False
        self._mismatches = 0
        best = self._best_match(sig, feats)
        self.active = best if best >= 0 else self._new_view(sig, thumb)
        self.matched = True
        self._last_good = feats
        return True

    def _aligned(self, ref_feats, feats) -> bool:
        a = align_views(ref_feats, feats)
        if a is None:
            return False
        inliers, dx, dy, scale, spread = a
        return (inliers >= self.min_inliers and max(abs(dx), abs(dy)) <= self.max_shift
                and abs(scale - 1.0) <= self.max_zoom and spread >= self.min_spread)

    def _score(self, model: SceneModel, sig, feats):
        """How well the current picture matches `model`'s view, or None if
        it doesn't. Keypoint alignment when the view has a reference
        picture (score: inliers, ranked above any signature match);
        otherwise the edge signature's correlation."""
        if model.references:
            best = None
            for ref in model.references:
                key = id(ref)
                if key not in self._ref_features:
                    self._ref_features[key] = _features(ref)
                a = align_views(self._ref_features[key], feats)
                if a is None:
                    continue
                inliers, dx, dy, scale, spread = a
                if (inliers >= self.min_inliers and max(abs(dx), abs(dy)) <= self.max_shift
                        and abs(scale - 1.0) <= self.max_zoom and spread >= self.min_spread):
                    best = max(best or 0, inliers)
            self._last_inliers = best
            return None if best is None else 1.0 + best
        if model.signature is None:
            return None
        ncc = float(sig @ model.signature)
        return ncc if ncc >= self.match_threshold else None

    def _best_match(self, sig, feats) -> int:
        best, best_score = -1, -math.inf
        for i, m in enumerate(self.views):
            score = self._score(m, sig, feats)
            if score is not None and score > best_score:
                best, best_score = i, score
        return best

    def _new_view(self, sig, thumb=None) -> int:
        if len(self.views) >= self.max_views:
            # Recycle the view with the least learned data.
            idx = int(np.argmin([m.total_samples for m in self.views]))
            self.views[idx] = SceneModel(self.grid_w, self.grid_h)
        else:
            self.views.append(SceneModel(self.grid_w, self.grid_h))
            idx = len(self.views) - 1
        self.views[idx].signature = sig
        self.views[idx].references = [thumb] if thumb is not None else []
        return idx

    def _maybe_add_reference(self, model: SceneModel, thumb) -> None:
        """Called when the camera is steady on `model`'s view."""
        if not model.references:                          # view saved before references existed
            model.references.append(thumb)
            return
        inliers = getattr(self, "_last_inliers", None)
        if inliers is not None and inliers < self.confident_inliers:
            self._add_reference(model, thumb)

    def _add_reference(self, model: SceneModel, thumb, feats=None) -> None:
        """Add a picture of this view under new light. When full, it replaces
        the stored picture MOST like it (not simply the oldest), so the view
        keeps pictures of night, dawn and noon instead of only the last hour
        -- a camera restarted the next morning must still find a match."""
        if len(model.references) < self.max_references:
            model.references.append(thumb)
            return
        feats = feats if feats is not None else _features(thumb)
        best_i, best_inl = 1, -1
        for i in range(1, len(model.references)):         # the first picture is kept
            ref = model.references[i]
            key = id(ref)
            if key not in self._ref_features:
                self._ref_features[key] = _features(ref)
            a = align_views(self._ref_features[key], feats)
            inl = a[0] if a is not None else 0
            if inl > best_inl:
                best_i, best_inl = i, inl
        old = model.references[best_i]
        self._ref_features.pop(id(old), None)
        model.references[best_i] = thumb

    def save(self) -> None:
        if self.directory is None:
            return
        for i, m in enumerate(self.views):
            m.save(self.directory / f"view_{i:02d}.npz")
