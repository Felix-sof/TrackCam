"""
Scene anomaly monitor: turns the tracker's per-frame output into
EXPLAINED anomaly events, judged against what this particular camera
has learned is normal (src/scene_model.py) -- not against hand-drawn zones
or hand-written rules.

Per person, every `sample_interval_s` of stream time:
  rare_zone      standing/walking somewhere people almost never are
  wrong_way      moving against the dominant flow of this spot
  unusual_speed  much faster than people usually move through this spot
  loitering      stationary far longer than people usually stop here
Per scene:
  crowd          more people in view than is normal for this time of day
  odd_hour       anyone at all in view at an hour when it's normally empty
  group_rush     several people suddenly moving unusually fast at once
                 (scattering / running from something)

Every check is a tail probability from the model ("only 0.2% of people
here go this way"), mapped to a 0..1 score between p_lo and p_hi. Scores
are smoothed over time and an event only opens once the smoothed score has
held above `trigger_level` for a per-kind minimum duration, so a single
jittery detection never fires an alarm. Every event carries a human-
readable reason built from the same numbers.

Learning never stops, but it is guarded against poisoning: a person's
observations are only added to the model `commit_delay_s` after the fact,
and never if they were scored as unusual or were part of an event -- so
someone loitering for an hour doesn't slowly teach the camera that
loitering there is normal.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.control import clean_control, default_control, hours_active, point_in_polygon
from src.scene_model import (
    MOVING_SPEED_HS,
    TOD_UNKNOWN,
    SceneModel,
    ViewManager,
    dir_name,
    tod_bucket,
    tod_label,
)

RARE_ZONE = "rare_zone"
WRONG_WAY = "wrong_way"
SPEED = "unusual_speed"
LOITER = "loitering"
CROWD = "crowd"
ODD_HOUR = "odd_hour"
RUSH = "group_rush"
ZONE = "zone_intrusion"        # someone inside a user-drawn restricted zone
TRACK_KINDS = (RARE_ZONE, WRONG_WAY, SPEED, LOITER, ZONE)
SCENE_KINDS = (CROWD, ODD_HOUR, RUSH)


@dataclass
class AnomalyConfig:
    # No judging until BOTH: enough person-samples (2 per person-second) and
    # enough watching time. A busy square reaches 20k samples in ~10 minutes, a
    # quiet street takes hours -- and that's the point: rarity claims need evidence.
    warmup_samples: float = 20000
    min_warmup_s: float = 600.0
    sample_interval_s: float = 0.5
    velocity_window_s: float = 1.5
    straightness: float = 0.6          # net displacement / path length needed for a direction
    commit_delay_s: float = 10.0
    track_end_s: float = 10.0           # unseen this long -> the track is over
    ema_tau_s: float = 1.0
    trigger_level: float = 0.5
    release_level: float = 0.25
    release_after_s: float = 3.0
    cooldown_s: float = 30.0
    min_duration_s: dict = field(default_factory=lambda: {
        RARE_ZONE: 2.0, WRONG_WAY: 1.5, SPEED: 1.0, LOITER: 0.0,
        CROWD: 4.0, ODD_HOUR: 4.0, RUSH: 0.5, ZONE: 0.0,
    })
    p_lo: float = 1e-2                  # tail probability where a score starts rising
    p_hi: float = 1e-3                  # ... and where it saturates at 1
    min_track_age_s: float = 2.0
    min_box_px: float = 12.0
    min_dir_evidence: float = 40.0
    min_speed_evidence: float = 30.0
    min_dwell_evidence: float = 50.0
    min_count_exposure_s: float = 1800.0
    wrong_way_min_speed_hs: float = 0.6
    # Speeds are in body-heights/s of ground-point motion (1 h/s ~ 1.7 m/s
    # sideways). Walking ~0.8, brisk walking ~1.2, jogging/running >= 2.
    # Relative speed alone isn't enough: ordinary walking paces already span
    # ~2x (strolling tourist vs. hurrying commuter) -- on a live street camera
    # "2x faster than usual here" fired ~15 times an hour on people merely
    # crossing briskly. Only running pace is judged.
    fast_min_speed_hs: float = 2.0
    # A velocity measured across a gap in the track (the person was unseen
    # for this long inside the window) is a guess, not a measurement: it is
    # where tracker hops between people show up. Not judged for speed.
    speed_max_gap_s: float = 1.0
    # Running must be fast at (most) every step, not just in sum: on a live
    # camera a single tracker hop between two people (a passing police car
    # hid one of them) moved the box 0.17 frame-widths in one step and read
    # as "2.9x faster than usual" for a whole velocity window. The median
    # per-step speed in the window must be running pace too -- one hop is
    # one step and can't lift a median; a runner is fast at every step.
    # Loitering, measured over 2.5 h of a busy tourist crossing (107 alarms,
    # none worth a guard's attention): people queueing, waiting with a
    # group, taking photos -- almost all only 1-5 s past the learned p99.
    # So: never before a minute, never before 1.5x what is usual here...
    loiter_min_s: float = 60.0
    loiter_min_ratio: float = 1.5
    # ... one alarm per group, not one per member (a tour group of 15 fired
    # 17), and no repeat for the same spot while it is still recent (a
    # waiting person re-detected under a new ID, or shifting half a step,
    # fired again and again).
    loiter_group_radius_h: float = 2.0
    # A reported spot stays reported while anyone keeps standing there, and
    # this long after the last of them left (a waiting group whose members
    # were re-detected under new IDs fired again exactly 300 s after the first
    # alarm while the group never moved).
    loiter_repeat_s: float = 300.0
    # A person cut off by the frame edge is only partly seen: their box (and
    # with it their position) is unreliable, and they are usually standing
    # right under the camera. Not judged for loitering.
    edge_margin_frac: float = 0.01
    # Every place-based judgement (rare zone, wrong way, speed, loitering)
    # uses the FEET: the bottom of the box. When they can't be seen, that
    # point is wrong -- measured on a live camera: a person behind a parked
    # van got their 'feet' on the van's roof (rare zone), a person cut off by
    # the bottom edge got a box that grew as they stepped in (fast). Such
    # observations are not judged, nor learned (except, at a frame edge,
    # where they were -- without height or speed). Hidden feet: the box lost
    # `occlusion_shrink` of its height within a couple of seconds while its
    # top stayed put, or it is far shorter than people usually are here.
    occlusion_shrink: float = 0.75
    occlusion_top_tol: float = 0.25
    short_for_spot: float = 0.55
    rare_zone_radius_h: float = 1.5     # a busy spot this many person-heights away = not rare
    min_height_evidence: float = 30.0   # samples before the learned perspective is trusted
    min_height_log_std: float = 0.15    # floor on the height spread (log units)
    height_z_max: float = 3.0           # beyond this many std from the usual height: not a person here
    perspective_min_log_std: float = 0.25    # ground-plane fallback: x2.1 off at most
    perspective_extrapolation_slack: float = 1.5   # beyond seen rows: x3.1
    crowd_min_excess: int = 3           # crowd needs >= p95 + max(this, 50% of p95) people
    # Crowd / odd hour compare with THIS time of day on other days: not
    # judged before this many separate days were watched (for at least
    # count_min_day_s each) in this 4-hour bucket. Learning goes on meanwhile.
    count_min_days: int = 2
    count_min_day_s: float = 1800.0
    # After a crowd / odd-hour alarm, the same kind stays quiet this long
    # unless it gets clearly bigger (people drifting around the threshold
    # fired a new crowd alarm every few minutes on a live camera).
    scene_repeat_s: float = 1800.0
    scene_repeat_growth: float = 1.5
    fixture_after_s: float = 1200.0     # never-moving "person" this long = statue/poster
    rush_min_people: int = 3
    rush_min_fraction: float = 0.3
    rush_z: float = 2.0
    count_interval_s: float = 2.0
    occupancy_log_interval_s: float = 10.0
    view_check_interval_s: float = 2.0
    decay_half_life_s: float = 14 * 86400.0
    decay_every_s: float = 600.0


@dataclass
class AnomalyEvent:
    id: str
    kind: str
    view_id: int
    start_t: float
    start_wall: datetime | None
    reason: str
    short: str
    peak_score: float
    target_id: int | None = None
    track_uid: str | None = None
    box: tuple | None = None
    end_t: float | None = None
    end_wall: datetime | None = None
    snapshot_path: str | None = None
    snapshot_box: tuple | None = None       # `box` in snapshot pixels (the snapshot may be smaller)

    @property
    def active(self) -> bool:
        return self.end_t is None

    def to_dict(self) -> dict:
        def iso(d):
            return d.isoformat(timespec="seconds") if d is not None else None
        return {
            "id": self.id, "kind": self.kind, "view_id": self.view_id,
            "target_id": self.target_id, "track_uid": self.track_uid,
            "start_t": round(self.start_t, 3),
            "end_t": round(self.end_t, 3) if self.end_t is not None else None,
            "start_wall": iso(self.start_wall), "end_wall": iso(self.end_wall),
            "peak_score": round(self.peak_score, 3), "reason": self.reason, "short": self.short,
            "box": [int(v) for v in self.box] if self.box is not None else None,
            "snapshot_path": self.snapshot_path,
            "snapshot_box": [int(v) for v in self.snapshot_box] if self.snapshot_box is not None else None,
        }


def score_from_p(p: float, p_lo: float, p_hi: float) -> float:
    if p <= 0:
        return 1.0
    x = (math.log10(p_lo) - math.log10(p)) / (math.log10(p_lo) - math.log10(p_hi))
    return float(min(1.0, max(0.0, x)))


def _fmt_s(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class _Alarmable:
    """Smoothed-score + open-event bookkeeping shared by tracks and the scene."""

    def __init__(self):
        self.ema: dict[str, float] = {}
        self.hot_since: dict[str, float] = {}
        self.cool_since: dict[str, float] = {}
        self.events: dict[str, AnomalyEvent] = {}
        self.cooldown_until: dict[str, float] = {}
        self.reasons: dict[str, tuple[str, str]] = {}   # kind -> (reason, short)

    def level(self) -> float:
        return max(self.ema.values(), default=0.0)


class _Track(_Alarmable):
    def __init__(self, uid: str, target_id: int, t: float, wall):
        super().__init__()
        self.uid, self.target_id = uid, target_id
        self.first_t = self.last_seen_t = t
        self.first_wall = self.last_wall = wall
        self.hist = deque(maxlen=256)          # (t, fx, fy, h) in pixels, every update
        self.last_sample_t = -math.inf
        self.pending: deque = deque()          # (t, u, v, hn, speed, dir, suspicious)
        self.path: list = []                   # (t - first_t, u, v) at ~1 Hz
        self.last_path_t = -math.inf
        self.anchor = None                     # (t, fx, fy, h, u, v)
        self.max_dwell_s = 0.0
        self.fixture = False
        self.had_event = False
        self.n_samples = 0
        self.path_len_h = 0.0
        self.speed_sum = 0.0
        self.speed_n = 0
        self.max_speed = 0.0
        self.last_box = None
        self.speed = None
        self.direction = None
        self.speed_z = None
        self.speed_z_t = -math.inf
        self.implausible = False
        self.last_loiter_t = -math.inf
        self.zone_id = None                    # restricted zone they are in, and since when
        self.zone_since = 0.0
        self.unreliable_until = -math.inf      # feet unseen: no place-based judging until then
        self.occl_ref = None                   # (full height, top y) when the feet were hidden


class SceneAnomalyMonitor:
    def __init__(self, views: ViewManager | None = None, config: AnomalyConfig | None = None,
                 store=None, snapshot_dir: str | Path | None = None, camera_id: str = "cam"):
        self.views = views if views is not None else ViewManager(None)
        self.cfg = config or AnomalyConfig()
        self.store = store
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.camera_id = camera_id
        self.session = store.session_id if store is not None else datetime.now().strftime("%Y%m%d-%H%M%S")
        self.tracks: dict[int, _Track] = {}
        self.scene = _Alarmable()
        self.recent_events: deque = deque(maxlen=50)
        self._uid_counter = 0
        self._event_counter = 0
        self._last_t = None
        self._last_view_check = -math.inf
        self._counts: deque = deque()          # (t, detection count)
        self._last_count_sample = -math.inf
        self._last_occ_log = -math.inf
        self._decay_clock = 0.0
        self._ready_since = None
        self._frame_shape = None
        self._loiter_spots: list = []           # [last_t, fx, fy, h] of spots with a loitering alarm
        self._scene_last: dict = {}             # crowd / odd hour -> (last time open, peak count)
        self.paused_reason: str | None = None
        # User control (src/control.py): what may alarm, and where.
        self.control = default_control()
        self._ignore_zones: list = []
        self._restricted_zones: list = []

    # ------------------------------------------------------------------
    def apply_control(self, control: dict) -> None:
        """Apply the user's settings (validated by src.control.clean_control).
        Scoring and learning go on unchanged -- the settings only decide
        which alarms may be raised, so turning a kind back on is instant and
        nothing unusual is ever learned as normal because it was muted."""
        c = clean_control(control)
        self.control = c
        self.cfg.loiter_min_s = c["loiter_min_s"]
        self._ignore_zones = [z for z in c["zones"] if z["type"] == "ignore"]
        self._restricted_zones = [z for z in c["zones"] if z["type"] == "restricted"]
        if not self._restricted_zones:
            for tr in self.tracks.values():
                tr.zone_id = None

    @property
    def alarms_paused(self) -> bool:
        return self.control["paused"]

    def _kind_allowed(self, kind: str) -> bool:
        return not self.control["paused"] and self.control["kinds"].get(kind, True)

    def _ignored_at(self, kind: str, u: float, v: float) -> bool:
        return any((not z["kinds"] or kind in z["kinds"]) and point_in_polygon(u, v, z["points"])
                   for z in self._ignore_zones)

    def _restricted_zone_at(self, u: float, v: float, wall) -> dict | None:
        for z in self._restricted_zones:
            if hours_active(z["hours"], wall) and point_in_polygon(u, v, z["points"]):
                return z
        return None

    # ------------------------------------------------------------------
    @property
    def model(self) -> SceneModel | None:
        return self.views.model

    @property
    def view_id(self) -> int:
        return self.views.active

    @property
    def learning_progress(self) -> float:
        m = self.model
        if m is None:
            return 0.0
        by_samples = m.total_samples / max(self.cfg.warmup_samples, 1)
        by_time = float(m.exposure_s.sum()) / max(self.cfg.min_warmup_s, 1e-9)
        return min(1.0, by_samples, by_time)

    @property
    def ready(self) -> bool:
        return self.learning_progress >= 1.0

    def active_events(self) -> list[AnomalyEvent]:
        out = [e for tr in self.tracks.values() for e in tr.events.values()]
        out += list(self.scene.events.values())
        return out

    def track_alerts(self) -> dict[int, tuple[float, list[str]]]:
        """target_id -> (alarm level 0..1, short labels of open events)."""
        out = {}
        for tr in self.tracks.values():
            labels = [e.short for e in tr.events.values()]
            if labels or tr.level() > 0.25:
                out[tr.target_id] = (tr.level(), labels)
        return out

    # ------------------------------------------------------------------
    def update(self, frame, statuses: list[dict], t: float, wall: datetime | None = None,
               detection_count: int | None = None, frame_shape=None) -> list[AnomalyEvent]:
        """Feed one processed frame. Returns events that STARTED this call.

        `frame` may be None (tests): view tracking is then skipped and
        `frame_shape` must be given."""
        cfg = self.cfg
        shape = frame.shape if frame is not None else frame_shape
        self._frame_shape = shape
        H, W = shape[:2]
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 2.0)
        self._last_t = t
        started: list[AnomalyEvent] = []

        # -- camera view ------------------------------------------------
        if frame is not None and t - self._last_view_check >= cfg.view_check_interval_s:
            self._last_view_check = t
            first = self.views.active < 0
            changed = self.views.observe(frame)
            if changed and not first:
                self._reset_view_state(t, wall)
        elif self.views.active < 0:
            self.views.active = self.views._new_view(np.zeros(96 * 54, dtype=np.float32))
        if not self.views.stable:
            self.paused_reason = "camera moving"
            return started
        if not self.views.matched:
            self.paused_reason = "view changed"
            return started
        self.paused_reason = None
        model = self.model

        if self.ready and self._ready_since is None:
            self._ready_since = t

        # -- per person -------------------------------------------------
        present_ids = set()
        for st in statuses:
            box = st.get("box")
            tid = st["id"]
            present_ids.add(tid)
            if box is None:
                continue
            tr = self.tracks.get(tid)
            if tr is not None and self._is_identity_jump(tr, box, t):
                # The tracker moved this ID onto someone else (or a glitch):
                # whatever follows is a different person's path.
                self._finish_track(tr, t, wall, commit=True)
                tr = None
            if tr is None:
                self._uid_counter += 1
                tr = self.tracks[tid] = _Track(f"{self.session}-{self.view_id}-{self._uid_counter}",
                                               tid, t, wall)
            started += self._update_track(tr, box, t, wall, W, H, frame)

        # -- scene level ------------------------------------------------
        n_people = detection_count if detection_count is not None else sum(
            1 for s in statuses if s.get("box") is not None)
        self._counts.append((t, n_people))
        while self._counts and self._counts[0][0] < t - 5.0:
            self._counts.popleft()
        started += self._update_scene(t, wall, dt, frame)

        # -- track endings, learning commits ----------------------------
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid not in present_ids or t - tr.last_seen_t > cfg.track_end_s:
                self._finish_track(tr, t, wall, commit=True)
                del self.tracks[tid]
            else:
                self._commit_pending(tr, before=t - cfg.commit_delay_s)

        self._decay_clock += dt
        if self._decay_clock >= cfg.decay_every_s and model is not None:
            model.decay(0.5 ** (self._decay_clock / cfg.decay_half_life_s))
            self._decay_clock = 0.0

        if self.store is not None and t - self._last_occ_log >= cfg.occupancy_log_interval_s:
            self._last_occ_log = t
            self.store.add_occupancy(self.view_id, t, wall, n_people)
        return started

    # ------------------------------------------------------------------
    def _update_track(self, tr: _Track, box, t, wall, W, H, frame) -> list[AnomalyEvent]:
        cfg = self.cfg
        model = self.model
        x1, y1, x2, y2 = box
        fx, fy, h = (x1 + x2) / 2.0, float(y2), float(max(y2 - y1, 1))

        tr.hist.append((t, fx, fy, h))
        tr.last_seen_t, tr.last_wall, tr.last_box = t, wall, box

        if t - tr.last_sample_t < cfg.sample_interval_s:
            return []
        dt_sample = min(t - tr.last_sample_t, 2.0) if tr.last_sample_t > -math.inf else 0.0
        tr.last_sample_t = t

        u, v, hn = fx / W, fy / H, h / H
        speed, direction, disp_h = self._velocity(tr, t)
        tr.speed, tr.direction = speed, direction
        if speed is not None:
            tr.speed_sum += speed
            tr.speed_n += 1
            tr.max_speed = max(tr.max_speed, speed)
            tr.path_len_h += speed * dt_sample
        if t - tr.last_path_t >= 1.0:
            tr.path.append((round(t - tr.first_t, 2), round(u, 4), round(v, 4)))
            tr.last_path_t = t
        tr.n_samples += 1

        dwell = self._update_dwell(tr, t, fx, fy, h, u, v)

        # -- plausibility -----------------------------------------------
        # A "person" far smaller or larger than people normally appear at
        # this spot (learned perspective) is not a person walking here: a
        # face on a bus advertisement, a poster, a reflection. Measured on a
        # live street camera: a bus ad's face, moving with the bus, was
        # flagged as someone "5.2x faster than usual". Never judge such a
        # detection, never learn from it.
        implausible = self._implausible_size(u, v, hn)
        tr.implausible = implausible
        at_edge = self._at_frame_edge(box, W, H)
        hidden = not at_edge and self._feet_hidden(tr, t, fy, h, u, v, hn)
        if at_edge or hidden:
            # the velocity window must be clear of them too before judging again
            tr.unreliable_until = t + cfg.velocity_window_s
        feet_ok = t >= tr.unreliable_until

        # -- scoring ----------------------------------------------------
        raw: dict[str, float] = {}
        if self.ready and h >= cfg.min_box_px and not implausible and feet_ok:
            age = t - tr.first_t
            if age >= cfg.min_track_age_s:
                radius = min(4, math.ceil(cfg.rare_zone_radius_h * hn * model.grid_h))
                p, _n = model.location_tail(u, v, radius_cells=radius)
                raw[RARE_ZONE] = score_from_p(p, cfg.p_lo, cfg.p_hi)
                tr.reasons[RARE_ZONE] = (
                    f"in a rarely used spot: only {p * 100:.2f}% of activity here happens "
                    f"in places this quiet", "RARE ZONE")

            if (speed is not None and direction is not None
                    and speed >= cfg.wrong_way_min_speed_hs and disp_h >= 0.5):
                p, n, dominant = model.direction_prob(u, v, direction)
                if n >= cfg.min_dir_evidence:
                    raw[WRONG_WAY] = score_from_p(p, cfg.p_lo, cfg.p_hi)
                    usual = dir_name(dominant) if dominant is not None else "?"
                    tr.reasons[WRONG_WAY] = (
                        f"moving {dir_name(direction)} against the usual flow ({usual}); "
                        f"only {p * 100:.1f}% of people go this way here", "WRONG WAY")

            tr.speed_z = None
            if (speed is not None and speed >= MOVING_SPEED_HS
                    and self._window_gap(tr, t) <= cfg.speed_max_gap_s):
                z, n, typical = model.speed_z(u, v, speed)
                if n >= cfg.min_speed_evidence:
                    tr.speed_z, tr.speed_z_t = z, t
                    if (speed >= cfg.fast_min_speed_hs
                            and self._median_step_speed(tr, t) >= cfg.fast_min_speed_hs):
                        p = 0.5 * math.erfc(z / math.sqrt(2))
                        raw[SPEED] = score_from_p(p, cfg.p_lo, cfg.p_hi)
                        ratio = speed / typical if typical else 0.0
                        tr.reasons[SPEED] = (
                            f"moving {ratio:.1f}x faster than people usually do here",
                            f"FAST x{ratio:.1f}")

            if (dwell >= cfg.loiter_min_s and not tr.fixture
                    and self._ready_since is not None and tr.anchor[0] >= self._ready_since
                    and not model.is_fixture(tr.anchor[4], tr.anchor[5], hn)):
                if dwell >= cfg.fixture_after_s:
                    # Nothing alive stands perfectly in one spot this long while
                    # being re-detected the whole time: statue, poster, mannequin.
                    model.add_fixture(tr.anchor[4], tr.anchor[5], hn)
                    tr.fixture = True
                else:
                    p, n, p99 = model.dwell_tail(tr.anchor[4], tr.anchor[5], dwell)
                    if n >= cfg.min_dwell_evidence and (not p99 or dwell >= cfg.loiter_min_ratio * p99):
                        raw[LOITER] = score_from_p(p, cfg.p_lo, cfg.p_hi)
                        usual = f"within {_fmt_s(p99)}" if p99 else "quickly"
                        others = self._stationary_neighbours(tr, t)
                        group = f" (with {others} other{'s' if others > 1 else ''} standing nearby)" \
                            if others else ""
                        tr.reasons[LOITER] = (
                            f"stationary for {_fmt_s(dwell)}; {100 - p * 100:.1f}% of people "
                            f"who stop here leave {usual}{group}", f"LOITER {_fmt_s(dwell)}")

        # Statistical "unusual" only: a user's restricted zone says nothing
        # about what is normal here, so it doesn't stop learning.
        suspicious = (max((s for k, s in raw.items() if k != ZONE), default=0.0) >= 0.3
                      or any(k != ZONE for k in tr.events) or implausible or hidden)
        if feet_ok:
            tr.pending.append((t, u, v, hn, speed, direction, suspicious))
        else:                       # where they are, roughly -- not how tall or fast
            tr.pending.append((t, u, v, 0.0, None, None, suspicious))

        # -- user-drawn restricted zones (rules, judged even while learning)
        zone = self._restricted_zone_at(u, v, wall) if not implausible else None
        if zone is None:
            tr.zone_id = None
        else:
            if tr.zone_id != zone["id"]:
                tr.zone_id, tr.zone_since = zone["id"], t
            inside = t - tr.zone_since
            if inside >= zone["min_s"]:
                raw[ZONE] = 1.0
                when = f", active {zone['hours']}" if zone["hours"] else ""
                tr.reasons[ZONE] = (f"inside the restricted zone '{zone['name'] or zone['id']}' "
                                    f"for {_fmt_s(inside)}{when}",
                                    f"ZONE {zone['name'] or zone['id']}"[:24])

        started = []
        for kind in TRACK_KINDS:
            if kind == LOITER and tr.fixture and kind in tr.events:
                self._end_event(tr, kind, t, tr.last_wall)
                continue
            if kind == LOITER and tr.anchor is not None:
                pu, pv = tr.anchor[4], tr.anchor[5]
            else:
                pu, pv = u, v
            may_start = (self._kind_allowed(kind)
                         and not (kind != ZONE and self._ignored_at(kind, pu, pv))
                         and not (kind == LOITER and self._loiter_already_reported(tr, t)))
            ev = self._step_alarm(tr, kind, raw.get(kind, 0.0), dt_sample, t, wall,
                                  target=tr, frame=frame, may_start=may_start)
            if ev is not None:
                started.append(ev)
                if kind == LOITER:
                    _at, ax, ay, ah, _u, _v = tr.anchor
                    self._loiter_spots.append([t, ax, ay, ah])
                    tr.last_loiter_t = t
        self._refresh_loiter_spots(tr, t)
        return started

    # -- loitering: one alarm per group / spot ---------------------------
    def _loiter_already_reported(self, tr: _Track, t: float) -> bool:
        """Is this person's spot already covered by a loitering alarm --
        their own (re-detected, or shifted half a step) or a group member's,
        made while someone has been standing there ever since? The score
        still runs (so they are not learned as normal); only a second alarm
        is held back."""
        cfg = self.cfg
        if t - tr.last_loiter_t < cfg.loiter_repeat_s:
            return True
        self._loiter_spots = [sp for sp in self._loiter_spots if t - sp[0] < cfg.loiter_repeat_s]
        if tr.anchor is None:
            return False
        _at, ax, ay, ah, _u, _v = tr.anchor
        return any(math.hypot(ax - sx, ay - sy) <= cfg.loiter_group_radius_h * max(ah, sh)
                   for _st, sx, sy, sh in self._loiter_spots)

    def _refresh_loiter_spots(self, tr: _Track, t: float) -> None:
        """Someone standing (a while) at a reported spot keeps it reported."""
        if not self._loiter_spots or tr.anchor is None:
            return
        at, ax, ay, ah, _u, _v = tr.anchor
        if t - at < self.cfg.loiter_min_s / 3.0:
            return
        for sp in self._loiter_spots:
            if math.hypot(ax - sp[1], ay - sp[2]) <= self.cfg.loiter_group_radius_h * max(ah, sp[3]):
                sp[0] = t

    def _stationary_neighbours(self, tr: _Track, t: float) -> int:
        """How many other people have been standing near this one for a while."""
        if tr.anchor is None:
            return 0
        _at, ax, ay, ah, _u, _v = tr.anchor
        n = 0
        for other in self.tracks.values():
            if other is tr or other.anchor is None or t - other.last_seen_t > 1.0:
                continue
            ot, ox, oy, oh, _u2, _v2 = other.anchor
            if (t - ot >= self.cfg.loiter_min_s / 3.0
                    and math.hypot(ax - ox, ay - oy) <= self.cfg.loiter_group_radius_h * max(ah, oh)):
                n += 1
        return n

    def _feet_hidden(self, tr: _Track, t: float, fy: float, h: float, u: float, v: float,
                     hn: float) -> bool:
        cfg = self.cfg
        top = fy - h
        if tr.occl_ref is not None:
            full_h, full_top = tr.occl_ref
            if h >= 0.85 * full_h or abs(top - full_top) > 0.5 * full_h:
                tr.occl_ref = None              # feet back in view, or they moved on
            else:
                return True
        prior = [(hh, yy - hh) for ti, _x, yy, hh in tr.hist if t - 3.0 <= ti < t - 0.4]
        if len(prior) >= 3:
            full_h = float(np.median([p[0] for p in prior]))
            full_top = float(np.median([p[1] for p in prior]))
            if h < cfg.occlusion_shrink * full_h and abs(top - full_top) < cfg.occlusion_top_tol * full_h:
                tr.occl_ref = (full_h, full_top)
                return True
        n, expected, _log_std = self.model.expected_height(u, v) if self.model is not None \
            else (0, None, None)
        return (n >= cfg.min_height_evidence and expected is not None
                and hn < cfg.short_for_spot * expected)

    def _at_frame_edge(self, box, W: int, H: int) -> bool:
        x1, y1, x2, y2 = box
        mx, my = self.cfg.edge_margin_frac * W, self.cfg.edge_margin_frac * H
        return x1 <= mx or y1 <= my or x2 >= W - mx or y2 >= H - my

    def _median_step_speed(self, tr: _Track, t: float) -> float:
        """Median speed (heights/s) of the single steps inside the velocity
        window: robust to one big jump, unlike the window's overall slope."""
        pts = [it for it in tr.hist if it[0] >= t - self.cfg.velocity_window_s]
        speeds = []
        for (t0, x0, y0, h0, *_a), (t1, x1, y1, h1, *_b) in zip(pts, pts[1:]):
            if t1 > t0:
                speeds.append(math.hypot(x1 - x0, y1 - y0) / (t1 - t0) / max(0.5 * (h0 + h1), 1.0))
        return float(np.median(speeds)) if speeds else 0.0

    def _window_gap(self, tr: _Track, t: float) -> float:
        """Longest stretch with no observation inside the velocity window,
        counting the step into it (a person reappearing right at its start)."""
        start = t - self.cfg.velocity_window_s
        gap, prev = 0.0, None
        for ti, *_rest in tr.hist:
            if prev is not None and ti >= start:
                gap = max(gap, ti - prev)
            prev = ti
        return gap

    def _implausible_size(self, u: float, v: float, h_norm: float) -> bool:
        n, expected, log_std = self.model.expected_height(u, v)
        if n >= self.cfg.min_height_evidence and expected is not None:
            tolerance = max(log_std or 0.0, self.cfg.min_height_log_std) * self.cfg.height_z_max
            return abs(math.log(h_norm) - math.log(expected)) > tolerance
        # Nobody measured here -- which is exactly where 'rare zone' alarms
        # come from (a pictogram on a bin sign in an unused corner). Fall back
        # to the ground-plane fit, with a looser tolerance, looser still when
        # extrapolating beyond the rows people were seen in.
        fallback = self.model.perspective_height(v)
        if fallback is None:
            return False
        expected, log_std, within = fallback
        tolerance = (max(log_std, self.cfg.perspective_min_log_std) * self.cfg.height_z_max
                     * (1.0 if within else self.cfg.perspective_extrapolation_slack))
        return abs(math.log(h_norm) - math.log(expected)) > tolerance

    @staticmethod
    def _is_identity_jump(tr: _Track, box, t: float) -> bool:
        """Did this track's box move further than any person could since it
        was last seen? Allowance: 0.75 body heights of box jitter plus 4
        heights/s (a sprint) for the time elapsed."""
        if not tr.hist:
            return False
        lt, lx, ly, lh = tr.hist[-1]
        x1, y1, x2, y2 = box
        h = max(y2 - y1, 1)
        dist_h = math.hypot((x1 + x2) / 2.0 - lx, y2 - ly) / max(h, lh)
        return dist_h > 0.75 + 4.0 * max(t - lt, 0.0)

    def _velocity(self, tr: _Track, t: float):
        """(speed h/s, direction rad or None, net displacement in heights)
        over the last velocity_window_s, or (None, None, 0) if too little
        history.

        Least-squares slope over every point in the window, not just its two
        end points: on real footage a slow walker's box jitters (two people
        side by side merging into one box and splitting again shifts the
        centre by half a body width in one frame), and end-point differences
        turned that jitter into confident "fast, sideways" measurements that
        drowned out the real flow. Direction is only reported for movement
        that actually goes somewhere (net displacement >= `straightness` of
        the path length) -- jitter goes back and forth."""
        window = self.cfg.velocity_window_s
        pts = [it for it in tr.hist if it[0] >= t - window]
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < 0.4 * window:
            return None, None, 0.0
        arr = np.asarray(pts, dtype=np.float64)
        ts = arr[:, 0] - arr[:, 0].mean()
        denom = float(ts @ ts)
        if denom <= 0:
            return None, None, 0.0
        vx = float(ts @ (arr[:, 1] - arr[:, 1].mean())) / denom
        vy = float(ts @ (arr[:, 2] - arr[:, 2].mean())) / denom
        hmean = max(float(arr[:, 3].mean()), 1.0)
        span = float(arr[-1, 0] - arr[0, 0])
        net = math.hypot(vx, vy) * span
        steps = float(np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2])).sum())
        speed = math.hypot(vx, vy) / hmean
        direction = None
        if steps > 0 and net / steps >= self.cfg.straightness and net / hmean >= 0.3:
            direction = math.atan2(vy, vx)
        return speed, direction, net / hmean

    def _update_dwell(self, tr: _Track, t, fx, fy, h, u, v) -> float:
        if tr.anchor is None:
            tr.anchor = (t, fx, fy, h, u, v)
            return 0.0
        at, ax, ay, ah, au, av = tr.anchor
        if math.hypot(fx - ax, fy - ay) > 0.75 * max(h, ah):
            self._record_dwell(tr, t - at)
            tr.anchor = (t, fx, fy, h, u, v)
            return 0.0
        d = t - at
        tr.max_dwell_s = max(tr.max_dwell_s, d)
        return d

    def _record_dwell(self, tr: _Track, seconds: float) -> None:
        if tr.anchor is None or tr.fixture or LOITER in tr.events:
            return
        if tr.reasons.get(LOITER) and tr.ema.get(LOITER, 0.0) >= 0.3:
            return
        self.model.add_dwell(tr.anchor[4], tr.anchor[5], seconds)

    # ------------------------------------------------------------------
    def _update_scene(self, t, wall, dt, frame) -> list[AnomalyEvent]:
        cfg = self.cfg
        model = self.model
        bucket = tod_bucket(wall)
        started = []
        raw: dict[str, float] = {}

        if t - self._last_count_sample >= cfg.count_interval_s and self._counts:
            interval = cfg.count_interval_s
            self._last_count_sample = t
            n = int(np.median([c for _t, c in self._counts]))
            if self.ready:
                p, exposure, p95 = model.count_tail(n, bucket)
                enough_days = (bucket == TOD_UNKNOWN          # a video file: no days to count
                               or model.count_days[bucket] >= cfg.count_min_days)
                if exposure >= cfg.min_count_exposure_s and enough_days and n > 0:
                    s = score_from_p(p, cfg.p_lo, cfg.p_hi)
                    when = tod_label(bucket)
                    if p95 == 0:
                        raw[ODD_HOUR] = s
                        self.scene.reasons[ODD_HOUR] = (
                            f"{n} people in view at an hour when this scene is normally empty "
                            f"({when})", "ODD HOUR")
                    elif n >= p95 + max(cfg.crowd_min_excess, math.ceil(0.5 * p95)):
                        raw[CROWD] = s
                        self.scene.reasons[CROWD] = (
                            f"{n} people in view; normally at most {p95} ({when})", f"CROWD {n}")
            if not any(k in self.scene.events for k in (CROWD, ODD_HOUR)) \
                    and max(raw.get(CROWD, 0.0), raw.get(ODD_HOUR, 0.0)) < 0.3:
                model.add_count(n, bucket, interval,
                                day=wall.date().toordinal() if wall is not None else None,
                                min_day_s=cfg.count_min_day_s)
            for kind in (CROWD, ODD_HOUR):
                last = self._scene_last.get(kind)
                repeat = (last is not None and t - last[0] < cfg.scene_repeat_s
                          and n < cfg.scene_repeat_growth * last[1])
                ev = self._step_alarm(self.scene, kind, raw.get(kind, 0.0), cfg.count_interval_s,
                                      t, wall, target=None, frame=frame,
                                      may_start=self._kind_allowed(kind) and not repeat)
                if ev is not None:
                    started.append(ev)
                if kind in self.scene.events:
                    self._scene_last[kind] = (t, max(n, last[1] if last is not None
                                                      and t - last[0] < cfg.scene_repeat_s else 0))

        # Group rush: several people at once well above this spot's usual speed.
        recent = [tr for tr in self.tracks.values()
                  if t - tr.last_seen_t <= 1.0 and not tr.implausible and t >= tr.unreliable_until]
        moving = [tr for tr in recent if tr.speed is not None and tr.speed >= MOVING_SPEED_HS]
        fast = [tr for tr in moving
                if tr.speed_z is not None and t - tr.speed_z_t <= 1.0 and tr.speed_z >= cfg.rush_z
                and tr.speed >= cfg.fast_min_speed_hs]
        rush = (len(fast) >= cfg.rush_min_people
                and len(fast) >= cfg.rush_min_fraction * max(len(moving), 1))
        if rush:
            self.scene.reasons[RUSH] = (
                f"{len(fast)} of {len(moving)} moving people suddenly much faster than usual "
                f"(running / scattering)", f"RUSH {len(fast)}")
        ev = self._step_alarm(self.scene, RUSH, 1.0 if rush else 0.0, dt, t, wall,
                              target=None, frame=frame, may_start=self._kind_allowed(RUSH))
        if ev is not None:
            started.append(ev)
        return started

    # ------------------------------------------------------------------
    def _step_alarm(self, owner: _Alarmable, kind: str, raw: float, dt: float, t: float,
                    wall, target: _Track | None, frame, may_start: bool = True) -> AnomalyEvent | None:
        cfg = self.cfg
        prev = owner.ema.get(kind, 0.0)
        a = 1.0 - math.exp(-dt / cfg.ema_tau_s) if dt > 0 else 1.0
        ema = prev + a * (raw - prev)
        if ema < 1e-3 and kind not in owner.events:
            owner.ema.pop(kind, None)
        else:
            owner.ema[kind] = ema

        if ema >= cfg.trigger_level:
            owner.hot_since.setdefault(kind, t)
        else:
            owner.hot_since.pop(kind, None)

        ev = owner.events.get(kind)
        if ev is not None:
            ev.peak_score = max(ev.peak_score, ema)
            if kind in owner.reasons:
                ev.reason, ev.short = owner.reasons[kind]
            if target is not None:
                ev.box = target.last_box
            if ema < cfg.release_level:
                owner.cool_since.setdefault(kind, t)
                if t - owner.cool_since[kind] >= cfg.release_after_s:
                    self._end_event(owner, kind, t, wall)
            else:
                owner.cool_since.pop(kind, None)
            return None

        hot = owner.hot_since.get(kind)
        if (not may_start or hot is None or t - hot < cfg.min_duration_s.get(kind, 0.0)
                or t < owner.cooldown_until.get(kind, -math.inf)):
            return None
        return self._start_event(owner, kind, ema, t, wall, target, frame)

    def _start_event(self, owner, kind, score, t, wall, target, frame) -> AnomalyEvent:
        self._event_counter += 1
        reason, short = owner.reasons.get(kind, (kind, kind.upper()))
        ev = AnomalyEvent(
            id=f"{self.session}-e{self._event_counter}", kind=kind, view_id=self.view_id,
            start_t=t, start_wall=wall, reason=reason, short=short, peak_score=score,
            target_id=target.target_id if target is not None else None,
            track_uid=target.uid if target is not None else None,
            box=target.last_box if target is not None else None,
        )
        owner.events[kind] = ev
        owner.cool_since.pop(kind, None)
        if target is not None:
            target.had_event = True
        if frame is not None and self.snapshot_dir is not None:
            ev.snapshot_path = self._save_snapshot(frame, ev)
        self.recent_events.append(ev)
        if self.store is not None:
            self.store.upsert_event(ev)
        return ev

    def _end_event(self, owner, kind, t, wall) -> None:
        ev = owner.events.pop(kind, None)
        if ev is None:
            return
        ev.end_t, ev.end_wall = t, wall
        owner.cooldown_until[kind] = t + self.cfg.cooldown_s
        owner.cool_since.pop(kind, None)
        if self.store is not None:
            self.store.upsert_event(ev)

    def _save_snapshot(self, frame, ev: AnomalyEvent) -> str | None:
        try:
            img = frame.copy()
            if ev.box is not None:
                x1, y1, x2, y2 = (int(v) for v in ev.box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, ev.short, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                        cv2.LINE_AA)
            scale = 1280.0 / max(img.shape[1], 1)
            if scale < 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            else:
                scale = 1.0
            if ev.box is not None:
                ev.snapshot_box = tuple(int(round(v * scale)) for v in ev.box)
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            path = self.snapshot_dir / f"{ev.id}_{ev.kind}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return str(path)
        except Exception as exc:   # a full disk must not stop the monitor
            print(f"[anomaly] snapshot failed: {exc}")
            return None

    # ------------------------------------------------------------------
    def _commit_pending(self, tr: _Track, before: float) -> None:
        model = self.model
        while tr.pending and tr.pending[0][0] <= before:
            _t, u, v, hn, speed, direction, suspicious = tr.pending.popleft()
            if not suspicious:
                model.add_sample(u, v, hn, speed, direction)

    def _finish_track(self, tr: _Track, t, wall, commit: bool) -> None:
        for kind in list(tr.events):
            self._end_event(tr, kind, t, wall)
        if commit:
            self._commit_pending(tr, before=math.inf)
            if tr.anchor is not None:
                self._record_dwell(tr, tr.last_seen_t - tr.anchor[0])
        if self.store is not None and tr.n_samples >= 2:
            first, last = (tr.path[0], tr.path[-1]) if tr.path else ((0, None, None),) * 2
            self.store.add_track({
                "uid": tr.uid, "view_id": self.view_id, "target_id": tr.target_id,
                "start_t": round(tr.first_t, 3), "end_t": round(tr.last_seen_t, 3),
                "start_wall": tr.first_wall, "end_wall": tr.last_wall,
                "duration_s": round(tr.last_seen_t - tr.first_t, 2),
                "n_samples": tr.n_samples, "path_len_h": round(tr.path_len_h, 2),
                "mean_speed_hs": round(tr.speed_sum / tr.speed_n, 3) if tr.speed_n else None,
                "max_speed_hs": round(tr.max_speed, 3),
                "entry_u": first[1], "entry_v": first[2], "exit_u": last[1], "exit_v": last[2],
                "max_dwell_s": round(tr.max_dwell_s, 1), "anomalous": int(tr.had_event),
                "path": tr.path,
            })

    def _reset_view_state(self, t, wall) -> None:
        """The camera now shows a different view: every open track and
        scene alarm belongs to the old picture. Close them without
        learning from them (their coordinates mean nothing in the new view)."""
        for tr in self.tracks.values():
            self._finish_track(tr, t, wall, commit=False)
        self.tracks.clear()
        for kind in list(self.scene.events):
            self._end_event(self.scene, kind, t, wall)
        self.scene = _Alarmable()
        self._counts.clear()
        self._loiter_spots.clear()
        self._scene_last.clear()
        self._ready_since = None

    def end_all_tracks(self, t: float | None = None, wall: datetime | None = None) -> None:
        """The picture was interrupted (a live stream reconnected after a
        gap of seconds -- or hours). Whoever stood somewhere before the gap
        is not the person standing there now: end every track, keeping what
        was learned from them up to the gap. Without this a track from
        before a 40-minute outage carried on into the new footage, glued to
        whoever stood nearby, and its dwell time ran on across the gap."""
        t = self._last_t if t is None else t
        if t is None:
            return
        for tr in self.tracks.values():
            self._finish_track(tr, t, wall, commit=True)
        self.tracks.clear()
        self._counts.clear()

    def close(self, t: float | None = None, wall: datetime | None = None) -> None:
        t = self._last_t if t is None else t
        if t is None:
            return
        for tr in self.tracks.values():
            self._finish_track(tr, t, wall, commit=True)
        self.tracks.clear()
        for kind in list(self.scene.events):
            self._end_event(self.scene, kind, t, wall)
        self.views.save()
