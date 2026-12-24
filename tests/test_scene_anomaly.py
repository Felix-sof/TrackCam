"""
Scene-normality anomaly detection on a synthetic street, no models needed.

The "street" (1280x720) has two walking lanes: the upper lane flows RIGHT,
the lower lane flows LEFT, at about 1 box-height per second; a fifth of
people stop briefly (2-6 s) somewhere along the way. Nobody is ever in the
top part of the frame. After learning that, each test plays one unusual
situation and checks the right event fires -- and that ordinary walkers
never fire anything.
"""

import copy
from datetime import datetime, timedelta
import math
import random
import time

import cv2
import numpy as np
import pytest

from src.anomaly import (
    CROWD, LOITER, RARE_ZONE, RUSH, SPEED, WRONG_WAY, ZONE,
    AnomalyConfig, SceneAnomalyMonitor, score_from_p,
)
from src.memory_store import MemoryStore
from src.scene_model import SceneModel, ViewManager, view_signature

W, H = 1280, 720
SHAPE = (H, W, 3)
DT = 0.25          # processed frames at 4 fps
PERSON_H = 100


class Person:
    def __init__(self, pid, x, y, vx, pause_at=None, pause_s=0.0, h=PERSON_H):
        self.id, self.x, self.y, self.vx, self.h = pid, x, y, vx, h
        self.vy = 0.0
        self.cut = 0                   # pixels of the box's bottom hidden (behind a car)
        self.pause_at, self.pause_left = pause_at, pause_s

    def step(self, dt):
        if self.pause_at is not None and abs(self.x - self.pause_at) < abs(self.vx) * dt and self.pause_left > 0:
            self.pause_left -= dt
            return
        self.x += self.vx * dt
        self.y += self.vy * dt

    def box(self):
        return (int(self.x - 20), int(self.y - self.h), int(self.x + 20), int(min(self.y - self.cut, H)))

    def gone(self):
        return self.x < -30 or self.x > W + 30


class Street:
    def __init__(self, monitor, seed=0, t=0.0, pace=1.0):
        self.m = monitor
        self.pace = pace
        self.rng = random.Random(seed)
        self.t = t
        self.people: list[Person] = []
        self.extra: list[Person] = []
        self.next_id = 1
        self.started = []
        self.wall0 = None              # wall-clock time at stream time `wall_t0` (None: unknown)
        self.wall_t0 = 0.0

    def _spawn(self):
        right = self.rng.random() < 0.5
        y = self.rng.uniform(380, 440) if right else self.rng.uniform(560, 620)
        speed = PERSON_H * self.pace * self.rng.gauss(1.0, 0.12)
        pause_at = self.rng.uniform(200, 1000) if self.rng.random() < 0.2 else None
        p = Person(self.next_id, -20 if right else W + 20, y, speed if right else -speed,
                   pause_at=pause_at, pause_s=self.rng.uniform(2, 6))
        self.next_id += 1
        self.people.append(p)

    def add(self, person):
        person.id = self.next_id
        self.next_id += 1
        self.extra.append(person)
        return person

    def run(self, seconds, crowd=8):
        for _ in range(int(seconds / DT)):
            while len(self.people) < crowd:
                self._spawn()
            for p in self.people + self.extra:
                p.step(DT)
            self.people = [p for p in self.people if not p.gone()]
            self.extra = [p for p in self.extra if not p.gone()]
            everyone = self.people + self.extra
            statuses = [{"id": p.id, "box": p.box()} for p in everyone]
            wall = (self.wall0 + timedelta(seconds=self.t - self.wall_t0)
                    if self.wall0 is not None else None)
            self.started += self.m.update(None, statuses, self.t, wall=wall, frame_shape=SHAPE,
                                          detection_count=len(everyone))
            self.t += DT
        return self.started

    def kinds_for(self, person):
        return {e.kind for e in self.started if e.target_id == person.id}


def _config(**kw):
    cfg = AnomalyConfig(warmup_samples=15000, min_warmup_s=300, min_count_exposure_s=300)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture(scope="module")
def learned():
    """Learn the street once (~16 simulated minutes); tests get a deep copy."""
    monitor = SceneAnomalyMonitor(config=_config())
    street = Street(monitor, seed=1)
    street.run(1000)
    assert monitor.ready, f"still learning: {monitor.learning_progress:.2f}"
    return monitor, street.t


@pytest.fixture
def street(learned):
    monitor, t = learned
    s = Street(copy.deepcopy(monitor), seed=7, t=t)
    s.run(20)               # settle: fresh normal traffic
    s.started.clear()
    return s


# ----------------------------------------------------------------------
def test_score_mapping():
    assert score_from_p(0.5, 1e-2, 1e-3) == 0.0
    assert score_from_p(1e-2, 1e-2, 1e-3) == 0.0
    assert score_from_p(1e-3, 1e-2, 1e-3) == 1.0
    assert 0.4 < score_from_p(10 ** -2.5, 1e-2, 1e-3) < 0.6


def test_no_judging_while_learning():
    monitor = SceneAnomalyMonitor(config=_config())
    s = Street(monitor, seed=3)
    runner = s.add(Person(0, -20, 410, 5 * PERSON_H))
    s.run(10)
    assert not monitor.ready
    assert s.started == []
    assert runner.id not in monitor.track_alerts()


def test_normal_traffic_raises_nothing(street):
    street.run(240)
    assert street.started == [], [(e.kind, e.reason) for e in street.started]


def test_wrong_way_in_one_way_lane(street):
    ghost = street.add(Person(0, W + 20, 410, -PERSON_H))     # walks LEFT in the rightward lane
    street.run(14)
    assert WRONG_WAY in street.kinds_for(ghost)
    ev = next(e for e in street.started if e.kind == WRONG_WAY)
    assert "against the usual flow" in ev.reason and "right" in ev.reason


def test_runner_is_unusual_speed(street):
    runner = street.add(Person(0, -20, 410, 4.5 * PERSON_H))
    street.run(4)
    assert SPEED in street.kinds_for(runner)
    assert WRONG_WAY not in street.kinds_for(runner)


def test_loitering_where_people_only_pass(street):
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(75)                  # loitering alarms only after a minute
    assert LOITER in street.kinds_for(stander)
    ev = next(e for e in street.started if e.kind == LOITER)
    assert "stationary for" in ev.reason


def test_rare_zone(street):
    climber = street.add(Person(0, -20, 150, 0.8 * PERSON_H))   # walking along the top edge
    street.run(10)
    assert RARE_ZONE in street.kinds_for(climber)


def test_slightly_off_the_path_is_not_rare(street):
    """Between the two lanes (about one person-height from each): unusual
    pixels, but not a place nobody could plausibly be."""
    stroller = street.add(Person(0, -20, 500, PERSON_H))
    street.run(14)
    assert street.kinds_for(stroller) == set()


def test_a_couple_more_people_than_usual_is_not_a_crowd(street):
    street.run(30, crowd=10)
    assert CROWD not in {e.kind for e in street.started}


def test_group_rush(street):
    for i in range(5):
        street.add(Person(0, 30 + 40 * i, 395 + 10 * i, 3.0 * PERSON_H))
    street.run(4)
    assert RUSH in {e.kind for e in street.started}


def test_crowd(street):
    street.run(30, crowd=30)
    assert CROWD in {e.kind for e in street.started}


def test_loiterer_does_not_teach_the_model(street):
    model = street.m.model
    before = model.dwell_tail(640 / W, 410 / H, 75)[0]
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(75)
    stander.vx = PERSON_H                                      # finally walks off
    street.run(15)
    after = model.dwell_tail(640 / W, 410 / H, 75)[0]
    assert after <= before * 1.05


def test_events_end_and_cool_down(street):
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(70)
    stander.vx = PERSON_H
    street.run(20)
    loiters = [e for e in street.started if e.kind == LOITER]
    assert len(loiters) == 1 and not loiters[0].active


def test_box_jitter_is_not_learned_as_movement():
    """Regression from real footage: a slow/standing person's box jumping
    sideways by half a body width (two people merging into one box and
    splitting again) must not be learned as a direction of travel."""
    monitor = SceneAnomalyMonitor(config=_config())
    t = 0.0
    for i in range(400):
        jitter = 25 if (i // 2) % 2 else -25            # +-25 px every other frame
        box = (600 + jitter, 300, 640 + jitter, 400)
        monitor.update(None, [{"id": 1, "box": box}], t, frame_shape=SHAPE, detection_count=1)
        t += DT
    monitor.close()
    assert monitor.model.total_samples > 100
    assert monitor.model.dir_hist.sum() == 0


# ----------------------------------------------------------------------
def test_model_save_load_roundtrip(tmp_path, learned):
    monitor, _ = learned
    m = monitor.model
    m.add_fixture(0.5, 0.5, 0.1)
    path = tmp_path / "view_00.npz"
    m.save(path)
    m2 = SceneModel.load(path)
    assert np.allclose(m.occ, m2.occ) and np.allclose(m.dwell, m2.dwell)
    assert m2.total_samples == pytest.approx(m.total_samples)
    assert m2.is_fixture(0.5, 0.5, 0.1)
    assert m.direction_prob(0.5, 410 / H, 0.0) == pytest.approx(m2.direction_prob(0.5, 410 / H, 0.0))
    m.fixtures.clear()


def _scene_image(seed, brightness=0):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 90, np.uint8)
    for _ in range(25):
        x, y = rng.integers(0, 600), rng.integers(0, 320)
        w, h = rng.integers(20, 160), rng.integers(20, 120)
        img[y:y + h, x:x + w] = rng.integers(0, 255, 3)
    return np.clip(img.astype(int) + brightness, 0, 255).astype(np.uint8)


def test_view_manager_recognizes_views(tmp_path):
    a, b = _scene_image(1), _scene_image(2)
    assert float(view_signature(a) @ view_signature(_scene_image(1, 40))) > 0.9
    assert float(view_signature(a) @ view_signature(b)) < 0.45

    vm = ViewManager(tmp_path, switch_after=2)
    assert vm.observe(a) and vm.active == 0
    for _ in range(3):
        assert not vm.observe(_scene_image(1, 30))       # lighting change: same view
    for _ in range(2):                                   # new picture, not yet confirmed:
        assert not vm.observe(b) and not vm.matched      # old view kept, but flagged unusable
        assert vm.active == 0
    assert vm.observe(b) and vm.active == 1 and vm.matched
    for _ in range(3):
        vm.observe(a)
    assert vm.active == 0                                # back to the first preset
    vm.model.add_sample(0.5, 0.5, 0.1, 1.0, 0.0)
    vm.save()
    vm2 = ViewManager(tmp_path)
    assert len(vm2.views) == 2
    vm2.observe(a)
    assert vm2.active == 0 and vm2.model.total_samples == 1


def _textured_scene(seed):
    """A busier synthetic scene (many small facade-like blocks) so keypoint
    matching has corners to work with, like real buildings and kerbs."""
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), 100, np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, 1240), rng.integers(0, 690)
        w, h = rng.integers(8, 60), rng.integers(8, 40)
        img[y:y + h, x:x + w] = rng.integers(0, 255, 3)
    return img


def test_same_preset_in_low_sun_is_the_same_view(tmp_path):
    """Live regression: the same PTZ preset in low morning sun (long shadows)
    with a car filling the foreground correlated 0.42 with its noon edge
    signature -- below the 0.45 match -- and became a duplicate view."""
    noon = _textured_scene(5)
    morning = noon.copy()
    mask = np.zeros(noon.shape[:2], np.uint8)
    for k in range(7):                                            # long tree shadows
        x0 = -400 + 260 * k
        cv2.fillPoly(mask, [np.array([[x0, 720], [x0 + 90, 720], [x0 + 590, 0], [x0 + 500, 0]],
                                     np.int32)], 1)
    morning[mask == 1] = (morning[mask == 1] * 0.3).astype(np.uint8)
    morning[400:720, 250:1000] = (35, 35, 40)                     # a car in the foreground
    vm = ViewManager(tmp_path, switch_after=2)
    vm.observe(noon)
    assert float(view_signature(noon) @ view_signature(morning)) < vm.match_threshold
    for _ in range(4):
        assert not vm.observe(morning)
    assert vm.active == 0 and vm.matched and len(vm.views) == 1


def test_preset_shifted_by_a_few_percent_is_a_different_view(tmp_path):
    a = _textured_scene(6)
    shifted = cv2.warpAffine(a, np.float32([[1, 0, -0.09 * 1280], [0, 1, 0.04 * 720]]), (1280, 720),
                             borderMode=cv2.BORDER_REFLECT)
    vm = ViewManager(tmp_path, switch_after=2)
    vm.observe(a)
    changed = [vm.observe(shifted) for _ in range(4)]
    assert any(changed) and vm.active == 1 and len(vm.views) == 2


def test_view_saved_without_a_reference_picks_one_up(tmp_path):
    a = _textured_scene(7)
    vm = ViewManager(tmp_path)
    vm.observe(a)
    vm.model.references = []                   # as saved by an older version
    vm.save()
    vm2 = ViewManager(tmp_path)
    vm2.observe(a)
    vm2.observe(a)
    assert len(vm2.model.references) == 1
    vm2.save()
    assert len(ViewManager(tmp_path).views[0].references) == 1


def test_a_burned_in_timestamp_does_not_make_every_view_the_same(tmp_path):
    """Overlay text is identical in every view; its keypoints align with no
    shift and no zoom. Inliers that don't span the picture don't count."""
    def stamped(img):
        img = img.copy()
        cv2.rectangle(img, (10, 10), (900, 150), (0, 0, 0), -1)
        for text, y in (("CAM 03  EARTHCAM", 70), ("2026-12-22 09:41:07", 135)):
            cv2.putText(img, text, (25, y), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        return img
    a, b = stamped(_textured_scene(8)), stamped(_textured_scene(9))
    vm = ViewManager(tmp_path, switch_after=2)
    vm.observe(a)
    changed = [vm.observe(b) for _ in range(4)]
    assert any(changed) and vm.active == 1


def test_nothing_is_judged_while_the_view_is_unconfirmed(learned):
    """A PTZ camera moved to another preset: until the new picture is
    recognised, the old map would put people in the wrong places."""
    monitor, t = learned
    m = copy.deepcopy(monitor)
    s = Street(m, seed=12, t=t)
    m.views.matched = False
    m.views.observe = lambda frame: False      # the view check keeps saying "not confirmed"
    intruder = s.add(Person(0, 640, 120, 0.0))  # standing somewhere nobody ever goes
    s.run(20)
    assert s.kinds_for(intruder) == set() and m.paused_reason == "view changed"


def test_memory_store_records_tracks_and_events(tmp_path, learned):
    monitor, t = learned
    store = MemoryStore(tmp_path / "memory.sqlite", camera_id="test-cam")
    m = copy.deepcopy(monitor)
    m.store = store
    s = Street(m, seed=11, t=t)
    stander = s.add(Person(0, 640, 410, 0.0))
    s.run(75)
    m.close()
    tracks = store.query("SELECT * FROM tracks")
    events = store.query("SELECT * FROM events WHERE kind = ?", (LOITER,))
    occupancy = store.query("SELECT * FROM occupancy")
    store.close()
    assert len(tracks) > 10 and all(r["camera_id"] == "test-cam" for r in tracks)
    assert any(r["anomalous"] for r in tracks)
    assert len(events) == 1 and events[0]["end_t"] is not None
    assert "stationary" in events[0]["reason"]
    assert len(occupancy) >= 3
    assert stander.id in {r["target_id"] for r in tracks}


def test_identity_jump_splits_the_track(tmp_path):
    """A tracker ID moved onto someone across the frame is a different
    person's path: the monitor must end the old track and start a new one,
    not learn a 10-heights-per-second sprint between them."""
    store = MemoryStore(tmp_path / "memory.sqlite", camera_id="cam")
    monitor = SceneAnomalyMonitor(config=_config(), store=store)
    t = 0.0
    for i in range(20):
        monitor.update(None, [{"id": 7, "box": (100 + 10 * i, 300, 140 + 10 * i, 400)}], t,
                       frame_shape=SHAPE, detection_count=1)
        t += DT
    for i in range(20):
        monitor.update(None, [{"id": 7, "box": (900 + 10 * i, 500, 940 + 10 * i, 600)}], t,
                       frame_shape=SHAPE, detection_count=1)
        t += DT
    monitor.close()
    rows = store.query("SELECT uid, max_speed_hs FROM tracks WHERE target_id = 7")
    store.close()
    assert len(rows) == 2
    assert all(r["max_speed_hs"] < 1.0 for r in rows)


def test_implausibly_small_person_is_ignored(street):
    """Regression from a live street camera: the face on a bus advertisement
    (a 'person' a third of the usual size here), moving with the bus, was
    reported as someone 5x faster than usual."""
    # 2 real body-heights/s: slow enough not to count as an identity jump,
    # but 6 of ITS OWN heights/s -- which is what makes it look like a sprinter.
    ad = street.add(Person(0, -20, 410, 2 * PERSON_H, h=PERSON_H // 3))
    street.run(6)
    assert street.kinds_for(ad) == set()
    assert street.m.track_alerts() == {} or ad.id not in street.m.track_alerts()


def test_tiny_static_person_where_nobody_goes_is_ignored(street):
    """Regression from a live street camera: a person pictogram on a bin sign
    in a corner nobody walks through was a 'rare zone' alarm. No height was
    ever measured there, so the size check fell back to nothing; the ground-
    plane fit knows a person there would be about 4x that size."""
    sign = street.add(Person(0, 1100, 150, 0.0, h=PERSON_H // 4))
    street.run(10)
    assert street.kinds_for(sign) == set()


def test_normal_size_runner_still_flagged_with_size_check(street):
    runner = street.add(Person(0, -20, 410, 4.5 * PERSON_H, h=int(PERSON_H * 1.1)))
    street.run(4)
    assert SPEED in street.kinds_for(runner)


def test_brisk_walking_is_not_unusual_speed():
    """Regression from a live street camera: where people mostly stroll
    (0.6 heights/s), crossing briskly (1.4 heights/s, ~2.3x) was flagged
    ~15 times an hour. Brisk walking isn't running: the same crossers must
    fire with the old relative-only gate and stay quiet with the running-
    pace gate."""
    monitor = SceneAnomalyMonitor(config=_config())
    slow_street = Street(monitor, seed=5, pace=0.6)
    slow_street.run(1500)
    assert monitor.ready

    def brisk_events(fast_min_speed_hs):
        m = copy.deepcopy(monitor)
        m.cfg.fast_min_speed_hs = fast_min_speed_hs
        s = Street(m, seed=9, t=slow_street.t, pace=0.6)
        brisk = [s.add(Person(0, 30 + 80 * i, 395 + 12 * i, 1.4 * PERSON_H)) for i in range(4)]
        s.run(8)
        return {k for p in brisk for k in s.kinds_for(p)} | {e.kind for e in s.started if e.kind == RUSH}

    assert SPEED in brisk_events(1.0)          # the old gate reproduces the live false alarms
    assert brisk_events(2.0) == set()          # running-pace gate: quiet


# ----------------------------------------------------------------------
# Alarm-rate fixes from a 6-hour live run at a busy tourist crossing
# (~111 alarms, almost all queues, groups and photo stops).

def test_standing_under_a_minute_is_not_loitering(street):
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(45)
    assert LOITER not in street.kinds_for(stander)


def test_a_group_standing_together_is_one_alarm(street):
    group = [street.add(Person(0, 600 + 30 * i, 405 + 5 * i, 0.0)) for i in range(4)]
    street.run(75)
    loiters = [e for e in street.started if e.kind == LOITER]
    assert len(loiters) == 1
    assert loiters[0].target_id in {p.id for p in group}
    assert "standing nearby" in loiters[0].reason


def test_no_repeat_loitering_alarm_on_the_same_spot(street):
    first = street.add(Person(0, 640, 410, 0.0))
    street.run(75)
    assert LOITER in street.kinds_for(first)
    first.vx = PERSON_H                         # walks off ...
    street.run(15)
    second = street.add(Person(0, 650, 412, 0.0))   # ... and someone takes the spot
    street.run(75)
    assert LOITER not in street.kinds_for(second)


def test_person_cut_off_by_the_frame_edge_is_not_loitering(street):
    edge = street.add(Person(0, 10, 410, 0.0))       # box starts left of the frame
    street.run(75)
    assert LOITER not in street.kinds_for(edge)


class _Hopper(Person):
    """A walker whose box slides onto someone 4.5 body-heights ahead in three
    jumps on every other frame (a passing car hiding one of them): a tracker
    hop, not running. Without the per-step check this read as unusual speed."""
    def __init__(self, *a, hop_at, **kw):
        super().__init__(*a, **kw)
        self.hop_at, self.frames, self.hops = hop_at, 0, 0

    def step(self, dt):
        super().step(dt)
        if self.x >= self.hop_at and self.hops < 3:
            self.frames += 1
            if self.frames % 2 == 0:
                self.x += 150
                self.hops += 1


def test_tracker_hop_is_not_unusual_speed(street):
    hopper = street.add(_Hopper(0, -20, 410, PERSON_H, hop_at=300))
    street.run(14)
    assert SPEED not in street.kinds_for(hopper)


def test_end_all_tracks_restarts_dwell_time(street):
    """A stream reconnect: whoever stood there before the gap is not known
    to be the same person after it."""
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(45)
    street.m.end_all_tracks()
    assert not street.m.tracks
    street.run(45)
    assert LOITER not in street.kinds_for(stander)


def test_memory_store_survives_a_locked_database(tmp_path):
    import sqlite3
    path = tmp_path / "memory.sqlite"
    store = MemoryStore(path, camera_id="cam-a", commit_every_s=0.0, busy_timeout_s=0.1)
    other = sqlite3.connect(str(path))
    other.execute("BEGIN EXCLUSIVE")              # another camera mid-commit
    store.add_occupancy(0, 1.0, None, 3)          # must not raise
    assert store.failed_flushes >= 1              # ... the row waits, it isn't lost
    other.rollback()
    other.close()
    store.add_occupancy(0, 2.0, None, 4)
    assert [r["count"] for r in store.query("SELECT count FROM occupancy ORDER BY t")] == [3, 4]
    assert store.dropped_writes == 0
    store.close()


def test_memory_store_never_makes_the_camera_wait(tmp_path):
    """Another camera holding the file must not stall this one's frame
    loop: writes only queue; the background writer retries."""
    import sqlite3
    path = tmp_path / "memory.sqlite"
    store = MemoryStore(path, camera_id="cam-a", commit_every_s=0.05, busy_timeout_s=0.5)
    other = sqlite3.connect(str(path))
    other.execute("BEGIN EXCLUSIVE")
    t0 = time.perf_counter()
    for i in range(200):
        store.add_occupancy(0, float(i), None, i)
    assert time.perf_counter() - t0 < 0.1
    time.sleep(0.3)
    other.rollback()
    other.close()
    rows = store.query("SELECT count(*) AS n FROM occupancy")
    assert rows[0]["n"] == 200 and store.dropped_writes == 0
    store.close()


# ----------------------------------------------------------------------
# User control (src/control.py): zones, switches, pause.

DOOR = [[0.45, 0.50], [0.55, 0.50], [0.55, 0.62], [0.45, 0.62]]      # around (640, 410)


def test_restricted_zone_alarms_even_while_learning():
    monitor = SceneAnomalyMonitor(config=_config())
    monitor.apply_control({"zones": [{"id": "door", "name": "Back door", "type": "restricted",
                                      "points": DOOR, "min_s": 2}]})
    street = Street(monitor, seed=3)
    intruder = street.add(Person(0, 640, 410, 0.0))
    street.run(6, crowd=0)
    assert not monitor.ready
    evs = [e for e in street.started if e.kind == ZONE]
    assert len(evs) == 1 and evs[0].target_id == intruder.id
    assert "Back door" in evs[0].reason


def test_restricted_zone_respects_its_hours():
    monitor = SceneAnomalyMonitor(config=_config())
    monitor.apply_control({"zones": [{"type": "restricted", "points": DOOR,
                                      "hours": "22:00-06:00", "min_s": 1}]})
    noon = datetime(2026, 12, 22, 12, 0)
    for i in range(40):
        monitor.update(None, [{"id": 1, "box": (620, 310, 660, 410)}], i * DT,
                       wall=noon, frame_shape=SHAPE, detection_count=1)
    assert not any(e.kind == ZONE for e in monitor.recent_events)
    night = datetime(2026, 12, 22, 23, 0)
    for i in range(40, 80):
        monitor.update(None, [{"id": 1, "box": (620, 310, 660, 410)}], i * DT,
                       wall=night, frame_shape=SHAPE, detection_count=1)
    assert any(e.kind == ZONE for e in monitor.recent_events)


def test_ignore_zone_silences_loitering_there(street):
    street.m.apply_control({"zones": [{"type": "ignore", "points": DOOR, "kinds": [LOITER]}]})
    stander = street.add(Person(0, 640, 410, 0.0))
    elsewhere = street.add(Person(0, 300, 410, 0.0))
    street.run(75)
    assert LOITER not in street.kinds_for(stander)
    assert LOITER in street.kinds_for(elsewhere)


def test_switched_off_kind_and_pause(street):
    street.m.apply_control({"kinds": {LOITER: False}})
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(75)
    assert LOITER not in street.kinds_for(stander)
    street.m.apply_control({"paused": True})
    runner = street.add(Person(0, -20, 410, 4.5 * PERSON_H))
    street.run(4)
    assert street.kinds_for(runner) == set()


def test_loiter_threshold_from_control(street):
    street.m.apply_control({"loiter_min_s": 200})
    stander = street.add(Person(0, 640, 410, 0.0))
    street.run(120)
    assert LOITER not in street.kinds_for(stander)


# ----------------------------------------------------------------------
# Hidden feet, crowd days and repeats, occupied loitering spots, lighting.

def test_hidden_feet_are_not_judged_or_learned(street):
    """Someone behind a parked car: the box's bottom (their 'feet') is the
    car's roof. Still a believable size for a person there -- so only the
    sudden shrink with the head staying put gives it away."""
    behind_car = street.add(Person(0, 640, 600, 0.0))
    street.run(3)
    behind_car.cut = 30                          # top stays, bottom 30 px higher
    hid_at = street.t
    street.run(10)
    tr = street.m.tracks[behind_car.id]
    assert tr.occl_ref is not None
    assert all(p[6] for p in tr.pending if p[0] > hid_at + 0.5)   # none of it is learned
    assert street.kinds_for(behind_car) == set()
    behind_car.cut = 0                           # steps out from behind it
    street.run(3)
    assert tr.occl_ref is None


def test_runner_along_the_bottom_edge_is_not_judged(street):
    """Cut off by the bottom of the picture: where they really are, and how
    fast they go, is unknown."""
    runner = street.add(Person(0, 100, H + 10, 3.0 * PERSON_H))   # feet just out of view
    street.run(4)
    assert street.kinds_for(runner) == set()
    tr = street.m.tracks[runner.id]
    assert tr.pending and all(p[3] == 0.0 and p[4] is None for p in tr.pending)  # no height, no speed
    assert street.t < tr.unreliable_until             # not judged while cut off


def _crowd_day(monitor, start, normal_s, crowd_s, min_day_s=60.0):
    m = copy.deepcopy(monitor)
    m.cfg.count_min_day_s = min_day_s
    s = Street(m, seed=21, t=start[1])
    s.wall0, s.wall_t0 = start[0], start[1]
    return m, s


def test_crowd_waits_for_more_than_one_day_of_this_hour(learned):
    monitor, t = learned
    day1 = datetime(2026, 12, 21, 9, 0)
    m, s = _crowd_day(monitor, (day1, t), 0, 0)
    s.run(320)                                    # first morning: 320 s watched
    s.run(30, crowd=30)
    assert CROWD not in {e.kind for e in s.started}      # one morning isn't "mornings"

    m, s = _crowd_day(monitor, (day1, t), 0, 0)
    s.run(320)
    s.wall0, s.wall_t0 = datetime(2026, 12, 22, 9, 0), s.t   # the next morning
    s.run(100)
    assert m.model.count_days[2] == 2
    s.run(30, crowd=30)
    assert CROWD in {e.kind for e in s.started}


def test_crowd_alarm_does_not_repeat_unless_it_grows(street):
    street.run(30, crowd=30)
    assert [e.kind for e in street.started].count(CROWD) == 1
    street.run(60, crowd=8)                       # thins out: the alarm ends
    assert CROWD not in street.m.scene.events
    street.run(30, crowd=30)                      # the same crowd again, minutes later
    assert [e.kind for e in street.started].count(CROWD) == 1
    street.run(30, crowd=60)                      # twice as many: that is news
    assert [e.kind for e in street.started].count(CROWD) == 2


def test_spot_stays_reported_while_someone_keeps_standing_there(street):
    street.m.cfg.loiter_repeat_s = 120.0
    first = street.add(Person(0, 640, 410, 0.0))
    street.run(75)
    assert LOITER in street.kinds_for(first)
    second = street.add(Person(0, 655, 412, 0.0))     # joins the group
    street.run(40)
    first.vx = PERSON_H                               # the first one leaves ...
    street.run(150)                                   # ... the group stays, well past 120 s
    assert LOITER not in street.kinds_for(second)
    second.vx = PERSON_H                              # everyone gone
    street.run(140)
    third = street.add(Person(0, 645, 410, 0.0))      # a new person, much later
    street.run(75)
    assert LOITER in street.kinds_for(third)


def test_light_change_keeps_the_view(tmp_path):
    """The stored pictures stop matching (dusk), but the picture lines up
    exactly with the one a moment ago: the camera did not move."""
    a = _textured_scene(10)
    vm = ViewManager(tmp_path, switch_after=2)
    vm.observe(a)
    n_refs = len(vm.model.references)
    real_score = vm._score
    vm._score = lambda model, sig, feats: None        # nothing stored matches any more
    dusk = (a * 0.6).astype(np.uint8)
    for _ in range(4):
        assert not vm.observe(dusk)
    assert vm.active == 0 and vm.matched and len(vm.views) == 1
    assert len(vm.model.references) > n_refs          # dusk is remembered
    shifted = cv2.warpAffine(dusk, np.float32([[1, 0, -0.09 * 1280], [0, 1, 0.04 * 720]]),
                             (1280, 720), borderMode=cv2.BORDER_REFLECT)
    vm._score = real_score
    changed = [vm.observe(shifted) for _ in range(4)]  # a real move is still a new view
    assert any(changed) and vm.active == 1


def test_references_keep_variety(tmp_path):
    vm = ViewManager(tmp_path, max_references=3)
    vm.observe(_textured_scene(11))
    model = vm.model
    first = model.references[0]
    for k in range(5):
        vm._add_reference(model, cv2.cvtColor(_textured_scene(20 + k), cv2.COLOR_BGR2GRAY)[::2, ::2]
                          [:270, :480].copy())
    assert len(model.references) == 3 and model.references[0] is first


def test_days_seen_survive_save_and_load(tmp_path):
    m = SceneModel()
    for day in (100, 100, 101):
        m.add_count(3, 2, 1000.0, day=day, min_day_s=1500.0)
    assert m.count_days[2] == 1                       # day 100 reached 2000 s, day 101 only 1000
    m.save(tmp_path / "v.npz")
    assert SceneModel.load(tmp_path / "v.npz").count_days[2] == 1


def test_merging_views_of_the_same_place(tmp_path):
    from app.merge_views import merge_views
    views = tmp_path / "views"
    a, b, c = SceneModel(), SceneModel(), SceneModel()
    a.add_sample(0.5, 0.5, 0.1, 1.0, 0.0)
    b.add_sample(0.5, 0.5, 0.1, 1.0, 0.0)
    b.add_count(4, 2, 2000.0, day=7, min_day_s=1800.0)
    c.add_sample(0.1, 0.1, 0.1, None, None)
    a.references = [np.zeros((270, 480), np.uint8)]
    b.references = [np.full((270, 480), 200, np.uint8)]
    for i, m in enumerate((a, c, b)):          # views 0 and 2 are the same place
        m.save(views / f"view_{i:02d}.npz")
    backup = merge_views(views, [0, 2])
    assert len(list(backup.glob("view_*.npz"))) == 3
    vm = ViewManager(views)
    assert len(vm.views) == 2
    merged, other = vm.views
    assert merged.total_samples == 2 and merged.count_days[2] == 1
    assert len(merged.references) == 2
    assert other.total_samples == 1
