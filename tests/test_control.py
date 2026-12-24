"""control.json: validation, atomic writes, change detection, geometry."""

import json
from datetime import datetime

from src.control import (
    ALL_KINDS, ControlWatcher, clean_control, default_control, hours_active,
    point_in_polygon, read_control, write_control, zone_around,
)

SQUARE = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]


def test_garbage_falls_back_to_defaults():
    assert clean_control(None) == default_control()
    assert clean_control("nope") == default_control()
    c = clean_control({"paused": 1, "loiter_min_s": "abc", "kinds": {"loitering": 0, "bogus": 1},
                       "zones": [{"type": "restricted", "points": [[0, 0], [1, 1]]},   # 2 points
                                 {"type": "weird", "points": SQUARE},
                                 {"type": "ignore", "points": [[0, 0], [2, -1], ["x", 1]]},
                                 {"type": "ignore", "points": SQUARE, "kinds": ["loitering", "zzz"]}],
                       "command": {"name": "rm -rf"}})
    assert c["paused"] is True and c["loiter_min_s"] == 60.0
    assert c["kinds"]["loitering"] is False and "bogus" not in c["kinds"]
    assert len(c["zones"]) == 1 and c["zones"][0]["kinds"] == ["loitering"]
    assert c["command"] is None


def test_values_are_clamped():
    c = clean_control({"loiter_min_s": 1, "zones": [
        {"type": "restricted", "points": [[-1, -1], [2, 0], [0.5, 3]], "hours": "25:00-26:00",
         "min_s": -5}]})
    assert c["loiter_min_s"] == 20.0
    z = c["zones"][0]
    assert z["points"] == [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
    assert z["hours"] == "" and z["min_s"] == 0.0


def test_write_read_and_version(tmp_path):
    path = tmp_path / "cam" / "control.json"
    c1 = write_control(path, {"paused": True})
    c2 = write_control(path, {**c1, "loiter_min_s": 90})
    assert c2["version"] == c1["version"] + 1
    back = read_control(path)
    assert back["paused"] is True and back["loiter_min_s"] == 90.0
    (tmp_path / "cam" / "control.json").write_text("{half a file", encoding="utf-8")
    assert read_control(path) == default_control()


def test_watcher_sees_changes(tmp_path):
    now = [0.0]
    path = tmp_path / "control.json"
    w = ControlWatcher(path, interval_s=2.0, clock=lambda: now[0])
    assert w.poll() is None                      # no file yet
    write_control(path, {"paused": True})
    now[0] += 2.1
    assert w.poll()["paused"] is True
    now[0] += 2.1
    assert w.poll() is None                      # unchanged
    write_control(path, {"paused": False, "loiter_min_s": 120})
    now[0] += 0.5
    assert w.poll() is None                      # not time to look yet
    now[0] += 2.0
    assert w.poll()["loiter_min_s"] == 120.0


def test_geometry():
    assert point_in_polygon(0.5, 0.5, SQUARE)
    assert not point_in_polygon(0.7, 0.5, SQUARE)
    ring = zone_around(0.5, 0.5, 0.05, 0.08)
    assert point_in_polygon(0.5, 0.5, ring) and not point_in_polygon(0.5, 0.6, ring)


def test_hours_wrap_midnight():
    at = lambda h, m=0: datetime(2026, 12, 22, h, m)
    assert hours_active("22:00-06:00", at(23)) and hours_active("22:00-06:00", at(5, 59))
    assert not hours_active("22:00-06:00", at(12))
    assert hours_active("09:00-17:00", at(9)) and not hours_active("09:00-17:00", at(17))
    assert hours_active("", at(3)) and hours_active("22:00-06:00", None)


def test_every_kind_has_a_switch():
    assert set(default_control()["kinds"]) == set(ALL_KINDS)
    json.dumps(default_control())


def test_watcher_never_misses_back_to_back_writes(tmp_path):
    now = [0.0]
    path = tmp_path / "control.json"
    w = ControlWatcher(path, clock=lambda: now[0])
    for i in range(50):                      # faster than any file clock ticks
        write_control(path, {"loiter_min_s": 30 + i})
        now[0] += 3
        assert w.poll()["loiter_min_s"] == 30 + i
