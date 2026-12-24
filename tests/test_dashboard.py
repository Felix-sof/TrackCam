"""The local dashboard: API over memory.sqlite, files, and an HTTP smoke test."""

import json
import threading
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from app.dashboard import Dashboard, make_handler
from src.memory_store import MemoryStore


def _event(i, camera, kind="loitering", snapshot=None):
    wall = datetime(2026, 12, 22, 20, i, tzinfo=timezone.utc)
    return SimpleNamespace(to_dict=lambda: {
        "id": f"s-e{i}", "view_id": 0, "kind": kind, "track_uid": f"t{i}",
        "start_t": float(i), "end_t": None, "start_wall": wall.isoformat(timespec="seconds"),
        "end_wall": None, "peak_score": 0.9, "reason": f"stationary for {i}m",
        "box": [1, 2, 3, 4], "snapshot_path": snapshot})


def _review(i, concern):
    return SimpleNamespace(event_id=f"s-e{i}", kind="loitering", model="m", concern=concern,
                           what_is_happening=f"what {i}", why="why", suggested_action="nothing",
                           reviewed_wall="2026-12-22T20:00:00", latency_s=1.0, error=None)


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "scenes"
    events_dir = root / "dublin" / "events"
    events_dir.mkdir(parents=True)
    (events_dir / "s-e1_loitering.jpg").write_bytes(b"\xff\xd8one")
    (root / "dublin" / "live.jpg").write_bytes(b"\xff\xd8live")
    (root / "dublin" / "live.json").write_text(json.dumps(
        {"camera_id": "dublin", "people": 58, "state": "watching"}), encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside the scene dir")
    store = MemoryStore(root / "memory.sqlite", camera_id="dublin", commit_every_s=0.0)
    # stored the way main.py stores it: relative to the working dir, Windows separators
    store.upsert_event(_event(1, "dublin", snapshot="scenes\\dublin\\events\\s-e1_loitering.jpg"))
    store.upsert_event(_event(2, "dublin"))
    store.upsert_event(_event(3, "dublin", kind="unusual_speed"))
    store.add_review(_review(1, "none"))
    store.add_review(_review(3, "high"))
    store.close()
    return Dashboard(root)


def test_events_newest_first_with_reviews(scene):
    data = scene.events(camera="dublin")
    assert [e["id"] for e in data["events"]] == ["s-e3", "s-e2", "s-e1"]
    assert data["events"][0]["concern"] == "high" and data["events"][1]["concern"] is None
    assert data["by_concern"] == {"high": 1, "none": 1, "unreviewed": 1}
    assert set(data["kinds"]) == {"loitering", "unusual_speed"}


def test_filters(scene):
    assert [e["id"] for e in scene.events(concern="high")["events"]] == ["s-e3"]
    assert [e["id"] for e in scene.events(concern="unreviewed")["events"]] == ["s-e2"]
    assert [e["id"] for e in scene.events(kind="unusual_speed")["events"]] == ["s-e3"]
    assert scene.events(camera="nowhere")["total"] == 0


def test_cameras_show_live_status(scene):
    (cam,) = scene.cameras()
    assert cam["camera_id"] == "dublin" and cam["has_live"] and cam["events"] == 3
    assert cam["status"]["people"] == 58


def test_snapshot_found_from_stored_path(scene):
    assert scene.snapshot_file("s-e1").read_bytes() == b"\xff\xd8one"
    assert scene.snapshot_file("s-e2") is None          # no snapshot stored
    assert scene.snapshot_file("missing") is None


def test_files_outside_the_scene_dir_are_refused(scene):
    assert scene.live_file("..") is None
    assert scene.live_file("../secret.txt") is None
    assert scene.live_file("..\\secret.txt") is None
    assert scene._inside(scene.root.parent / "secret.txt") is None


def test_database_is_opened_read_only(scene):
    con = scene._connect()
    with pytest.raises(Exception):
        con.execute("DELETE FROM events")
    con.close()


def test_http_smoke(scene):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(scene))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "TrackCam" in page
        data = json.loads(urllib.request.urlopen(base + "/api/events?camera=dublin").read())
        assert data["total"] == 3
        assert urllib.request.urlopen(base + "/snapshot/s-e1").read() == b"\xff\xd8one"
        assert urllib.request.urlopen(base + "/live/dublin").read() == b"\xff\xd8live"
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/live/..%2Fsecret.txt")
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


# ----------------------------------------------------------------------
# Control: settings, labels, "normal here", starting and stopping cameras.

def _post(base, path, body, headers=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"X-TrackCam": "1"} if headers is None else headers)})
    return json.loads(urllib.request.urlopen(req).read())


def test_labels_live_outside_the_camera_database(scene):
    scene.set_label("s-e3", "important")
    scene.set_label("s-e1", "harmless")
    scene.set_label("s-e1", "false")                 # changed their mind
    data = scene.events(camera="dublin")
    assert {e["id"]: e["label"] for e in data["events"]} == {
        "s-e3": "important", "s-e2": None, "s-e1": "false"}
    assert data["labels"] == {"important": 1, "false": 1}
    scene.set_label("s-e3", None)
    assert scene.events()["labels"] == {"false": 1}
    with pytest.raises(ValueError):
        scene.set_label("s-e2", "boring")
    with pytest.raises(LookupError):
        scene.set_label("nope", "important")
    assert (scene.root / "labels.sqlite").exists()


def test_settings_roundtrip_and_validation(scene):
    c = scene.set_control("dublin", {"paused": True, "kinds": {"crowd": False},
                                     "command": {"name": "stop", "id": "x"}})
    assert c["paused"] and not c["kinds"]["crowd"] and c["command"] is None
    assert scene.control("dublin")["version"] == c["version"]
    with pytest.raises(ValueError):
        scene.control("../etc")
    with pytest.raises(ValueError):
        scene.set_control("Bad Name", {})


def test_normal_spot_makes_an_ignore_zone_round_the_feet(tmp_path):
    import cv2
    import numpy as np
    from src.control import point_in_polygon
    root = tmp_path / "scenes"
    (root / "cam" / "events").mkdir(parents=True)
    cv2.imwrite(str(root / "cam" / "events" / "s-e7.jpg"), np.zeros((720, 1280, 3), np.uint8))
    store = MemoryStore(root / "memory.sqlite", camera_id="cam", commit_every_s=0.0)
    ev = _event(7, "cam", snapshot=str(root / "cam" / "events" / "s-e7.jpg"))
    d = ev.to_dict()
    d["box"] = [600, 300, 680, 500]                  # feet at (640, 500) of 1280x720
    store.upsert_event(SimpleNamespace(to_dict=lambda: d))
    store.close()
    dash = Dashboard(root)
    c = dash.normal_spot("s-e7")
    (zone,) = c["zones"]
    assert zone["type"] == "ignore" and zone["kinds"] == ["loitering"] and zone["auto"]
    assert point_in_polygon(0.5, 500 / 720, zone["points"])
    assert not point_in_polygon(0.2, 0.5, zone["points"])


def test_start_and_stop_camera(scene):
    launched = []
    scene._launch = lambda argv, log: launched.append(argv) or SimpleNamespace(poll=lambda: None)
    with pytest.raises(ValueError):
        scene.start_camera("lobby", url="file:///C:/secret")
    with pytest.raises(ValueError):
        scene.start_camera("lobby", url="https://example.com/s", timezone="Mars/Base")
    scene.start_camera("lobby", url="https://example.com/live.m3u8", timezone="Europe/Istanbul")
    argv = launched[0]
    assert argv[argv.index("--camera-id") + 1] == "lobby"
    assert argv[argv.index("--video") + 1] == "https://example.com/live.m3u8"
    assert "--vlm" in argv and argv[argv.index("--timezone") + 1] == "Europe/Istanbul"
    with pytest.raises(RuntimeError):                # already running
        scene.start_camera("lobby")
    scene.stop_camera("lobby")
    assert scene.control("lobby")["command"]["name"] == "stop"
    # restarting later reuses the saved address and clears the old stop
    scene._children.clear()
    scene.start_camera("lobby", gemini=False)
    assert scene.control("lobby")["command"] is None
    assert "--vlm" not in launched[1] and "https://example.com/live.m3u8" in launched[1]


def test_occupancy_buckets(scene):
    store = MemoryStore(scene.db_path, camera_id="dublin", commit_every_s=0.0)
    for i, n in enumerate([4, 6, 10, 2]):
        store.add_occupancy(0, float(i), datetime(2026, 12, 22, 20, i * 5, tzinfo=timezone.utc), n)
    store.close()
    data = scene.occupancy("dublin")
    assert [(b["mean"], b["max"]) for b in data["buckets"]] == [(5.0, 6), (6.0, 10)]


def test_changes_need_this_page(scene):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(scene))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _post(base, "/api/control/dublin", {"paused": True})["paused"] is True
        assert _post(base, "/api/label/s-e2", {"label": "harmless"})["label"] == "harmless"
        for headers in ({},                                                  # no custom header
                        {"X-TrackCam": "1", "Origin": "https://evil.example"},
                        {"X-TrackCam": "1", "Host": "evil.example"}):
            with pytest.raises(urllib.error.HTTPError) as err:
                _post(base, "/api/control/dublin", {"paused": False}, headers=headers)
            assert err.value.code == 403
        assert scene.control("dublin")["paused"] is True
        with pytest.raises(urllib.error.HTTPError) as err:
            _post(base, "/api/label/missing", {"label": "harmless"})
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_a_stopped_camera_is_not_running(scene):
    live = scene.root / "dublin" / "live.json"
    live.write_text(json.dumps({"camera_id": "dublin", "state": "watching"}), encoding="utf-8")
    assert scene.is_running("dublin")                 # fresh status file
    live.write_text(json.dumps({"camera_id": "dublin", "state": "stopped"}), encoding="utf-8")
    assert not scene.is_running("dublin")             # it said goodbye
