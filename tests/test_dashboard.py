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
