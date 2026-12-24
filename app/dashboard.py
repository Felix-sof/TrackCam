"""TrackCam dashboard: a local web page for the scene cameras.

    python app/dashboard.py --scene scenes            # then open http://127.0.0.1:8765

Shows, for every camera under the scene directory:
- what the camera sees now (the annotated frame app/main.py writes every 2 s),
- its alarms, newest first: snapshot, the statistical reason and -- with
  `--vlm` -- the vision-language model's verdict (none / low / medium / high),
  filterable by camera, concern and kind; the page refreshes itself.

and lets the user run them:
- settings per camera (src/control.py -> <scene>/<camera>/control.json, which
  the camera re-reads within ~2 s): alarm kinds on/off, pause, loitering
  threshold, Gemini on/off with a note about the place, and zones drawn on
  the live picture -- "ignore" (no alarms from there) and "restricted"
  (alarm when someone is inside, optionally only at set hours);
- per alarm: a label (important / harmless / false alarm, kept in
  <scene>/labels.sqlite) and "treat this spot as normal" (an ignore zone);
- start a camera from a stream URL, stop it gracefully.

memory.sqlite stays the cameras' own: the dashboard opens it read-only. It
listens on 127.0.0.1 only -- the snapshots show real people; don't expose it
to a network without access control. Every change must come from this page
itself (a custom header plus Host/Origin checks), so another website open in
the same browser can't drive it. Needs only the standard library and OpenCV
(for the zoomed thumbnails).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.control import (  # noqa: E402
    ZONE_KIND, clean_control, control_path, read_control, write_control, zone_around,
)

CONCERNS = ("high", "medium", "low", "none")
LABELS = ("important", "harmless", "false")
CAMERA_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
URL_OK = re.compile(r"^(https?|rtsps?)://[^\s\"'<>]{3,500}$", re.I)
LIVE_FRESH_S = 20          # live.json younger than this: the camera is running
THUMB_W, THUMB_H = 640, 360
PROCESS_MAX_SIDE = 1920      # config.PROCESS_MAX_SIDE: frames are at most this long


def focus_crop(img, box, out_w=THUMB_W, out_h=THUMB_H, context=2.6):
    """A 16:9 crop of `img` centred on `box` (x1, y1, x2, y2 in img pixels),
    `context` box-heights tall, resized to out_w x out_h. Without a box: the
    whole picture."""
    import cv2
    H, W = img.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = box
        ch = min(H, max(context * (y2 - y1), 1.2 * (x2 - x1) * out_h / out_w, 160))
        cw = min(W, ch * out_w / out_h)
        ch = cw * out_h / out_w
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        left = int(min(max(cx - cw / 2, 0), W - cw))
        top = int(min(max(cy - ch / 2, 0), H - ch))
        img = img[top:top + int(ch), left:left + int(cw)]
    return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)


def snapshot_box(snap_w, snap_h, box_json, snapshot_box_json, frame_extent=None):
    """The event box in snapshot pixels. Newer events store it. For older
    ones the snapshot is the frame scaled to <= 1280 px wide: if any box of
    this camera reaches past the snapshot (`frame_extent` = the largest box
    corner seen), its frames were bigger -- PROCESS_MAX_SIDE wide."""
    if snapshot_box_json:
        return json.loads(snapshot_box_json)
    if not box_json:
        return None
    box = json.loads(box_json)
    max_x, max_y = frame_extent or (box[2], box[3])
    if max_x <= snap_w and max_y <= snap_h:
        return box
    s = snap_w / PROCESS_MAX_SIDE
    return [v * s for v in box]


class Dashboard:
    def __init__(self, scene_dir: str | Path, thumb_cache: int = 400, launcher=None):
        self.root = Path(scene_dir).resolve()
        self.db_path = self.root / "memory.sqlite"
        self.labels_path = self.root / "labels.sqlite"
        self._thumbs: OrderedDict = OrderedDict()
        self._thumb_cache = thumb_cache
        self._launch = launcher or self._popen
        self._children: dict = {}            # cameras this dashboard started

    # -- labels (the user's, never in the cameras' database) -------------
    def _labels_db(self):
        con = sqlite3.connect(self.labels_path, timeout=10)
        con.execute("CREATE TABLE IF NOT EXISTS labels (event_id TEXT PRIMARY KEY, "
                    "camera_id TEXT, label TEXT, updated TEXT)")
        return con

    def labels_for(self, ids) -> dict:
        ids = list(ids)
        if not ids or not self.labels_path.exists():
            return {}
        con = self._labels_db()
        with con:
            rows = con.execute(f"SELECT event_id, label FROM labels WHERE event_id IN "
                               f"({','.join('?' * len(ids))})", ids).fetchall()
        con.close()
        return dict(rows)

    def label_counts(self, camera: str | None = None) -> dict:
        if not self.labels_path.exists():
            return {}
        con = self._labels_db()
        with con:
            sql, params = "SELECT label, COUNT(*) FROM labels", []
            if camera:
                sql, params = sql + " WHERE camera_id = ?", [camera]
            out = dict(con.execute(sql + " GROUP BY label", params).fetchall())
        con.close()
        return out

    def set_label(self, event_id: str, label: str | None) -> dict:
        row = self._event_row(event_id)
        if row is None:
            raise LookupError("no such alarm")
        if label is not None and label not in LABELS:
            raise ValueError(f"label must be one of {', '.join(LABELS)}")
        con = self._labels_db()
        with con:
            if label is None:
                con.execute("DELETE FROM labels WHERE event_id = ?", (event_id,))
            else:
                con.execute("INSERT OR REPLACE INTO labels VALUES (?, ?, ?, ?)",
                            (event_id, row["camera_id"], label,
                             datetime.now().isoformat(timespec="seconds")))
        con.close()
        return {"event_id": event_id, "label": label}

    # -- camera settings --------------------------------------------------
    def _camera_dir(self, camera: str) -> Path:
        if not CAMERA_NAME.match(camera or ""):
            raise ValueError("camera names are 1-40 of a-z 0-9 _ -")
        return self.root / camera

    def control(self, camera: str) -> dict:
        self._camera_dir(camera)
        return read_control(control_path(self.root, camera))

    def set_control(self, camera: str, data: dict) -> dict:
        self._camera_dir(camera)
        if not isinstance(data, dict):
            raise ValueError("settings must be a JSON object")
        path = control_path(self.root, camera)
        current = read_control(path)
        merged = {**current, **{k: v for k, v in data.items() if k != "command"}}
        merged["command"] = current["command"]        # commands only via start/stop
        return write_control(path, merged)

    def normal_spot(self, event_id: str) -> dict:
        """"Treat this spot as normal": an ignore zone for this alarm's kind
        around the flagged person's feet."""
        row = self._event_row(event_id)
        if row is None:
            raise LookupError("no such alarm")
        con = self._connect()
        with con:
            kind = con.execute("SELECT kind FROM events WHERE id = ?", (event_id,)).fetchone()[0]
        con.close()
        if kind == ZONE_KIND:
            raise ValueError("this alarm comes from a restricted zone -- edit the zone instead")
        path = self.snapshot_file(event_id)
        if path is None or not row["box_json"]:
            raise ValueError("this alarm has no person box to place a zone around")
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("the alarm picture could not be read")
        h, w = img.shape[:2]
        box = snapshot_box(w, h, row["box_json"], row["snapshot_box_json"],
                           self._frame_extent(row["camera_id"]))
        u, v = (box[0] + box[2]) / 2 / w, box[3] / h
        rv = max(0.6 * (box[3] - box[1]) / h, 0.03)
        zone = {"id": "n" + uuid.uuid4().hex[:7], "type": "ignore", "auto": True,
                "name": f"normal: {kind}", "kinds": [kind],
                "points": zone_around(u, v, rv * h / w, rv)}
        control = self.control(row["camera_id"])
        control["zones"].append(zone)
        return self.set_control(row["camera_id"], control)

    # -- running cameras ------------------------------------------------
    def _status(self, camera: str) -> dict | None:
        try:
            return json.loads((self.root / camera / "live.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def is_running(self, camera: str) -> bool:
        child = self._children.get(camera)
        if child is not None and child.poll() is None:
            return True
        live = self.root / camera / "live.json"
        try:
            fresh = time.time() - live.stat().st_mtime < LIVE_FRESH_S
        except OSError:
            return False
        return fresh and (self._status(camera) or {}).get("state") != "stopped"

    def _popen(self, argv, log_path: Path):
        log = open(log_path, "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            return subprocess.Popen(argv, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=flags)
        finally:
            log.close()

    def start_camera(self, camera: str, url: str | None = None, timezone: str | None = None,
                     gemini: bool = True) -> dict:
        cam_dir = self._camera_dir(camera)
        saved = {}
        try:
            saved = json.loads((cam_dir / "camera.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        url = (url or saved.get("url") or "").strip()
        timezone = (timezone or saved.get("timezone") or "").strip()
        if not URL_OK.match(url):
            raise ValueError("give the stream as an http(s):// or rtsp:// address")
        if timezone:
            from zoneinfo import available_timezones
            if timezone not in available_timezones():
                raise ValueError(f"unknown time zone {timezone!r} (e.g. Europe/Istanbul)")
        if self.is_running(camera):
            raise RuntimeError(f"camera '{camera}' is already running")
        cam_dir.mkdir(parents=True, exist_ok=True)
        (cam_dir / "camera.json").write_text(json.dumps(
            {"url": url, "timezone": timezone, "gemini": bool(gemini)}, indent=1),
            encoding="utf-8")
        control = read_control(control_path(self.root, camera))
        if control["command"] is not None:              # an old stop must not stop it
            control["command"] = None
            write_control(control_path(self.root, camera), control)
        argv = [sys.executable, "-u", str(REPO / "app" / "main.py"), "--video", url,
                "--scene", str(self.root), "--camera-id", camera, "--headless"]
        if timezone:
            argv += ["--timezone", timezone]
        if gemini:
            argv += ["--vlm", "gemini", "--vlm-language", "Turkish"]
        self._children[camera] = self._launch(argv, cam_dir / "camera.log")
        return {"camera_id": camera, "started": True}

    def stop_camera(self, camera: str) -> dict:
        self._camera_dir(camera)
        path = control_path(self.root, camera)
        control = read_control(path)
        control["command"] = {"name": "stop", "id": uuid.uuid4().hex[:12]}
        write_control(path, control)
        return {"camera_id": camera, "stopping": True}

    # -- people over time --------------------------------------------------
    def occupancy(self, camera: str, hours: float = 24.0, bucket_min: int = 10) -> dict:
        con = self._connect()
        if con is None:
            return {"buckets": []}
        with con:
            last = con.execute("SELECT MAX(wall) FROM occupancy WHERE camera_id = ?",
                               (camera,)).fetchone()[0]
            if last is None:
                con.close()
                return {"buckets": []}
            since = (datetime.fromisoformat(last) - timedelta(hours=hours)).isoformat()
            rows = con.execute("SELECT wall, count FROM occupancy WHERE camera_id = ? AND "
                               "wall >= ? ORDER BY wall", (camera, since)).fetchall()
        con.close()
        buckets: OrderedDict = OrderedDict()
        for wall, count in rows:
            dt = datetime.fromisoformat(wall)
            key = dt.replace(minute=dt.minute - dt.minute % bucket_min, second=0, microsecond=0)
            b = buckets.setdefault(key, [0, 0, 0])
            b[0] += count
            b[1] += 1
            b[2] = max(b[2], count)
        return {"bucket_min": bucket_min, "buckets": [
            {"t": k.isoformat(timespec="minutes"), "mean": round(v[0] / v[1], 1), "max": v[2]}
            for k, v in buckets.items()]}

    # -- data -----------------------------------------------------------
    def _connect(self):
        if not self.db_path.exists():
            return None
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True, timeout=5)
        con.row_factory = sqlite3.Row
        return con

    def _has_reviews(self, con) -> bool:
        return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reviews'"
                           ).fetchone() is not None

    def cameras(self) -> list[dict]:
        names = set()
        if self.root.exists():
            names |= {p.name for p in self.root.iterdir() if p.is_dir()}
        con = self._connect()
        counts = {}
        if con is not None:
            with con:
                names |= {r[0] for r in con.execute("SELECT DISTINCT camera_id FROM events")}
                for r in con.execute("SELECT camera_id, COUNT(*), MAX(start_wall) FROM events "
                                     "GROUP BY camera_id"):
                    counts[r[0]] = {"events": r[1], "last_event": r[2]}
            con.close()
        out = []
        for name in sorted(names):
            status = None
            live = self.root / name / "live.json"
            if live.exists():
                try:
                    status = json.loads(live.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    status = None
            saved = None
            try:
                saved = json.loads((self.root / name / "camera.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            out.append({"camera_id": name, "status": status,
                        "has_live": (self.root / name / "live.jpg").exists(),
                        "running": self.is_running(name) if CAMERA_NAME.match(name) else False,
                        "can_start": bool(saved and saved.get("url")),
                        **counts.get(name, {"events": 0, "last_event": None})})
        return out

    def events(self, camera: str | None = None, concern: str | None = None,
               kind: str | None = None, limit: int = 60, offset: int = 0) -> dict:
        con = self._connect()
        if con is None:
            return {"events": [], "total": 0, "by_concern": {}}
        with con:
            reviews = self._has_reviews(con)
            cols = ("e.id, e.camera_id, e.kind, e.start_wall, e.end_wall, e.peak_score, "
                    "e.reason, e.track_uid")
            join = ""
            if reviews:
                cols += (", r.concern, r.what_is_happening, r.why, r.suggested_action, "
                         "r.model, r.error, r.latency_s")
                join = " LEFT JOIN reviews r ON r.event_id = e.id"
            where, params = [], []
            if camera:
                where.append("e.camera_id = ?")
                params.append(camera)
            if kind:
                where.append("e.kind = ?")
                params.append(kind)
            if concern and reviews:
                if concern == "unreviewed":
                    where.append("r.event_id IS NULL")
                else:
                    where.append("r.concern = ?")
                    params.append(concern)
            sql_where = (" WHERE " + " AND ".join(where)) if where else ""
            total = con.execute(f"SELECT COUNT(*) FROM events e{join}{sql_where}", params
                                ).fetchone()[0]
            rows = con.execute(
                f"SELECT {cols} FROM events e{join}{sql_where} "
                f"ORDER BY e.start_wall DESC, e.id DESC LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)]).fetchall()
            by_concern = {}
            if reviews:
                cam_where = " WHERE e.camera_id = ?" if camera else ""
                for r in con.execute(f"SELECT COALESCE(r.concern, 'unreviewed'), COUNT(*) "
                                     f"FROM events e{join}{cam_where} GROUP BY 1",
                                     [camera] if camera else []):
                    by_concern[r[0]] = r[1]
            kinds = [r[0] for r in con.execute("SELECT DISTINCT kind FROM events ORDER BY 1")]
        con.close()
        events = [dict(r) for r in rows]
        labels = self.labels_for(e["id"] for e in events)
        for e in events:
            e["label"] = labels.get(e["id"])
        return {"events": events, "total": total, "by_concern": by_concern, "kinds": kinds,
                "labels": self.label_counts(camera)}

    # -- files ----------------------------------------------------------
    def _inside(self, path: Path) -> Path | None:
        try:
            p = path.resolve()
        except OSError:
            return None
        return p if p.is_file() and p.is_relative_to(self.root) else None

    def _event_row(self, event_id: str):
        con = self._connect()
        if con is None:
            return None
        with con:
            cols = {r[1] for r in con.execute("PRAGMA table_info(events)")}
            extra = ", snapshot_box_json" if "snapshot_box_json" in cols else ", NULL AS snapshot_box_json"
            row = con.execute(f"SELECT camera_id, snapshot_path, box_json{extra} FROM events "
                              f"WHERE id = ?", (event_id,)).fetchone()
        con.close()
        return row

    def _frame_extent(self, camera_id: str):
        """Largest box corner (x, y) among this camera's events."""
        con = self._connect()
        if con is None:
            return None
        mx = my = 0
        with con:
            for (bj,) in con.execute("SELECT box_json FROM events WHERE camera_id = ? AND "
                                     "box_json IS NOT NULL", (camera_id,)):
                b = json.loads(bj)
                mx, my = max(mx, b[2]), max(my, b[3])
        con.close()
        return mx, my

    def thumbnail(self, event_id: str) -> bytes | None:
        """JPEG zoomed on the flagged person (cached in memory)."""
        if event_id in self._thumbs:
            self._thumbs.move_to_end(event_id)
            return self._thumbs[event_id]
        path = self.snapshot_file(event_id)
        if path is None:
            return None
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        row = self._event_row(event_id)
        box = snapshot_box(img.shape[1], img.shape[0], row["box_json"], row["snapshot_box_json"],
                           self._frame_extent(row["camera_id"]))
        ok, buf = cv2.imencode(".jpg", focus_crop(img, box), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        data = buf.tobytes()
        self._thumbs[event_id] = data
        if len(self._thumbs) > self._thumb_cache:
            self._thumbs.popitem(last=False)
        return data

    def snapshot_file(self, event_id: str) -> Path | None:
        row = self._event_row(event_id)
        if row is None or not row["snapshot_path"]:
            return None
        stored = Path(row["snapshot_path"].replace("\\", "/"))
        for candidate in (stored if stored.is_absolute() else self.root.parent / stored,
                          self.root / row["camera_id"] / "events" / stored.name):
            found = self._inside(candidate)
            if found is not None:
                return found
        return None

    def live_file(self, camera: str) -> Path | None:
        if "/" in camera or "\\" in camera or camera in ("", ".", ".."):
            return None
        return self._inside(self.root / camera / "live.jpg")


# ----------------------------------------------------------------------
def make_handler(dash: Dashboard):
    page_path = Path(__file__).with_name("dashboard.html")
    page = {"mtime": None, "bytes": b""}

    def page_bytes() -> bytes:                 # re-read when the file changes
        mtime = page_path.stat().st_mtime_ns
        if mtime != page["mtime"]:
            page["bytes"], page["mtime"] = page_path.read_bytes(), mtime
        return page["bytes"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):          # keep the console quiet
            pass

        def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK, cache="no-store"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _file(self, path: Path | None, cache="no-store"):
            if path is None:
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            try:
                data = path.read_bytes()
            except OSError:                         # e.g. being replaced right now
                self._send(b"busy", "text/plain", HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self._send(data, mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                       cache=cache)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._send(page_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/cameras":
                    self._json(dash.cameras())
                elif url.path == "/api/events":
                    self._json(dash.events(
                        camera=q.get("camera") or None, concern=q.get("concern") or None,
                        kind=q.get("kind") or None,
                        limit=min(max(int(q.get("limit", 60)), 1), 500),
                        offset=max(int(q.get("offset", 0)), 0)))
                elif url.path.startswith("/thumb/"):
                    data = dash.thumbnail(unquote(url.path[len("/thumb/"):]))
                    if data is None:
                        self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    else:
                        self._send(data, "image/jpeg", cache="max-age=600")
                elif url.path.startswith("/snapshot/"):
                    self._file(dash.snapshot_file(unquote(url.path[len("/snapshot/"):])),
                               cache="max-age=600")
                elif url.path.startswith("/live/"):
                    self._file(dash.live_file(unquote(url.path[len("/live/"):])))
                elif url.path.startswith("/api/control/"):
                    self._json(dash.control(unquote(url.path[len("/api/control/"):])))
                elif url.path.startswith("/api/occupancy/"):
                    self._json(dash.occupancy(unquote(url.path[len("/api/occupancy/"):]),
                                              hours=min(max(float(q.get("hours", 24)), 1), 168)))
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (ValueError, sqlite3.Error) as exc:
                self._send(f"error: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

        # -- changes --------------------------------------------------------
        def _from_this_page(self) -> bool:
            """Only this page may change things. A custom header can't be sent
            cross-site without a CORS preflight (which we never allow), and
            Host/Origin must be this server (stops DNS rebinding)."""
            if self.headers.get("X-TrackCam") != "1":
                return False
            port = self.server.server_address[1]
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
            if self.headers.get("Host") not in allowed:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin.split("://", 1)[-1] in allowed

        def do_POST(self):
            if not self._from_this_page():
                self._send(b"forbidden", "text/plain", HTTPStatus.FORBIDDEN)
                return
            url = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 256 * 1024:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                parts = [unquote(p) for p in url.path.strip("/").split("/")]
                if parts[:2] == ["api", "control"] and len(parts) == 3:
                    self._json(dash.set_control(parts[2], body))
                elif parts[:2] == ["api", "label"] and len(parts) == 3:
                    self._json(dash.set_label(parts[2], body.get("label")))
                elif parts[:2] == ["api", "normal"] and len(parts) == 3:
                    self._json(dash.normal_spot(parts[2]))
                elif parts[:2] == ["api", "cameras"] and len(parts) == 4 and parts[3] == "start":
                    self._json(dash.start_camera(parts[2], url=body.get("url"),
                                                 timezone=body.get("timezone"),
                                                 gemini=bool(body.get("gemini", True))))
                elif parts[:2] == ["api", "cameras"] and len(parts) == 4 and parts[3] == "stop":
                    self._json(dash.stop_camera(parts[2]))
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except LookupError as exc:
                self._send(json.dumps({"error": str(exc)}).encode(), "application/json",
                           HTTPStatus.NOT_FOUND)
            except RuntimeError as exc:
                self._send(json.dumps({"error": str(exc)}).encode(), "application/json",
                           HTTPStatus.CONFLICT)
            except (ValueError, sqlite3.Error, OSError) as exc:
                self._send(json.dumps({"error": str(exc)}).encode(), "application/json",
                           HTTPStatus.BAD_REQUEST)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description="TrackCam dashboard (local web page).")
    ap.add_argument("--scene", default="scenes", help="The --scene directory of the cameras.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="Address to listen on (default: this computer only).")
    args = ap.parse_args(argv)
    dash = Dashboard(args.scene)
    if not dash.root.exists():
        print(f"No scene directory at {dash.root}")
        sys.exit(1)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dash))
    print(f"TrackCam dashboard: http://{args.host}:{args.port}  (scene dir: {dash.root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
