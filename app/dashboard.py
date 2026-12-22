"""TrackCam dashboard: a local web page for the scene cameras.

    python app/dashboard.py --scene scenes            # then open http://127.0.0.1:8765

Shows, for every camera under the scene directory:
- what the camera sees now (the annotated frame app/main.py writes every 2 s),
- its alarms, newest first: snapshot, the statistical reason and -- with
  `--vlm` -- the vision-language model's verdict (none / low / medium / high),
  filterable by camera, concern and kind; the page refreshes itself.

Read-only: it opens memory.sqlite in read-only mode and never changes
anything, so it can run next to the cameras. It listens on 127.0.0.1 only --
the snapshots show real people; don't expose it to a network without access
control. Needs only the standard library and OpenCV (for the zoomed
thumbnails).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sqlite3
import sys
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

CONCERNS = ("high", "medium", "low", "none")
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
    def __init__(self, scene_dir: str | Path, thumb_cache: int = 400):
        self.root = Path(scene_dir).resolve()
        self.db_path = self.root / "memory.sqlite"
        self._thumbs: OrderedDict = OrderedDict()
        self._thumb_cache = thumb_cache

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
            out.append({"camera_id": name, "status": status,
                        "has_live": (self.root / name / "live.jpg").exists(),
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
        return {"events": [dict(r) for r in rows], "total": total,
                "by_concern": by_concern, "kinds": kinds}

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
    page = (Path(__file__).with_name("dashboard.html")).read_bytes()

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
                    self._send(page, "text/html; charset=utf-8")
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
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (ValueError, sqlite3.Error) as exc:
                self._send(f"error: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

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
