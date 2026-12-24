"""
Scene memory: a local SQLite file holding what each camera has seen --
one row per person track (where they entered/left, how they moved, a
1 Hz downsampled path), one row per anomaly event (what, when, why, a
snapshot), and a periodic people-count series.

This is the structured "memory" that questions about past footage are
answered from: "how many people crossed the square between 18:00 and
19:00?", "show me everyone who stopped near the door for over a minute".
No faces, embeddings or crops of uninvolved people are stored -- tracks are
anonymous ground-plane paths in normalized frame coordinates.

Writes never block the camera. Rows are queued in memory and a background
thread writes them every `commit_every_s` seconds in ONE short transaction
(milliseconds). The earlier design kept a write transaction open for the
whole batch window: with three cameras on one file each held the lock for
up to 5 s while the others waited inside their frame loop -- measured, 73 s
of a 126 s run spent waiting, a pipeline able to do 20 frames/s ran at 2.

Several cameras may share one file (one process each). A flush that finds
the file locked keeps its rows and tries again on the next round; rows are
only dropped (with a warning) if the queue grows past `max_pending` --
losing a memory row must never stop a camera. With commit_every_s=0 every
write is flushed at once, on the caller's thread (tests).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, source TEXT,
    started_wall TEXT, ended_wall TEXT
);
CREATE TABLE IF NOT EXISTS tracks (
    uid TEXT PRIMARY KEY, session_id TEXT NOT NULL, camera_id TEXT NOT NULL,
    view_id INTEGER, target_id INTEGER,
    start_t REAL, end_t REAL, start_wall TEXT, end_wall TEXT, duration_s REAL,
    n_samples INTEGER, path_len_h REAL, mean_speed_hs REAL, max_speed_hs REAL,
    entry_u REAL, entry_v REAL, exit_u REAL, exit_v REAL, max_dwell_s REAL,
    anomalous INTEGER NOT NULL DEFAULT 0, path_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, camera_id TEXT NOT NULL,
    view_id INTEGER, kind TEXT NOT NULL, track_uid TEXT,
    start_t REAL, end_t REAL, start_wall TEXT, end_wall TEXT,
    peak_score REAL, reason TEXT, box_json TEXT, snapshot_path TEXT, snapshot_box_json TEXT
);
CREATE TABLE IF NOT EXISTS occupancy (
    session_id TEXT NOT NULL, camera_id TEXT NOT NULL, view_id INTEGER,
    t REAL, wall TEXT, count INTEGER
);
CREATE TABLE IF NOT EXISTS reviews (
    event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, camera_id TEXT NOT NULL,
    kind TEXT, model TEXT, concern TEXT, what_is_happening TEXT, why TEXT,
    suggested_action TEXT, reviewed_wall TEXT, latency_s REAL, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_tracks_cam_time ON tracks(camera_id, start_wall);
CREATE INDEX IF NOT EXISTS idx_events_cam_time ON events(camera_id, start_wall);
CREATE INDEX IF NOT EXISTS idx_occ_cam_time ON occupancy(camera_id, wall);
"""


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") if dt is not None else None


class MemoryStore:
    def __init__(self, path: str | Path, camera_id: str, source: str | None = None,
                 commit_every_s: float = 5.0, busy_timeout_s: float = 30.0,
                 max_pending: int = 50000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        self.session_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + f"{int(time.time() * 1000) % 1000:03d}"
        self.dropped_writes = 0          # rows lost for good (queue overflow)
        self.failed_flushes = 0          # flushes that found the file locked (rows kept)
        self._commit_every_s = commit_every_s
        self._max_pending = max_pending
        self._pending: list[tuple[str, tuple]] = []
        self._qlock = threading.Lock()   # guards _pending
        self._dblock = threading.Lock()  # guards the connection
        self._conn = sqlite3.connect(str(self.path), timeout=busy_timeout_s,
                                     isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.execute(
            "INSERT INTO sessions (id, camera_id, source, started_wall) VALUES (?, ?, ?, ?)",
            (self.session_id, camera_id, source, _iso(datetime.now())))
        self._stop = threading.Event()
        self._thread = None
        if commit_every_s > 0:
            self._thread = threading.Thread(target=self._writer, name="MemoryStore", daemon=True)
            self._thread.start()

    # -- writes ----------------------------------------------------------
    def add_track(self, row: dict) -> None:
        row = dict(row)
        row.setdefault("session_id", self.session_id)
        row.setdefault("camera_id", self.camera_id)
        if "path" in row:
            row["path_json"] = json.dumps(row.pop("path"), separators=(",", ":"))
        for k in ("start_wall", "end_wall"):
            if isinstance(row.get(k), datetime):
                row[k] = _iso(row[k])
        cols = ", ".join(row)
        self._write(f"INSERT OR REPLACE INTO tracks ({cols}) VALUES "
                    f"({', '.join('?' * len(row))})", tuple(row.values()))

    def upsert_event(self, event) -> None:
        d = event.to_dict()
        self._write(
            "INSERT OR REPLACE INTO events (id, session_id, camera_id, view_id, kind, track_uid,"
            " start_t, end_t, start_wall, end_wall, peak_score, reason, box_json, snapshot_path,"
            " snapshot_box_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d["id"], self.session_id, self.camera_id, d["view_id"], d["kind"], d["track_uid"],
             d["start_t"], d["end_t"], d["start_wall"], d["end_wall"], d["peak_score"],
             d["reason"], json.dumps(d["box"]) if d["box"] is not None else None,
             d["snapshot_path"],
             json.dumps(d["snapshot_box"]) if d.get("snapshot_box") is not None else None))

    def add_occupancy(self, view_id: int, t: float, wall: datetime | None, count: int) -> None:
        self._write(
            "INSERT INTO occupancy (session_id, camera_id, view_id, t, wall, count) VALUES (?, ?, ?, ?, ?, ?)",
            (self.session_id, self.camera_id, view_id, t, _iso(wall), int(count)))

    def _migrate(self) -> None:
        """Columns added after a memory file was first created."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(events)")}
        if "snapshot_box_json" not in cols:
            try:
                self._conn.execute("ALTER TABLE events ADD COLUMN snapshot_box_json TEXT")
                self._conn.commit()
            except sqlite3.OperationalError as exc:   # another camera added it first
                if "duplicate column" not in str(exc):
                    raise

    def add_review(self, review) -> None:
        """A vision-language model's second opinion on an event (see
        src/vlm_review.py); joins `events` on event_id."""
        self._write(
            "INSERT OR REPLACE INTO reviews (event_id, session_id, camera_id, kind, model, concern,"
            " what_is_happening, why, suggested_action, reviewed_wall, latency_s, error)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (review.event_id, self.session_id, self.camera_id, review.kind, review.model,
             review.concern, review.what_is_happening, review.why, review.suggested_action,
             review.reviewed_wall, review.latency_s, review.error))

    def _write(self, sql: str, params: tuple) -> None:
        with self._qlock:
            self._pending.append((sql, params))
            over = len(self._pending) - self._max_pending
            if over > 0:
                del self._pending[:over]
                self.dropped_writes += over
                print(f"[memory] database unavailable, {self.dropped_writes} row(s) dropped so far")
        if self._thread is None:
            self.flush()

    def _writer(self) -> None:
        while not self._stop.wait(self._commit_every_s):
            self.flush()

    def flush(self) -> bool:
        """Write everything queued, in one transaction. False if the file
        was locked (the rows stay queued for the next try)."""
        with self._dblock:
            with self._qlock:
                batch, self._pending = self._pending, []
            if not batch or self._conn is None:
                return True
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                for sql, params in batch:
                    self._conn.execute(sql, params)
                self._conn.execute("COMMIT")
                return True
            except sqlite3.OperationalError as exc:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.OperationalError:
                    pass
                with self._qlock:
                    self._pending[:0] = batch          # keep order: older rows first
                self.failed_flushes += 1
                if self.failed_flushes == 1 or self.failed_flushes % 50 == 0:
                    print(f"[memory] write delayed ({exc}); will retry ({self.failed_flushes} so far)")
                return False

    # -- reads -----------------------------------------------------------
    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        self.flush()
        with self._dblock:
            cur = self._conn.execute(sql, params)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        if self._conn is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        self._write("UPDATE sessions SET ended_wall = ? WHERE id = ?",
                    (_iso(datetime.now()), self.session_id))
        for _ in range(3):
            if self.flush():
                break
        with self._qlock:
            lost = len(self._pending)
        if lost:
            print(f"[memory] {lost} row(s) could not be written before closing")
        with self._dblock:
            self._conn.close()
            self._conn = None
