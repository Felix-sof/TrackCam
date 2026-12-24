"""User control of a running scene camera, shared by the camera and the dashboard.

The dashboard writes `<scene>/<camera>/control.json`; the camera process
re-reads it whenever it changes (checked every couple of seconds) and applies
it without restarting. Everything here is validated and clamped, so a
hand-edited or half-written file can never crash a camera -- it falls back to
the defaults.

    {
      "version": 7,                    # bumped on every write
      "paused": false,                 # raise no alarms (learning goes on)
      "kinds": {"loitering": true, ...},
      "loiter_min_s": 60,
      "zones": [
        {"id": "z1", "name": "Back door", "type": "restricted",
         "points": [[0.61, 0.52], ...],     # polygon, 0..1 of the frame
         "hours": "22:00-06:00",            # only then (empty: always)
         "min_s": 2},                       # inside this long -> alarm
        {"id": "z2", "name": "Pub terrace", "type": "ignore",
         "points": [...], "kinds": ["loitering"]}   # empty kinds: all
      ],
      "vlm": {"enabled": true, "context": "A pub street in Dublin; ..."},
      "command": {"name": "stop", "id": "..."}      # or null
    }
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

ZONE_KIND = "zone_intrusion"
ALL_KINDS = ("loitering", "unusual_speed", "wrong_way", "rare_zone", "crowd", "odd_hour",
             "group_rush", ZONE_KIND)
ZONE_TYPES = ("ignore", "restricted")
_HOURS = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*-\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")
MAX_ZONES = 40
MAX_POINTS = 64


def default_control() -> dict:
    return {"version": 0, "paused": False, "kinds": {k: True for k in ALL_KINDS},
            "loiter_min_s": 60.0, "zones": [], "vlm": {"enabled": True, "context": ""},
            "command": None}


def _clean_zone(z) -> dict | None:
    if not isinstance(z, dict):
        return None
    ztype = z.get("type")
    if ztype not in ZONE_TYPES:
        return None
    pts = []
    for p in (z.get("points") or [])[:MAX_POINTS]:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            return None
        pts.append([min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)])
    if len(pts) < 3:
        return None
    out = {"id": str(z.get("id") or uuid.uuid4().hex[:8])[:40],
           "name": str(z.get("name") or "")[:60], "type": ztype, "points": pts}
    if ztype == "ignore":
        out["kinds"] = [k for k in (z.get("kinds") or []) if k in ALL_KINDS and k != ZONE_KIND]
    else:
        hours = str(z.get("hours") or "").strip()
        out["hours"] = hours if _HOURS.match(hours) else ""
        try:
            out["min_s"] = min(max(float(z.get("min_s", 2.0)), 0.0), 600.0)
        except (TypeError, ValueError):
            out["min_s"] = 2.0
    if z.get("auto"):
        out["auto"] = True
    return out


def clean_control(data) -> dict:
    """Any JSON-ish input -> a complete, valid control dict."""
    c = default_control()
    if not isinstance(data, dict):
        return c
    try:
        c["version"] = int(data.get("version", 0))
    except (TypeError, ValueError):
        pass
    c["paused"] = bool(data.get("paused", False))
    kinds = data.get("kinds")
    if isinstance(kinds, dict):
        for k in ALL_KINDS:
            if k in kinds:
                c["kinds"][k] = bool(kinds[k])
    try:
        c["loiter_min_s"] = min(max(float(data.get("loiter_min_s", 60.0)), 20.0), 3600.0)
    except (TypeError, ValueError):
        pass
    zones = [_clean_zone(z) for z in (data.get("zones") or [])[:MAX_ZONES]]
    c["zones"] = [z for z in zones if z is not None]
    vlm = data.get("vlm")
    if isinstance(vlm, dict):
        c["vlm"]["enabled"] = bool(vlm.get("enabled", True))
        c["vlm"]["context"] = str(vlm.get("context") or "")[:600]
    cmd = data.get("command")
    if isinstance(cmd, dict) and cmd.get("name") in ("stop",):
        c["command"] = {"name": cmd["name"], "id": str(cmd.get("id") or "")[:40]}
    return c


def control_path(scene_dir, camera_id: str) -> Path:
    return Path(scene_dir) / camera_id / "control.json"


def read_control(path) -> dict:
    try:
        return clean_control(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return default_control()


def write_control(path, control: dict) -> dict:
    """Validate, bump the version and replace the file atomically."""
    path = Path(path)
    c = clean_control(control)
    c["version"] = read_control(path)["version"] + 1 if path.exists() else max(c["version"], 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    for attempt in range(5):                  # Windows: the camera may be reading it
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)
    return c


class ControlWatcher:
    """Re-reads control.json when it changes (by mtime), at most every
    `interval_s`. `poll()` returns the new control or None."""

    def __init__(self, path, interval_s: float = 2.0, clock=time.monotonic):
        self.path = Path(path)
        self.interval_s = interval_s
        self._clock = clock
        self._next = -1e18
        self._mtime = None
        self.control = default_control()

    def poll(self) -> dict | None:
        now = self._clock()
        if now < self._next:
            return None
        self._next = now + self.interval_s
        try:
            st = self.path.stat()
        except OSError:
            return None
        # mtime alone can repeat for two quick writes (coarse file clocks);
        # every atomic write is a new file, so its id changes too.
        key = (st.st_mtime_ns, st.st_size, st.st_ino)
        if key == self._mtime:
            return None
        self._mtime = key
        self.control = read_control(self.path)
        return self.control


# ----------------------------------------------------------------------
def point_in_polygon(x: float, y: float, pts) -> bool:
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def hours_active(hours: str, wall: datetime | None) -> bool:
    """"22:00-06:00" (may wrap midnight); empty = always. Without a clock
    (a video file with no start time) a timed zone counts as active."""
    m = _HOURS.match(hours or "")
    if not m or wall is None:
        return True
    start = int(m.group(1)) * 60 + int(m.group(2))
    end = int(m.group(3)) * 60 + int(m.group(4))
    now = wall.hour * 60 + wall.minute
    if start == end:
        return True
    return start <= now < end if start < end else (now >= start or now < end)


def zone_around(u: float, v: float, radius_u: float, radius_v: float, n: int = 10) -> list:
    """A small polygon (n-gon) around a point, for "treat this spot as normal"."""
    import math
    return [[min(max(u + radius_u * math.cos(2 * math.pi * i / n), 0.0), 1.0),
             min(max(v + radius_v * math.sin(2 * math.pi * i / n), 0.0), 1.0)] for i in range(n)]
