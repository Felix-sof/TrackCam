"""
On-screen layer for scene-anomaly mode, drawn on top of the tracker's
annotated frame:

  - people with a rising or open alarm get a red/amber frame and the
    event's short label ("WRONG WAY", "LOITER 2m10s")
  - a status bar: learning progress or WATCHING, active view, people in view
  - the last few events, newest first
  - optionally ('m' key) the learned "normal map": where people usually
    are (heat) and which way they usually go (arrows) -- the most direct
    way to see what the camera has actually learned

English-only labels: cv2's Hershey fonts can't draw non-ASCII text.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_RED = (40, 40, 235)
_AMBER = (0, 170, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(frame, text, org, color, scale=0.5, bg=(15, 15, 15)):
    (tw, th), _ = cv2.getTextSize(text, _FONT, scale, 1)
    x, y = org
    x = max(0, min(frame.shape[1] - tw - 8, x))
    y = max(th + 6, y)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 8, y + 4), bg, -1)
    cv2.putText(frame, text, (x + 4, y), _FONT, scale, color, 1, cv2.LINE_AA)


def draw_normal_map(frame, model, alpha: float = 0.45) -> None:
    occ, dominant, coherence, n_moving = model.normal_map()
    if occ.max() <= 0:
        return
    H, W = frame.shape[:2]
    heat = np.log1p(occ)
    heat = (255 * heat / heat.max()).astype(np.uint8)
    heat_big = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap(heat_big, cv2.COLORMAP_TURBO)
    mask = heat_big > 20
    blended = cv2.addWeighted(colored, alpha, frame, 1 - alpha, 0)
    frame[mask] = blended[mask]

    gh, gw = occ.shape
    cw, ch = W / gw, H / gh
    min_n = max(8.0, float(np.percentile(n_moving[n_moving > 0], 40))) if (n_moving > 0).any() else 8.0
    for r in range(gh):
        for c in range(gw):
            if n_moving[r, c] < min_n or coherence[r, c] < 0.45 or math.isnan(dominant[r, c]):
                continue
            cx, cy = (c + 0.5) * cw, (r + 0.5) * ch
            length = 0.45 * min(cw, ch) * (0.5 + coherence[r, c])
            ex, ey = cx + length * math.cos(dominant[r, c]), cy + length * math.sin(dominant[r, c])
            cv2.arrowedLine(frame, (int(cx), int(cy)), (int(ex), int(ey)), (255, 255, 255), 1,
                            cv2.LINE_AA, tipLength=0.4)


def draw_scene_overlay(frame, monitor, statuses: list[dict], people_in_view: int,
                       show_map: bool = False) -> None:
    model = monitor.model
    if show_map and model is not None:
        draw_normal_map(frame, model)

    alerts = monitor.track_alerts()
    for st in statuses:
        box = st.get("box")
        if box is None or st["id"] not in alerts:
            continue
        level, labels = alerts[st["id"]]
        color = _RED if labels else _AMBER
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 2 if labels else 1, cv2.LINE_AA)
        if labels:
            _label(frame, " | ".join(labels), (x1, y2 + 18), color)

    H, W = frame.shape[:2]
    if monitor.paused_reason:
        state = f"PAUSED ({monitor.paused_reason.upper()})"
    elif monitor.ready:
        state = "WATCHING"
    else:
        state = f"LEARNING {monitor.learning_progress * 100:.0f}%"
    status = f"SCENE {state}  |  VIEW {monitor.view_id}  |  {people_in_view} IN VIEW"
    scene_labels = [e.short for e in monitor.scene.events.values()]
    if scene_labels:
        status += "  |  " + "  ".join(scene_labels)
    _label(frame, status, (10, H - 12), _RED if scene_labels else (230, 230, 230), scale=0.5)

    recent = list(monitor.recent_events)[-4:][::-1]
    y = H - 40
    for ev in recent:
        when = ev.start_wall.strftime("%H:%M:%S") if ev.start_wall else f"t={ev.start_t:.0f}s"
        who = f" T{ev.target_id:02d}" if ev.target_id is not None else ""
        text = f"{when}  {ev.short}{who}"
        (tw, _), _ = cv2.getTextSize(text, _FONT, 0.45, 1)
        _label(frame, text, (W - tw - 18, y), _RED if ev.active else (190, 190, 190), scale=0.45)
        y -= 22
