"""LiveStream on a local file (no network): frames come out in stream order,
with monotonic stream timestamps spaced to what the consumer can handle."""

import time

import cv2
import numpy as np

from src.stream_source import LiveStream, is_live_url, resolve_source


def _write_clip(path, n=90, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(n):
        img = np.zeros((120, 160, 3), np.uint8)
        cv2.putText(img, str(i), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        w.write(img)
    w.release()


def test_local_paths_are_not_resolved(tmp_path):
    clip = tmp_path / "c.mp4"
    _write_clip(clip, n=5)
    assert not is_live_url(str(clip))
    assert resolve_source(str(clip)) == str(clip)
    assert resolve_source("rtsp://10.0.0.5/stream") == "rtsp://10.0.0.5/stream"


def test_frames_are_ordered_and_spaced_for_a_slow_consumer(tmp_path):
    clip = tmp_path / "c.mp4"
    _write_clip(clip)
    stream = LiveStream(str(clip), reconnect=False, max_fps=15, max_latency_s=60)
    pts = []
    while True:
        ok, frame = stream.read(timeout_s=5)
        if not ok:
            break
        assert frame.shape == (120, 160, 3)
        pts.append(stream.last_pts_s)
        time.sleep(0.03)                       # ~33 ms of "processing" per frame
    stream.release()
    assert len(pts) >= 10
    gaps = np.diff(pts)
    assert (gaps > 0).all()                    # stream order, monotonic time
    assert gaps.min() >= 1 / 15 - 1e-3         # never denser than max_fps
    assert pts[-1] <= 3.0 + 1e-3               # timestamps are stream time (90 frames @ 30 fps)
