"""
Video sources for long-running live input.

resolve_source(): turns what a person pastes into something OpenCV can
open. Local files, RTSP and direct media URLs (.m3u8, .mp4, MJPEG) pass
through; a web PAGE (YouTube live, Twitch, many public webcam sites) is
resolved to its underlying stream URL with yt-dlp, if installed.

LiveStream: reads a live source on a background thread and always hands
out the NEWEST frame. Without this, a pipeline slower than the stream
falls further and further behind (OpenCV/FFmpeg buffer every frame), and
an HLS source eventually errors out once the segments it still wants have
expired on the server. Also reconnects -- re-resolving the page, because
resolved YouTube stream URLs expire after a few hours -- with backoff, so an
overnight learning run survives network hiccups.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

import cv2

_DIRECT_SUFFIXES = (".m3u8", ".mp4", ".mjpg", ".mjpeg", ".cgi", ".ts", ".flv", ".mkv", ".webm")


def is_live_url(source: str) -> bool:
    return isinstance(source, str) and urlparse(source).scheme in (
        "rtsp", "rtsps", "rtmp", "http", "https", "udp", "tcp", "srt")


def resolve_source(source: str, max_height: int = 1080) -> str:
    """Returns a URL/path cv2.VideoCapture can open."""
    if not is_live_url(source) or Path(source).exists():
        return source
    parsed = urlparse(source)
    if parsed.scheme not in ("http", "https") or parsed.path.lower().endswith(_DIRECT_SUFFIXES):
        return source
    try:
        import yt_dlp
    except ImportError:
        print("[stream] yt-dlp not installed; opening the URL as-is "
              "(pip install yt-dlp to open YouTube/webcam pages).")
        return source
    opts = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        # Prefer a single muxed or video-only stream not taller than max_height.
        "format": f"best[height<={max_height}][vcodec!=none]/bestvideo[height<={max_height}]/best",
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(source, download=False)
    except Exception as exc:   # page isn't a supported video page -> try it directly
        print(f"[stream] yt-dlp could not resolve the page ({exc.__class__.__name__}); "
              "opening the URL as-is.")
        return source
    if info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]
    url = info.get("url")
    if not url:
        formats = [f for f in info.get("formats", []) if f.get("url") and f.get("vcodec") != "none"]
        if formats:
            url = formats[-1]["url"]
    if not url:
        return source
    title = info.get("title") or ""
    print(f"[stream] resolved '{title[:60]}' ({info.get('height') or '?'}p"
          f"{', live' if info.get('is_live') else ''})")
    return url


class LiveStream:
    """cv2.VideoCapture-like reader for live sources.

    Live HLS (YouTube, most webcams) doesn't arrive as a steady 30 fps: the
    player fetches multi-second segments, and FFmpeg decodes each one in a
    burst. A "just give me the newest frame" reader therefore takes ~one
    frame per burst and then idles until the next segment -- measured on a
    1080p YouTube stream: 1.1 frames/s reached a pipeline able to do 6.6.

    Instead, the decoder thread keeps frames spaced evenly in STREAM time
    (`keep_interval_s`, adapted to how fast the consumer actually reads),
    and read() hands them out oldest-first. Each frame carries its stream
    timestamp (`last_pts_s`): speeds must be measured in stream time, not in
    when-we-got-around-to-processing-it time, which bursts would compress.
    If the consumer falls more than `max_latency_s` behind, the backlog is
    skipped (better a gap than an ever-growing delay)."""

    def __init__(self, source: str, max_height: int = 1080, reconnect: bool = True,
                 max_backoff_s: float = 60.0, max_fps: float = 15.0, max_latency_s: float = 6.0,
                 max_buffered: int = 48):
        self.source = source
        self.max_height = max_height
        self.reconnect = reconnect
        self.max_backoff_s = max_backoff_s
        self.max_fps = max_fps
        self.max_latency_s = max_latency_s
        self._lock = threading.Condition()
        self._buffer: deque = deque(maxlen=max_buffered)   # (pts_s, frame)
        self._stopped = False
        self._failed = False
        self.keep_interval_s = 1.0 / max_fps
        self._read_interval_ema = None
        self._last_read_wall = None
        self.last_pts_s = None
        self.frames_decoded = 0
        self.frames_skipped_for_latency = 0
        self.reconnects = 0
        self.fps = None
        self._cap = self._open()
        if self._cap is None:
            self._failed = True
            return
        self._thread = threading.Thread(target=self._run, name="LiveStream", daemon=True)
        self._thread.start()

    def _open(self):
        url = resolve_source(self.source, self.max_height)
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 < fps < 121 else self.fps
        return cap

    def isOpened(self) -> bool:
        return not self._failed

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps or 0.0
        return 0.0

    def _run(self):
        backoff = 2.0
        cap = self._cap
        pts_offset = 0.0      # keeps stream time monotonic across reconnects
        last_raw = None
        last_out = None
        last_kept = None
        n_since_open = 0
        while not self._stopped:
            ok, frame = cap.read() if cap is not None else (False, None)
            if ok:
                backoff = 2.0
                self.frames_decoded += 1
                n_since_open += 1
                raw = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not raw or raw <= 0 or (last_raw is not None and raw <= last_raw):
                    # No usable container timestamp: fall back to frame count.
                    raw = (last_raw or 0.0) + 1.0 / (self.fps or 30.0)
                if last_out is not None and raw + pts_offset <= last_out:
                    pts_offset = last_out - raw + 1.0 / (self.fps or 30.0)
                last_raw = raw
                pts = raw + pts_offset
                last_out = pts
                if last_kept is None or pts - last_kept >= self.keep_interval_s:
                    last_kept = pts
                    with self._lock:
                        self._buffer.append((pts, frame))
                        self._lock.notify_all()
                continue
            if cap is not None:
                cap.release()
                cap = None
            if not self.reconnect:
                break
            print(f"[stream] lost the stream; reconnecting in {backoff:.0f}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff_s)
            cap = self._open()
            last_raw = None            # new connection: its timestamps restart
            if cap is not None:
                self.reconnects += 1
                print("[stream] reconnected.")
        if cap is not None:
            cap.release()
        with self._lock:
            self._failed = True
            self._lock.notify_all()

    def read(self, timeout_s: float = 30.0):
        """(ok, frame): the next frame in stream order. Waits up to
        timeout_s for one; (False, None) if none arrived / the stream is gone."""
        now = time.monotonic()
        if self._last_read_wall is not None:
            # Time since the previous read RETURNED = the consumer's processing
            # time per frame (waiting inside read() is deliberately excluded --
            # counting it would let the rate settle at any value, however slow).
            dt = now - self._last_read_wall
            self._read_interval_ema = dt if self._read_interval_ema is None else (
                0.8 * self._read_interval_ema + 0.2 * dt)
            # Keep frames slightly LESS often than the consumer can take them,
            # so the backlog stays near empty instead of creeping up to the
            # latency limit and being cut.
            self.keep_interval_s = min(2.0, max(1.0 / self.max_fps, 1.05 * self._read_interval_ema))
        deadline = now + timeout_s
        with self._lock:
            while not self._buffer and not self._failed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None
                self._lock.wait(remaining)
            if not self._buffer:
                return False, None
            newest = self._buffer[-1][0]
            while len(self._buffer) > 1 and newest - self._buffer[0][0] > self.max_latency_s:
                self._buffer.popleft()
                self.frames_skipped_for_latency += 1
            pts, frame = self._buffer.popleft()
        self.last_pts_s = pts
        self._last_read_wall = time.monotonic()
        return True, frame

    def release(self):
        self._stopped = True
