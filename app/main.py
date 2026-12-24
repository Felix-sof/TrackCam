"""
Live/offline prototype entry point -- supports tracking MULTIPLE targets
at once.

Usage (webcam, live):
    python app/main.py --reference path/to/photo.jpg

Usage (recorded footage, e.g. drone video you downloaded):
    python app/main.py --video path/to/drone_footage.mp4 --reference path/to/photo.jpg

Several reference photos of the SAME person (front/back/side) -- the first
creates the target, the rest are added as extra gallery angles. Repeat
--reference for additional people:
    python app/main.py --video clip.mp4 --reference p1_front.jpg p1_back.jpg --reference p2.jpg

Batch / server processing (no window), saving the annotated video and a
per-frame track log plus per-target summary:
    python app/main.py --video clip.mp4 --headless --output out/clip.mp4 --export out/tracks.csv

Controls while running:
    n  -> add a NEW target from the current frame (the largest person in
          view). Refused if they already match an existing target's
          gallery closely -- that's what stops the same physical person
          being double-counted as two different targets.
    a  -> add the current frame as an ADDITIONAL angle for the
          MOST RECENTLY added/selected target (e.g. their back view after
          they turn around), without creating a new identity.
    1-9 -> select which target number 'a' applies to (defaults to the most
          recently added one).
    TAB -> cycle the selection through all current targets (also reaches
          IDs above 9).
    x  -> remove the currently selected target.
    p  -> pause / resume (video files only)
    s  -> save a snapshot of the current annotated frame (SNAPSHOT_DIR)
    r  -> start / stop recording the annotated view to recordings/
    h  -> toggle the on-screen control panel (all shortcuts + live status:
          active target count, paused state, FPS, recording, motion comp/
          tiling/distance estimation on/off)
    q  -> quit

--video accepts anything OpenCV's VideoCapture understands: a local file
path (.mp4, .avi, .mov, ...) or an RTSP/HTTP stream URL -- and also a web
page with a live video on it (YouTube live, many public webcam sites),
which is resolved to its stream with yt-dlp. Live sources are read on a
background thread that always hands over the newest frame and reconnects
on its own.

Scene mode (fixed security camera) -- learn what is normal for this view,
then flag and explain what isn't (see src/anomaly.py):
    python app/main.py --video "https://www.youtube.com/watch?v=..." --scene scenes --camera-id square
    python app/main.py --video clip.mp4 --scene scenes --start-time 2026-12-21T08:00 --headless
    m  -> toggle the learned "normal map" (where people usually are, which way they go)
"""

import argparse
import hashlib
import re
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    CAMERA_INDEX,
    ENABLE_DISTANCE_ESTIMATION,
    ENABLE_TILED_DETECTION,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    PROCESS_MAX_SIDE,
    ROTATE_FRAME,
    SNAPSHOT_DIR,
    VIDEO_PROCESS_EVERY_N_FRAMES,
)
from src import db
from src.config_validation import validate_config, ConfigError
from src.control_panel import ControlPanel
from src.pipeline import DronePersonTrackingPipeline
from src.recorder import TrackExporter, VideoRecorder
from src.stream_source import LiveStream, is_live_url

_ROTATE_CODES = {
    "90_CW": cv2.ROTATE_90_CLOCKWISE,
    "90_CCW": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}
_KEY_TAB = 9
SCENE_DEFAULT_DETECTOR = "yolov8s.pt"   # COCO; ultralytics downloads it on first use
# Detections this weak (below config.YOLO_CONF_THRESHOLD) only continue existing
# tracks. Measured on a live street camera: 88% -> 94% of detected people
# covered by a track, with no increase in identity jumps.
SCENE_WEAK_DETECTION_CONF = 0.1


def _apply_rotation(frame):
    if ROTATE_FRAME is None:
        return frame
    code = _ROTATE_CODES.get(ROTATE_FRAME)
    return cv2.rotate(frame, code) if code is not None else frame


def _limit_size(frame):
    """Downscale frames whose longer side exceeds PROCESS_MAX_SIDE."""
    if not PROCESS_MAX_SIDE:
        return frame
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= PROCESS_MAX_SIDE:
        return frame
    s = PROCESS_MAX_SIDE / longest
    return cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


_WINDOW_NAME = "TrackCam"
_MAX_WINDOW_HEIGHT = 850   # keep tall/vertical videos (e.g. Shorts, 9:16) from
                           # opening a window taller than the screen -- if the
                           # title bar ends up off-screen, the window can never
                           # get keyboard focus and keys silently do nothing.


def _setup_window(frame_shape):
    """Creates a resizable window sized to fit on-screen and positions it
    near the top-left corner, so its title bar is always reachable to click
    (giving it keyboard focus) regardless of the source video's aspect
    ratio."""
    h, w = frame_shape[:2]
    cv2.namedWindow(_WINDOW_NAME, cv2.WINDOW_NORMAL)
    if h > _MAX_WINDOW_HEIGHT:
        scale = _MAX_WINDOW_HEIGHT / h
        cv2.resizeWindow(_WINDOW_NAME, int(w * scale), int(h * scale))
    else:
        cv2.resizeWindow(_WINDOW_NAME, w, h)
    cv2.moveWindow(_WINDOW_NAME, 50, 50)


def _parse_args():
    parser = argparse.ArgumentParser(description="TrackCam: scene-normality camera and person tracker")
    parser.add_argument("--reference", type=str, nargs="+", action="append", default=None,
                        metavar="IMAGE",
                        help="Reference photo(s) of ONE person to track. Extra photos after the "
                             "first are added as additional angles of the same person. Repeat "
                             "--reference to add more people.")
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a video file or stream URL (e.g. RTSP). "
                             "If omitted, falls back to the live webcam.")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help=f"Webcam index when --video is not given (default {CAMERA_INDEX}).")
    parser.add_argument("--loop", action="store_true",
                        help="When using --video, restart from the beginning "
                             "when the video ends instead of quitting.")
    parser.add_argument("--output", type=str, default=None,
                        help="Record the annotated view to this video file (e.g. out/run.mp4).")
    parser.add_argument("--export", type=str, default=None,
                        help="Write a per-frame track log to this CSV file; a per-target "
                             "summary is written next to it as <name>.summary.json.")
    parser.add_argument("--headless", action="store_true",
                        help="No display window / keyboard (batch processing, servers). "
                             "Ctrl+C stops cleanly and still writes outputs.")
    parser.add_argument("--process-every", type=int, default=None, metavar="N",
                        help="Override VIDEO_PROCESS_EVERY_N_FRAMES (0 = analyze every frame).")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop after this many source frames (quick tests).")
    parser.add_argument("--detector", type=str, default=None, metavar="WEIGHTS",
                        help="YOLO weights to use instead of config.YOLO_MODEL (scene mode "
                             f"default: {SCENE_DEFAULT_DETECTOR}, a ground-level COCO model).")
    parser.add_argument("--tiling", choices=["on", "off"], default=None,
                        help="Override ENABLE_TILED_DETECTION (on helps with tiny, distant people).")
    parser.add_argument("--max-targets", type=int, default=None,
                        help="Override MAX_CONCURRENT_TARGETS.")

    scene = parser.add_argument_group("scene mode (fixed security camera)")
    scene.add_argument("--scene", type=str, default=None, metavar="DIR",
                       help="Learn this camera's normal activity and flag anomalies. Learned "
                            "models, the event/track memory (memory.sqlite) and event snapshots "
                            "are kept under DIR, so learning resumes across runs.")
    scene.add_argument("--camera-id", type=str, default=None,
                       help="Name for this camera inside --scene (default: derived from the source).")
    scene.add_argument("--warmup", type=float, default=None, metavar="SAMPLES",
                       help="Person-samples to learn before judging (default 20000).")
    scene.add_argument("--warmup-minutes", type=float, default=None,
                       help="Minimum minutes of watching before judging (default 10).")
    scene.add_argument("--start-time", type=str, default=None, metavar="ISO",
                       help="Wall-clock time of a video FILE's first frame (e.g. 2026-12-21T08:00), "
                            "enabling time-of-day learning. Live sources use the real clock.")
    scene.add_argument("--timezone", type=str, default=None, metavar="TZ",
                       help="The CAMERA's time zone (e.g. Europe/London), so time-of-day patterns "
                            "follow local life there, not this computer's clock.")
    scene.add_argument("--moving-camera", action="store_true",
                       help="Keep camera-motion compensation on in scene mode (default: off, "
                            "since a security camera is fixed).")

    vlm = parser.add_argument_group("alarm review by a vision-language model (scene mode)")
    vlm.add_argument("--vlm", choices=["gemini"], default=None,
                     help="Show each alarm's picture to a vision-language model and record its "
                          "second opinion (what is happening, concern none/low/medium/high). "
                          "gemini: needs `pip install google-genai` and GEMINI_API_KEY set. "
                          "Images leave this machine; on Google's free tier they may be used "
                          "to improve Google's products and read by human reviewers.")
    vlm.add_argument("--vlm-model", type=str, default="gemini-3.5-flash-lite",
                     help="Model to ask (default: gemini-3.5-flash-lite).")
    vlm.add_argument("--vlm-language", type=str, default="English",
                     help="Language of the model's answers (e.g. Turkish).")
    vlm.add_argument("--vlm-image", choices=["context", "full"], default="context",
                     help="context (default): only a crop around the flagged person; "
                          "full: the whole frame.")
    vlm.add_argument("--vlm-interval", type=float, default=6.0, metavar="S",
                     help="At most one request every S seconds (default 6, i.e. 10/minute).")
    vlm.add_argument("--vlm-max-per-day", type=int, default=200,
                     help="Stop asking after this many requests a day (default 200).")
    return parser.parse_args()


def _camera_id_for(source) -> str:
    if isinstance(source, int):
        return f"webcam{source}"
    if Path(source).exists():
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(source).stem)[:48]
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    host = re.sub(r"[^A-Za-z0-9]+", "_", source.split("//")[-1].split("/")[0])[:24]
    return f"{host}_{digest}"


def _build_scene_monitor(args, camera_id: str, source):
    from src.anomaly import AnomalyConfig, SceneAnomalyMonitor
    from src.memory_store import MemoryStore
    from src.scene_model import ViewManager

    root = Path(args.scene)
    cfg = AnomalyConfig()
    if args.warmup is not None:
        cfg.warmup_samples = args.warmup
    if args.warmup_minutes is not None:
        cfg.min_warmup_s = args.warmup_minutes * 60.0
    views = ViewManager(root / camera_id / "views")
    store = MemoryStore(root / "memory.sqlite", camera_id=camera_id, source=str(source))
    monitor = SceneAnomalyMonitor(views, cfg, store=store,
                                  snapshot_dir=root / camera_id / "events", camera_id=camera_id)
    known = sum(m.total_samples for m in views.views)
    print(f"[scene] camera '{camera_id}': {len(views.views)} known view(s), "
          f"{known:.0f} learned samples; memory: {store.path}")
    return monitor, store


# How often the dashboard's live picture is refreshed (a 960px JPEG: ~3 ms).
LIVE_FRAME_S = 0.2


_live_failures = 0


def _replace(tmp: Path, dst: Path) -> None:
    """os.replace, retried briefly: on Windows it fails while the dashboard
    has `dst` open for reading (a few ms, several times a second)."""
    import os
    for attempt in range(4):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.01)


def _write_live(cam_dir: Path, annotated, status: dict) -> None:
    """Latest annotated frame + status for the dashboard; replaced atomically
    so a reader never sees half a file. Failures never stop the camera: a
    frame that can't be written is simply skipped (the next one is 0.2 s away)."""
    import json
    global _live_failures
    try:
        cam_dir.mkdir(parents=True, exist_ok=True)
        img = annotated
        if img.shape[1] > 960:
            img = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            tmp = cam_dir / "live.jpg.tmp"
            tmp.write_bytes(buf.tobytes())
            _replace(tmp, cam_dir / "live.jpg")
        tmp = cam_dir / "live.json.tmp"
        tmp.write_text(json.dumps(status), encoding="utf-8")
        _replace(tmp, cam_dir / "live.json")
    except Exception as exc:
        _live_failures += 1
        if _live_failures == 1 or _live_failures % 500 == 0:
            print(f"[scene] live frame skipped ({_live_failures} so far): {exc}")


def _mark_live_stopped(cam_dir: Path) -> None:
    """Tell the dashboard this camera has stopped (its last picture stays)."""
    import json
    try:
        path = cam_dir / "live.json"
        status = json.loads(path.read_text(encoding="utf-8"))
        status.update(state="stopped", stopped=datetime.now().astimezone().isoformat(timespec="seconds"))
        tmp = cam_dir / "live.json.tmp"
        tmp.write_text(json.dumps(status), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _key_from_windows_user_env() -> None:
    """`setx GEMINI_API_KEY ...` only reaches programs started afterwards from
    a fresh shell; a camera launched by an older process (the dashboard, an
    editor) would miss it. Read it from the user's environment in the
    registry instead -- into this process only, never printed."""
    import os
    if os.name != "nt" or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, "GEMINI_API_KEY")
        if isinstance(value, str) and value.strip():
            os.environ["GEMINI_API_KEY"] = value.strip()
    except OSError:
        pass


def _build_reviewer(args):
    """The alarm reviewer, or None if not asked for / not usable. A missing
    SDK or key is reported and the camera runs on without reviews."""
    if args.vlm is None:
        return None
    import os
    from src.vlm_review import EventReviewer, GeminiBackend
    try:                    # the key may live in .env (git-ignored), next to the MySQL settings
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    _key_from_windows_user_env()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("[vlm] GEMINI_API_KEY is not set (environment or .env) -- running without "
              "alarm reviews.")
        return None
    try:
        backend = GeminiBackend(args.vlm_model, language=args.vlm_language)
    except ImportError:
        print("[vlm] google-genai is not installed (pip install google-genai) -- "
              "running without alarm reviews.")
        return None
    except Exception as exc:
        print(f"[vlm] could not start Gemini ({exc}) -- running without alarm reviews.")
        return None
    what = "a crop around the flagged person" if args.vlm_image == "context" else "the whole frame"
    print(f"[vlm] alarms will be reviewed by {args.vlm_model}: {what} is sent for each alarm, "
          f"at most one every {args.vlm_interval:g}s and {args.vlm_max_per_day} a day. "
          f"On the free tier Google may use these images to improve its products.")
    return EventReviewer(backend, args.vlm_model, min_interval_s=args.vlm_interval,
                         max_per_day=args.vlm_max_per_day)


def _load_references(pipeline, reference_groups) -> int | None:
    """Each group = photos of one person. Returns the last created target ID."""
    selected = None
    for group in reference_groups or []:
        target_id = None
        for i, path in enumerate(group):
            img = cv2.imread(path)
            if img is None:
                print(f"Could not read reference image: {path}")
                sys.exit(1)
            if i == 0 or target_id is None:
                result = pipeline.add_target(img)
                if result.ok:
                    target_id = result.target_id
            else:
                result = pipeline.add_angle(target_id, img)
            print(f"[{Path(path).name}] {result.message}")
        if target_id is not None:
            selected = target_id
    return selected


def _timestamped(directory: str, prefix: str, ext: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(directory) / f"{prefix}_{stamp}{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main():
    try:
        validate_config()
    except ConfigError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)

    args = _parse_args()
    scene_mode = args.scene is not None
    process_every = (args.process_every if args.process_every is not None
                     else VIDEO_PROCESS_EVERY_N_FRAMES)

    detector = None
    # Scene mode defaults to a standard COCO detector: config.YOLO_MODEL is
    # trained on aerial (VisDrone) imagery and, measured on a street-level
    # CCTV view, found 0 of ~16 visible people (only wheels and specks),
    # where COCO yolov8s with tiling found nearly all of them.
    detector_weights = args.detector or (SCENE_DEFAULT_DETECTOR if scene_mode else None)
    if detector_weights:
        from src.detection import PersonDetector
        detector = PersonDetector(detector_weights)
    tiling = None if args.tiling is None else args.tiling == "on"
    if scene_mode:
        # Fixed camera, many anonymous people: no ego-motion compensation,
        # no per-face emotion or pose analysis (the scene monitor judges
        # movement, not posture; pose only cost frame rate), weak detections
        # to keep half-hidden people tracked, room for a crowd, and purely local
        # tracking (no re-locking a lost ID onto a lookalike stranger).
        pipeline = DronePersonTrackingPipeline(
            detector=detector, tiled_detection=tiling,
            motion_compensation=True if args.moving_camera else False,
            emotion_analysis=False, pose_analysis=False,
            identity_recovery=False, lost_expiry_frames=0,
            weak_detection_conf=SCENE_WEAK_DETECTION_CONF,
            max_targets=args.max_targets or 60)
    else:
        pipeline = DronePersonTrackingPipeline(detector=detector, tiled_detection=tiling,
                                               max_targets=args.max_targets)
    selected_target_id = _load_references(pipeline, args.reference)

    using_video_file = args.video is not None
    source = args.video if using_video_file else args.camera
    is_live_stream = using_video_file and is_live_url(args.video) and not Path(args.video).exists()
    cap = LiveStream(source) if is_live_stream else cv2.VideoCapture(source)

    if not using_video_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Could not open {'video' if using_video_file else 'webcam'}: {source}")
        sys.exit(1)

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps if source_fps and source_fps > 1 else None
    # Only a real local FILE has a trustworthy frame clock; a live stream
    # (RTSP/HTTP) is effectively real time, so wall-clock time is right there.
    is_local_file = using_video_file and Path(args.video).exists()

    monitor = scene_store = reviewer = control_watcher = None
    handled_command = None
    show_normal_map = False
    file_start_wall = None
    if scene_mode:
        camera_tz = None
        if args.timezone:
            from zoneinfo import ZoneInfo
            camera_tz = ZoneInfo(args.timezone)
        if args.start_time:
            file_start_wall = datetime.fromisoformat(args.start_time)
            if camera_tz is not None and file_start_wall.tzinfo is None:
                file_start_wall = file_start_wall.replace(tzinfo=camera_tz)
        monitor, scene_store = _build_scene_monitor(
            args, args.camera_id or _camera_id_for(source), source)
        reviewer = _build_reviewer(args)
        # The dashboard's controls (zones, switches, Gemini, stop): see src/control.py.
        from src.control import ControlWatcher, control_path
        control_watcher = ControlWatcher(control_path(args.scene, monitor.camera_id))
        first = control_watcher.poll()
        if first is not None:
            monitor.apply_control(first)
            # A stop left over from the last run must not stop this one.
            handled_command = (first["command"] or {}).get("id")
            print(f"[control] settings v{first['version']}: {len(first['zones'])} zone(s), "
                  f"alarms {'paused' if first['paused'] else 'on'}.")
    elif args.vlm is not None:
        print("[vlm] --vlm only works in scene mode (--scene DIR); ignored.")
    last_autosave = time.monotonic()

    # For video files, pace playback to the SOURCE video's own frame rate.
    # Without this, once heavy analysis is skipped on most frames (see
    # VIDEO_PROCESS_EVERY_N_FRAMES), the loop has nothing slowing it down
    # and just reads/displays frames as fast as the CPU can go -- which
    # plays the video back FASTER than real time, not at a natural pace.
    # Headless runs skip pacing entirely: there's no one watching, so
    # finishing sooner is strictly better.
    target_frame_interval = None
    if is_local_file and not args.headless and source_fps:
        target_frame_interval = 1.0 / source_fps
    last_tick = time.monotonic()

    recorder = VideoRecorder(args.output, fps=source_fps or 25.0) if args.output else None
    exporter = TrackExporter(args.export) if args.export else None

    if not args.headless:
        print("Controls: 'n' new target, 'a' add angle to selected target, "
              "'1'-'9'/TAB select target, 'x' remove selected target"
              + (", 'p' pause/resume" if is_local_file else "")
              + (", 'm' normal map" if scene_mode else "")
              + ", 's' snapshot, 'r' record, 'h' control panel, 'q' quit.")

    panel = ControlPanel()
    window_ready = False
    paused = False
    refresh_requested = False
    last_frame = None
    last_annotated = None
    last_statuses = []
    skip_counter = 0
    frame_idx = 0
    seen_reconnects = 0
    last_live_write = 0.0
    processing_fps = None          # how fast the detection pipeline alone runs
    done_times = []                # when frames finished: the real end-to-end rate
    started = time.monotonic()

    try:
        while True:
            if control_watcher is not None:
                control = control_watcher.poll()
                if control is not None:
                    monitor.apply_control(control)
                    print(f"[control] settings v{control['version']} applied: "
                          f"{len(control['zones'])} zone(s), "
                          f"alarms {'paused' if control['paused'] else 'on'}, "
                          f"Gemini {'on' if control['vlm']['enabled'] else 'off'}.")
                    cmd = control["command"]
                    if cmd and cmd["name"] == "stop" and cmd["id"] != handled_command:
                        handled_command = cmd["id"]
                        print("[control] stop requested from the dashboard.")
                        break
            if not paused:
                if args.max_frames is not None and frame_idx >= args.max_frames:
                    print(f"Reached --max-frames={args.max_frames}.")
                    break
                ok, frame = cap.read()
                if not ok:
                    if is_live_stream and cap.isOpened():
                        continue   # stalled / reconnecting -- LiveStream retries on its own
                    if is_local_file and args.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("End of stream." if using_video_file else "Camera read failed.")
                    break
                frame = _limit_size(_apply_rotation(frame))
                frame_idx += 1
                last_frame = frame
                if is_live_stream and scene_mode and cap.reconnects != seen_reconnects:
                    # The picture was interrupted (seconds or hours): nobody
                    # tracked before the gap is known to be the same person now.
                    seen_reconnects = cap.reconnects
                    pipeline.drop_all_targets()
                    if monitor is not None:
                        monitor.end_all_tracks(wall=datetime.now(camera_tz))
                    print("[scene] stream reconnected: all tracks ended.")

                if not window_ready and not args.headless:
                    _setup_window(frame.shape)
                    window_ready = True
            else:
                frame = last_frame

            # Video clock for files (keeps speed-based activity correct even
            # when analysis runs slower than real time); wall clock otherwise.
            if is_local_file and source_fps:
                timestamp = frame_idx / source_fps
            elif is_live_stream and cap.last_pts_s is not None:
                timestamp = cap.last_pts_s   # stream time: segment bursts don't distort speeds
            else:
                timestamp = None

            # For video files, process_every > 0 skips the heavy pipeline on
            # most frames and just re-displays the last analyzed result,
            # trading temporal resolution for wall-clock playback speed.
            # While paused, the frame doesn't change, so it's only
            # re-analyzed when an action (new target, removal...) asks for it.
            if paused:
                do_process = refresh_requested or last_annotated is None
            else:
                do_process = (not is_local_file or skip_counter == 0
                              or last_annotated is None)
            refresh_requested = False

            if do_process:
                t0 = time.perf_counter()
                annotated, last_statuses = pipeline.process_frame(
                    frame, timestamp=timestamp, selected_id=selected_target_id)
                dt = time.perf_counter() - t0
                if dt > 0:
                    inst = 1.0 / dt
                    processing_fps = inst if processing_fps is None else 0.9 * processing_fps + 0.1 * inst
                now_done = time.monotonic()
                done_times.append(now_done)
                while done_times and done_times[0] < now_done - 5.0:
                    done_times.pop(0)
                last_annotated = annotated
                if exporter is not None and not paused:
                    exporter.add_frame(frame_idx, timestamp if timestamp is not None
                                       else time.monotonic() - started, last_statuses)
                if monitor is not None and not paused:
                    scene_t = timestamp if timestamp is not None else time.monotonic() - started
                    if is_local_file:
                        wall = (file_start_wall + timedelta(seconds=scene_t)
                                if file_start_wall is not None else None)
                    else:
                        wall = datetime.now(camera_tz)
                    for ev in monitor.update(frame, last_statuses, scene_t, wall,
                                             detection_count=pipeline.last_detection_count):
                        when = ev.start_wall.strftime("%H:%M:%S") if ev.start_wall else f"t={scene_t:.1f}s"
                        who = f" target #{ev.target_id}" if ev.target_id is not None else ""
                        print(f"[EVENT {when}] {ev.kind}{who}: {ev.reason}")
                        vlm_ctl = monitor.control["vlm"]
                        if reviewer is not None and vlm_ctl["enabled"]:
                            if not reviewer.submit_event(
                                    ev, frame, crop_mode=args.vlm_image,
                                    camera_id=monitor.camera_id,
                                    people_in_view=pipeline.last_detection_count,
                                    site_context=vlm_ctl["context"]):
                                print(f"[vlm] review queue full; {ev.id} not reviewed")
                    if reviewer is not None:
                        for review in reviewer.poll():
                            print(review.line())
                            scene_store.add_review(review)
                    if time.monotonic() - last_autosave > 300:
                        monitor.views.save()
                        last_autosave = time.monotonic()
            # Draw overlays on a copy -- the cached frame is re-shown on
            # skipped/paused frames and must not accumulate text.
            annotated = last_annotated.copy()

            if is_local_file and not paused:
                skip_counter = (skip_counter + 1) % (process_every + 1)

            if monitor is not None:
                from src.scene_hud import draw_scene_overlay
                draw_scene_overlay(annotated, monitor, last_statuses,
                                   pipeline.last_detection_count, show_map=show_normal_map)

            if paused:
                cv2.putText(annotated, "PAUSED", (20, annotated.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if recorder is not None:
                cv2.circle(annotated, (annotated.shape[1] - 20, annotated.shape[0] - 20),
                           7, (0, 0, 255), -1, cv2.LINE_AA)

            # Selection may point at a target that expired or was removed.
            if selected_target_id is not None and pipeline.get_target(selected_target_id) is None:
                selected_target_id = None

            annotated = panel.draw(annotated, state={
                "targets": len(pipeline.confirmed_targets),
                "locked": sum(1 for s in last_statuses if s.get("box") is not None),
                "selected": selected_target_id,
                "fps": processing_fps,
                "recording": recorder is not None,
                "paused": paused,
                "motion_comp": pipeline.motion_compensation,
                "tiling": pipeline.tiled_detection,
                "distance": ENABLE_DISTANCE_ESTIMATION,
            })

            if monitor is not None and time.monotonic() - last_live_write >= LIVE_FRAME_S:
                # For the dashboard (app/dashboard.py): what the camera sees now.
                last_live_write = time.monotonic()
                _write_live(Path(args.scene) / monitor.camera_id, annotated, {
                    "camera_id": monitor.camera_id,
                    "updated": datetime.now(camera_tz).isoformat(timespec="seconds"),
                    "people": pipeline.last_detection_count,
                    # Frames actually analysed per second (stream, scene model,
                    # memory and all), not just the detector's speed.
                    "fps": round((len(done_times) - 1) / max(done_times[-1] - done_times[0], 1e-6), 1)
                    if len(done_times) >= 2 else None,
                    "detector_fps": round(processing_fps, 1) if processing_fps else None,
                    "state": "watching" if monitor.ready else "learning",
                    "learning_progress": round(monitor.learning_progress, 3),
                    "view_id": monitor.view_id,
                    "paused_reason": monitor.paused_reason,
                    "reviews": reviewer is not None and monitor.control["vlm"]["enabled"],
                    "gemini_available": reviewer is not None,
                    "alarms_paused": monitor.alarms_paused,
                    "control_version": monitor.control["version"],
                    "source": str(source),
                    "pid": os.getpid(),
                })

            if recorder is not None and not paused:
                recorder.write(annotated)

            if args.headless:
                if frame_idx % 100 == 0 and do_process:
                    fps_text = f"{processing_fps:.1f}" if processing_fps else "-"
                    scene_text = ""
                    if monitor is not None:
                        scene_text = (f", scene {'watching' if monitor.ready else 'learning'} "
                                      f"{monitor.learning_progress * 100:.0f}% (view {monitor.view_id})")
                    print(f"frame {frame_idx}: {len(pipeline.confirmed_targets)} targets, "
                          f"{fps_text} proc fps{scene_text}")
                continue

            cv2.imshow(_WINDOW_NAME, annotated)

            # Pace to the source video's real frame rate: figure out how much
            # time is LEFT in this frame's natural display duration after all
            # the processing above, and wait exactly that long (never less than
            # 1ms, since waitKey still needs to run for the window/keyboard to
            # be responsive; if processing overran the frame's time budget we
            # don't try to "catch up" by waiting 0 -- that would just spin).
            wait_ms = 1 if not paused else 30
            if target_frame_interval is not None and not paused:
                elapsed = time.monotonic() - last_tick
                remaining = target_frame_interval - elapsed
                if remaining > 0:
                    wait_ms = max(1, int(remaining * 1000))
            last_tick = time.monotonic()

            key = cv2.waitKey(wait_ms) & 0xFF
            # Closing the window with its X button doesn't send a key --
            # without this check the loop would keep running invisibly.
            window_closed = cv2.getWindowProperty(_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            if key == ord("q") or window_closed:
                break

            elif key == ord("n") and last_frame is not None:
                result = pipeline.add_target(last_frame)
                print(result.message)
                if result.ok:
                    selected_target_id = result.target_id
                    refresh_requested = True

            elif key == ord("a") and last_frame is not None:
                if selected_target_id is None:
                    print("No target selected -- press 'n' to add one first.")
                else:
                    result = pipeline.add_angle(selected_target_id, last_frame)
                    print(result.message)
                    refresh_requested = True

            elif key == ord("x"):
                if selected_target_id is None:
                    print("No target selected.")
                else:
                    removed = pipeline.remove_target(selected_target_id)
                    print(f"Target #{selected_target_id} removed." if removed
                          else f"No target #{selected_target_id}.")
                    selected_target_id = None
                    refresh_requested = True

            elif ord("1") <= key <= ord("9"):
                candidate_id = key - ord("0")
                if pipeline.get_target(candidate_id) is not None:
                    selected_target_id = candidate_id
                    print(f"Selected target #{selected_target_id}.")
                    refresh_requested = True
                else:
                    print(f"No target #{candidate_id}.")

            elif key == _KEY_TAB:
                ids = sorted(t.id for t in pipeline.confirmed_targets)
                if ids:
                    later = [i for i in ids if selected_target_id is None or i > selected_target_id]
                    selected_target_id = later[0] if later else ids[0]
                    print(f"Selected target #{selected_target_id}.")
                    refresh_requested = True

            elif key == ord("m") and monitor is not None:
                show_normal_map = not show_normal_map

            elif key == ord("p") and is_local_file:
                paused = not paused

            elif key == ord("s"):
                path = _timestamped(SNAPSHOT_DIR, f"snapshot_f{frame_idx}", ".jpg")
                cv2.imwrite(str(path), annotated)
                print(f"Snapshot saved: {path}")

            elif key == ord("r"):
                if recorder is not None:
                    recorder.close()
                    print(f"Recording stopped: {recorder.path} ({recorder.frames_written} frames)")
                    recorder = None
                else:
                    recorder = VideoRecorder(str(_timestamped("recordings", "session", ".mp4")),
                                             fps=source_fps or 25.0)
                    print(f"Recording started: {recorder.path}")

            elif key == ord("h"):
                panel.toggle()

    except KeyboardInterrupt:
        print("Interrupted -- finishing outputs...")

    finally:
        cap.release()
        if recorder is not None:
            recorder.close()
            print(f"Video saved: {recorder.path} ({recorder.frames_written} frames)")
        if exporter is not None:
            exporter.close()
            summary = exporter.summary()
            print(f"Track log saved: {exporter.csv_path} ({exporter.rows_written} rows, "
                  f"{summary['total_targets']} targets); summary: {exporter.summary_path}")
        if monitor is not None:
            if reviewer is not None:
                for review in reviewer.close():
                    print(review.line())
                    scene_store.add_review(review)
            monitor.close()
            scene_store.close()
            _mark_live_stopped(Path(args.scene) / monitor.camera_id)
            model = monitor.model
            print(f"[scene] saved {len(monitor.views.views)} view model(s); active view "
                  f"{monitor.view_id}: {model.total_samples if model else 0:.0f} samples, "
                  f"{len(monitor.recent_events)} event(s) this run.")
        db.shutdown()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
