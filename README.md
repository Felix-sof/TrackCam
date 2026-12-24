# TrackCam

A camera that learns its own normal. TrackCam watches a fixed security camera, learns
what ordinary activity looks like **for that particular view** -- where people walk,
which way, how fast, how long they stop, how many are around at each time of day --
and then flags what doesn't fit, with a plain-language reason ("stationary for 3m02s;
99.7% of people who stop here leave within 2m40s"). Nobody draws zones or writes rules.

It is built on a multi-person detection and tracking core (YOLOv8, OSNet Re-ID,
Kalman + Hungarian tracking), which also runs on its own: give it a reference photo
and it finds and follows that person in a live or recorded feed, including footage
from a moving drone (see [Tracking Core](#tracking-core)).

> Status: research prototype. An alarm means "statistically unusual here", not
> "dangerous": deciding which unusual things matter is a later review stage.

## Architecture

```
Reference Photo ──► Person Detection ──► Re-ID Embedding ──► Reference Gallery
                                                                     │
Live Frame ──► Ego-Motion Compensation ──► Person Detection ──► Kalman Prediction
                                                                     │
        ┌────────────────────────────────────────────────────────────┘
        ▼
  Global IOU assignment ──► Gated Re-ID continuation ──► Re-ID recovery ──► Per-target analysis
     (Hungarian)              (near predicted position)     (lost targets)     (pose/activity/range)
```

## Scene Mode: Learning What's Normal (fixed security cameras)

`--scene DIR` turns the tracker into an unsupervised anomaly detector for a fixed
camera. Nobody draws zones or writes rules: the system watches, learns what normal
activity looks like **for this particular view**, and then flags -- and explains --
what doesn't fit.

```bash
# A public live stream (YouTube live / webcam page -- resolved with yt-dlp)
python app/main.py --video "https://www.youtube.com/watch?v=..." --scene scenes --camera-id square \
    --timezone Europe/London --headless

# A recording, with its real start time so time-of-day patterns are learned too
python app/main.py --video clip.mp4 --scene scenes --start-time 2026-12-21T08:00
```

**What it learns** (`src/scene_model.py`), per cell of a 32x18 grid -- only aggregate
statistics, never images, faces or identities:
occupancy, direction-of-travel histogram, speed (in body-heights/s, so perspective
cancels), apparent person height (a learned perspective map), how long people stop;
plus how many people are normally in view in each 4-hour slot of the day.

**What it flags** (`src/anomaly.py`), each as a tail probability with a reason:

| Event | Example reason |
|---|---|
| `wrong_way` | moving left against the usual flow (right); only 0.1% of people go this way here |
| `unusual_speed` | moving 4.7x faster than people usually do here |
| `loitering` | stationary for 1m00s; 99.8% of people who stop here leave within 10s |
| `rare_zone` | in a rarely used spot (perspective-aware: a step off the path doesn't count) |
| `crowd` / `odd_hour` | 23 people in view; normally at most 8 (16:00-20:00) / anyone at 3 a.m. in an empty-at-night scene |
| `group_rush` | 5 of 9 moving people suddenly much faster than usual (running / scattering) |

Design points:
- **No judging before there's evidence**: nothing is flagged until the view has
  20 000 person-samples and 10 minutes of watching (`--warmup`, `--warmup-minutes`),
  and every check also needs enough local evidence -- a quiet corner isn't judged
  on three passers-by.
- **Alarms need persistence**: scores are smoothed over time and must hold for a
  per-kind minimum duration; events close with hysteresis and a cool-down.
- **No poisoning**: observations are added to the model with a delay and never if
  they were scored unusual -- an hour of loitering doesn't teach the camera that
  loitering is normal. The model also forgets slowly (14-day half-life), so a
  permanent change in the scene is eventually accepted.
- **Camera views**: each distinct view (PTZ preset, a webcam cycling angles) gets its
  own model, recognized by aligning keypoints of the static scene; a change of light
  (dawn, dusk, street lights) stays the same view. Nothing is learned or judged while
  the camera is moving.
- **Statues and posters**: a "person" that never moves for 20 minutes is recorded as
  a fixture and never reported as loitering.
- **Local, anonymous tracking**: scene mode disables appearance-based re-locking of
  lost IDs (in a crowd of similar clothing it hops identities between strangers) and
  splits any track that jumps further than a person could move.

Scene mode uses a ground-level COCO detector (`yolov8s.pt`) by default: the
aerial VisDrone model found none of ~16 people on a street-level camera. Use the
camera's `--timezone` so time-of-day patterns follow local life, and only use
streams whose terms allow automated access.

### Dashboard

```bash
python app/dashboard.py --scene scenes        # open http://127.0.0.1:8765
```

A local web page next to the running cameras: what each camera sees right now
(people in view, fps, learning/watching), tonight's alarms with a summary by
verdict and a 3-hour rhythm strip, and a feed of alarm cards -- each zoomed on
the flagged person, with the model's verdict and the statistical reason (shown
in Turkish or English). Click a card for the full picture; arrow keys move
between alarms; new alarms slide in with a notification. A chart shows how many
people were in view over the last 24 hours.

It is also where you **run** the cameras -- every change reaches a running camera
within ~2 seconds, without a restart:

| Control | What it does |
|---|---|
| **Zones** (draw on the live picture) | *Ignore*: no alarms from inside (a bus stop, a café terrace), for all or chosen kinds. *Restricted*: alarm as soon as someone stands inside for N seconds, optionally only at set hours (`22:00-06:00`) -- a rule, judged even while the camera is still learning. |
| **Alarm switches** | Pause all alarms, or turn single kinds off. The camera keeps watching and learning either way, so switching back on is instant. |
| **Loitering threshold** | How long someone must stay before a loitering alarm (20 s - 10 min). |
| **Gemini** | On/off per camera, plus a note about the place ("closed shop; nobody should be at the door after 23:00") that is sent with every alarm. |
| **Your call on an alarm** | *Important* / *harmless* / *false alarm* (keys 1-3), kept in `scenes/labels.sqlite` -- the ground truth for measuring how good the alarms are. |
| **"Treat this spot as normal"** | Turns one alarm into an ignore zone for that kind round the person's feet. |
| **Cameras** | Add one from a stream URL (YouTube, HLS, RTSP) and start it; stop it gracefully (it saves what it learned). |
| **Alerts** | Sound + browser notification for urgent alarms (Gemini says medium/high, or a restricted zone). |

Settings live in `scenes/<camera>/control.json` (`src/control.py` validates every
field, so a bad file falls back to defaults instead of breaking a camera). The
cameras' own `memory.sqlite` is only ever read. The page listens on 127.0.0.1
only, loads nothing from the internet, and accepts changes only from itself (a
custom header plus Host/Origin checks), so another website open in the same
browser can't drive it.

### Second opinion: alarm review by a vision-language model

The statistics can say *unusual here*, not *what is going on*. With `--vlm gemini`
each alarm's picture is shown to a vision-language model, which answers what the
flagged person is doing, a concern level (`none` / `low` / `medium` / `high`), the
visible evidence and a suggested action:

```
[EVENT 14:05:12] loitering target #812: stationary for 2m10s; 99.6% of people who stop here leave within 1m20s
[REVIEW ...-e14] concern=none: Two people wait at the kerb looking at the traffic | relaxed, no interaction with others | -> Nothing.
```

```bash
pip install google-genai
# put GEMINI_API_KEY=... in .env (git-ignored) or the environment; key from Google AI Studio
python app/main.py --video "https://www.youtube.com/watch?v=..." --scene scenes --camera-id square \
    --timezone Europe/London --headless --vlm gemini --vlm-language Turkish
```

- It never slows the camera: reviews run on a worker thread behind a small queue,
  at most one request every `--vlm-interval` seconds (default 6) and
  `--vlm-max-per-day` a day (default 200), backing off when the quota is used up.
  A missing key or package, a network error or a bad answer is logged and the
  camera carries on.
- By default only a crop around the flagged person is sent (`--vlm-image context`),
  not the whole frame. The model is told to describe behaviour, never identity or
  personal traits.
- Answers are stored in the `reviews` table of `memory.sqlite` (joins `events` on
  `event_id`).
- **Privacy**: images leave the machine. On Google's free (unpaid) tier, submitted
  content may be used to improve Google's products and read by human reviewers;
  use a paid tier, or don't enable this, for footage of people who haven't agreed
  to that. The default model is `gemini-3.5-flash-lite` (`--vlm-model` to change);
  check your project's limits in AI Studio.

### Field test 2: six hours on the same camera

A 6-hour run (day into night, with two internet outages of 40 min and 3.5 h)
produced ~111 alarms; every snapshot was checked by hand. No non-person object was
ever flagged and the night view was recognized as the same camera, but almost all
alarms were people queueing, waiting with a group or stopping for photos -- unusual
for the spot, of no interest to a guard. What changed:

- **Loitering** now needs at least 60 s *and* 1.5x the spot's learned 99th
  percentile (it fired 1-5 s past the percentile before).
- **One alarm per group**: a tour group of 15 standing together fired 17 alarms;
  now the first one reports "(with N others standing nearby)" and the rest are quiet.
- **No repeats**: the same spot or person is not reported for loitering again
  within 5 minutes.
- **Frame edge**: people cut off by the edge of the picture are not judged for
  loitering (their box, and so their position, is unreliable).
- **Tracker hops are not running**: when a passing car hid one person, the track
  slid onto another and read as "2.9x faster than usual". Speed alarms now need
  the median per-step speed to be running pace too -- one hop can't lift a median,
  a runner is fast at every step -- and no long gap inside the measuring window.
- **Stream reconnects end every track**: a track from before a 40-minute outage had
  been carried over to whoever stood in the same place afterwards.
- Two cameras sharing one `memory.sqlite` crashed one of them ("database is
  locked"); writers now wait, and a failed memory write never stops a camera.

### Field test: a pub street from dawn to afternoon

A public live stream of a busy pub street, watched through a whole morning with
Gemini reviewing every alarm: 37 alarms, none of real concern (Gemini agreed).
Each kind of false alarm was traced to a cause:

- **Feet out of sight**: a person behind a parked van got their "feet" on the van's
  roof (rare zone); one cut off by the bottom edge got a box that grew as they
  stepped in (fast). Place-based checks (rare zone, wrong way, speed, loitering) now
  skip anyone touching the frame edge or whose box suddenly lost a quarter of its
  height with the head staying put (or who is far shorter than people are here), and
  such observations are not learned.
- **One morning is not "mornings"**: crowd alarms fired every few minutes as the
  street filled up as usual, judged against a baseline from that same morning.
  Crowd / odd-hour now need at least two separate days of this 4-hour slot, and stay
  quiet for 30 min after an alarm unless the count grows 1.5x.
- **A waiting group fired again after exactly 5 minutes**: members re-detected under
  new IDs. A reported spot now stays reported while anyone keeps standing there.
- **Dawn made a new "view"**: the camera re-learned from zero twice in one morning.
  Keypoints are now taken after local contrast equalization (dawn vs. day: 54 -> 163
  matching points), a picture that lines up exactly with the one a moment ago is the
  same view under new light, and a view keeps pictures of night, dawn and noon.
  Views that were already split this way can be merged (stop the camera first; a
  backup is made): `python app/merge_views.py --scene scenes --camera <id> --views 0 1 2`.
- **Three cameras ran at 2 frames/s, not 20**: each held the shared memory file
  locked while batching writes, so the others waited inside their frame loop (73 s
  of a 126 s run). Rows are now queued and written by a background thread in one
  short transaction; the dashboard shows the real frame rate (with a live chart of the
  last 10 minutes), and its live picture refreshes several times a second.

### Field test: a live street camera (34 min)

A public 1080p live stream of a busy London zebra crossing (tourists stopping
for photos, steady traffic). Results, and what each finding changed:

- 3 835 anonymous tracks, ~18 people in view (max 31); learning finished after
  ~11.5 min, then ~22 min of watching produced 8 events.
- **False alarm, fixed**: a face on a bus advertisement, moving with the bus, was
  "5.2x faster than usual". It was 34 px tall where people here appear ~109 px --
  detections far off the learned perspective are now neither judged nor learned.
- **Correct but harmless, tuned**: 6 speed events were people crossing briskly
  (1.7-2.5 body-heights/s). Ordinary walking paces span ~2x, so speed alarms now
  also need running pace (>= 2 body-heights/s).
- **Correct, explainable**: "stationary for 3m02s; 99.7% of people who stop here
  leave within 2m40s" -- a fan waiting by the studio wall. Statistically unusual,
  not dangerous: telling those apart is the job of a later review stage.
- Infrastructure found on the live stream, not in tests: HLS delivers multi-second
  segment bursts, so a newest-frame-only reader processed 1.1 frames/s and timed
  frames by processing time (inflating speeds); frames are now spaced evenly in
  stream time and timestamped with it (5.5+ processed frames/s).

Everything is kept under `DIR`: `<camera>/views/view_XX.npz` (learned models;
learning resumes across runs), `<camera>/events/*.jpg` (event snapshots) and
`memory.sqlite` -- tracks (1 Hz anonymous paths, entry/exit, speed, dwell), events
(kind, reason, time, snapshot) and a people-count series, ready for questions like
"how many people crossed between 18:00 and 19:00?". Press `m` in the live view to
see the learned normal map (heat = where people are, arrows = which way they go).

## Tracking Core

- **Kalman motion prediction** (`src/tracker.py`): every target runs a constant-velocity
  Kalman filter over its box. New detections are compared against where the target
  *should* be this frame, not where it was last seen -- this is what keeps fast movers
  and frame-skipped video (`VIDEO_PROCESS_EVERY_N_FRAMES`) locked. During a short miss
  (blur, occlusion) the target **coasts** along its predicted path, drawn as a thin
  bracket with a `?`, instead of being dropped and losing its activity history.
- **Global assignment**: all targets are matched to all detections at once (Hungarian
  algorithm on the IOU matrix, then on the Re-ID similarity matrix), instead of each
  target greedily grabbing its best box in list order -- the classic cause of ID swaps
  when two people walk close together.
- **Gated Re-ID continuation**: if IOU fails, a similar-looking detection within
  `REID_CONTINUATION_GATE_HEIGHTS` box-heights of the predicted position continues the
  same track. This lets the motion model learn a fast mover's velocity instead of
  repeatedly losing and re-initializing it.
- **Per-frame embedding cache**: each detection is embedded at most once per frame, in one
  batched forward pass, no matter how many lost targets are being searched for.

### Why Ego-Motion Compensation?

A drone is never perfectly still (wind, vibration, flight motion), so in the raw footage
the background itself appears to "move," which confuses a tracker. `src/motion_compensation.py`
estimates the camera's own motion (a global affine transform) between consecutive frames
using sparse optical flow + RANSAC, and aligns the frame accordingly. Whatever motion
remains after this step is real object motion -- detection and tracking run on this
"cleaned" frame.

**Moving drone (default): `MOTION_COMP_MODE = "tracks"`.** Warping every frame back to a
reference only works for a *hovering* camera -- on a drone that's flying along a field it
produced stretched border streaks, "ghost" predicted boxes left floating over empty
ground, and people standing still reported as "running" (the camera's motion measured
as theirs). In `"tracks"` mode the image is not warped at all: the estimated
previous→current camera affine is applied to every track instead -- Kalman position and
velocity, last box, trail and speed history (BoT-SORT-style GMC). The legacy
stabilization is still available as `MOTION_COMP_MODE = "warp"` for hovering footage.
On a top-down 4K field clip (drone flying along the touchline, ~45 people) this, together
with `PROCESS_MAX_SIDE = 1920` (4K frames downscaled before processing: 32 → 8 detector
tiles), batched Re-ID/pose preprocessing and region-only HUD blending, took processing
from 1.0 to 4.3 FPS and the median frames-visible per target from 78 to 110 (of 120).

A few refinements on top of the base approach, covered by `tests/test_motion_compensation.py`:

- **Downscaled estimation** (`MOTION_COMP_ESTIMATION_WIDTH`): motion is estimated on a
  shrunk copy of the frame for speed, then the translation component is rescaled back up
  to full resolution before warping -- the rotation/scale part of the affine is left
  untouched, only translation needs rescaling.
- **Target-exclusion mask**: corner features are NOT picked from inside a currently
  tracked target's bounding box, so a moving person can't corrupt the background-motion
  estimate (which is supposed to reflect the STATIC scene, not the thing that's supposed
  to be moving).
- **Safety crop after warping**: `warpAffine` stretches replicate-padded edge pixels into
  thin streaks near the frame border; a small crop discards that visible artifact rather
  than showing it to the user.
- **Cumulative rotation cap** (`MAX_CUMULATIVE_ROTATION_DEG`): several individually-small,
  same-direction rotation estimates can compound into a frame that's visibly rotated by
  tens of degrees over time, even though each single-frame estimate looked plausible on
  its own. The cumulative transform's rotation is checked every frame (not just at the
  periodic re-anchor interval) and reset the moment it exceeds this cap.

## Tactical Control Panel

Press `h` to toggle an on-screen operator console (`src/control_panel.py`) listing every
keyboard shortcut plus live system status -- how many targets are locked, paused/active
state, and whether motion compensation / tiling / distance estimation are currently on.
Hidden by default so it doesn't clutter the view; costs nothing when hidden. Labels are
English-only on purpose: `cv2.putText`'s built-in Hershey fonts don't render non-ASCII
characters cleanly, so this keeps the panel crisp at small sizes.

## Config Validation

`src/config_validation.py` runs a set of startup sanity checks on `config.py` (call
`validate_config()` once before the pipeline starts processing frames). This catches
config mistakes that would otherwise fail silently and produce a plausible-but-wrong
result -- e.g. an out-of-range `CAMERA_VERTICAL_FOV_DEG` silently producing a wrong
distance estimate instead of an obvious error at startup. Covers distance-estimation
settings, Re-ID similarity thresholds, tiling settings, and a few runtime/frame settings.

## Tests

```bash
pip install pytest
pytest tests/
```

`tests/test_motion_compensation.py` covers the downscaled-estimation rescaling math, the
target-exclusion mask, the post-warp safety crop, and the cumulative-rotation-cap
regression (see above) -- these are geometry/plumbing checks, not full optical-flow
integration tests, so they don't need a real camera frame.

`tests/test_tracker.py` covers the Kalman filter (velocity learning, coasting, losing a
track). `tests/test_pipeline_tracking.py` drives the full multi-target pipeline with
fake detector/embedder components (no model weights needed): tentative confirmation,
expiry, crossing people keeping their IDs, fast movers, occlusion coasting, the target
cap. `tests/test_recorder_and_activity.py` covers CSV/JSON export, video recording,
video-clock activity, and that DB logging never blocks the video loop.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

On first run, `ultralytics` will automatically download the `yolov8n.pt` weights.

## Running

```bash
# Start with a reference photo
python app/main.py --reference data/reference/person.jpg

# Several photos of the SAME person (first = target, rest = extra angles);
# repeat --reference for more people
python app/main.py --video clip.mp4 --reference p1_front.jpg p1_back.jpg --reference p2.jpg

# Or start the webcam and press 'n' to capture the reference live
python app/main.py

# Batch / server mode: no window, save annotated video + track log + per-target summary
python app/main.py --video clip.mp4 --headless --process-every 0 --output out/clip.mp4 --export out/tracks.csv
```

| Flag | Meaning |
|---|---|
| `--video PATH/URL` | Video file or RTSP/HTTP stream (default: webcam) |
| `--camera N` | Webcam index |
| `--loop` | Restart the video when it ends |
| `--output FILE` | Record the annotated view (exactly what's on screen) |
| `--export FILE.csv` | Per-frame track log; `FILE.summary.json` gets per-target first/last seen, frames visible, path length, dominant activity, min/max range |
| `--headless` | No window/keyboard; Ctrl+C stops cleanly and still writes outputs |
| `--process-every N` | Override `VIDEO_PROCESS_EVERY_N_FRAMES` (0 = analyze every frame) |
| `--max-frames N` | Stop after N frames (quick tests) |

Keys: `n` = add a new target, `a` = add another angle to the selected target, `1`-`9` =
select a target, `TAB` = cycle the selection (reaches IDs above 9), `x` = remove the
selected target, `p` = pause/resume (video files only), `s` = save a snapshot,
`r` = start/stop recording, `h` = control panel, `q` = quit.

For video files, speed-based activity (still/walking/running) uses the **video's own
clock**, not wall-clock time -- so a runner still reads as running even when analysis
runs slower than real time.

## Multi-Target Tracking

The system can track several people at once (default cap of 5, `MAX_CONCURRENT_TARGETS`),
each independently. Every target has its own gallery, its own tracker, and its own
activity/posture state -- they don't interfere with each other. To prevent the same
physical person from being counted as two different targets, adding a new target (`n`)
first checks whether they already match an existing target's gallery
(`DUPLICATE_TARGET_SIMILARITY_THRESHOLD`); if so, creation is refused and the existing
target's ID is reported instead -- use `a` to add an angle to that target.

Once a person is "claimed" by a target in a given frame, no other target can claim the
same box in that same frame -- this is what prevents double-counting.

**Auto-track-all lifecycle** (`ENABLE_AUTO_TRACK_ALL`): a newly seen person is
*tentative* -- tracked silently with no visible ID -- until matched in
`AUTO_TARGET_MIN_HITS` consecutive frames, so one-frame false positives never burn an ID.
Confirmed auto targets that stay lost for `LOST_TARGET_EXPIRY_FRAMES` are dropped to free
their slot under `MAX_CONCURRENT_TARGETS`. Manually added targets (reference photo / `n`)
never expire. With many targets, the first `HUD_MAX_PANELS` get full HUD panels (selected
target first) and the rest are summarized as `+N MORE`; every target gets a fading
trajectory trail (`ENABLE_TRAILS`).

**Selecting the right person for `n` / `a`:** with several people in frame, "who does
`n` (add target) or `a` (add angle) actually pick?" needs to be unambiguous. `add_target`
excludes any detection that overlaps an existing target's current box (IoU >= 0.3) before
picking the largest remaining person -- otherwise it could re-select an already-tracked
person instead of the new one, and falsely refuse with "already tracked". `add_angle`
matches strictly against the TARGET'S OWN last-known box (also via IoU) rather than the
largest person in frame -- otherwise, with multiple targets on screen, it could silently
add a different person's embedding into the wrong target's gallery and corrupt future
Re-ID matches for both targets involved.

## Module Layout

| File | Responsibility |
|---|---|
| `src/detection.py` | Person detection via YOLO |
| `src/reid.py` | Embedding extraction from a person crop (real Re-ID via OSNet / ResNet18 fallback) + gallery matching |
| `src/motion_compensation.py` | Camera motion estimation and compensation (toggleable, see `ENABLE_MOTION_COMPENSATION`) |
| `src/tracker.py` | Kalman-filtered IOU tracking (motion prediction, coasting) + vectorized IOU |
| `src/target.py` | Independent per-target state (gallery, tracker, activity/posture, trail, lifecycle) |
| `src/activity.py` | Movement state based on relative speed (still/walking/running) |
| `src/posture.py` | Tracks the sitting/rising transition over time |
| `src/pose_analysis.py` | Limb visibility, hand-held object detection, sitting estimation, body-part boxes |
| `src/emotion.py` | Facial expression analysis (DeepFace, FER2013-based) |
| `src/distance.py` | Rough monocular distance estimation from apparent box height |
| `src/control_panel.py` | Toggleable on-screen operator console (shortcuts + live status, FPS, recording) |
| `src/recorder.py` | Annotated video recording + CSV track log / JSON per-target summary export |
| `src/db.py` | Non-blocking MySQL event logging (background thread, bounded queue, reconnect backoff) |
| `src/config_validation.py` | Startup sanity checks for `config.py` values |
| `src/pipeline.py` | Multi-target orchestration -- shared detection, per-target Re-ID/tracking/analysis |
| `app/main.py` | Live demo over webcam/video, multi-target controls |

### Choosing a Re-ID Backend

In `config.py`, `REID_BACKEND = "osnet"` (default) uses a real Re-ID model (OSNet via the
`torchreid` package). If `torchreid` isn't installed or weight download fails, the system
automatically falls back to `"resnet18"` (general-purpose, weaker, but has no extra
dependency).

Note: with an empty `model_path`, torchreid loads **ImageNet-pretrained** OSNet weights,
not a person Re-ID checkpoint. For substantially better identity matching, download a
Re-ID-trained checkpoint (e.g. `osnet_x1_0` trained on MSMT17 or Market-1501 from the
torchreid model zoo) and point `model_path` in `src/reid.py` at it.

### Activity and Pose Analysis Limitations

- **Movement state**: based on relative pixel speed, NOT real-world speed (a monocular
  camera has no depth/scale reference). Thresholds may need retuning as distance to the
  camera changes (`ACTIVITY_WALK_THRESHOLD_HEIGHTS_S`, `ACTIVITY_RUN_THRESHOLD_HEIGHTS_S`).
- **Limb visibility**: a keypoint failing to be detected can be caused by camera angle,
  shadow, or occlusion -- this is NOT a medical injury diagnosis, only "not visible to the
  camera right now" information. Interpretation should always be left to a human operator.
- **Hand-held object detection**: runs on a small region around the wrist; this is a rough
  proximity signal, not a verified "grasp" confirmation. There's also a contour-based shape
  heuristic for long/thin objects (sticks, flag poles) that COCO has no class for -- this
  flags object SHAPE only, not identity.
- **Sitting/rising detection**: based on the hip-knee-ankle angle (a narrow angle = sitting).
  Can be fooled by extreme camera angles (heavily side-on or top-down shots); this is not a
  calibrated measurement.
- **Body-part boxes**: separate boxes for head/torso/arms/legs, computed from keypoint
  positions. If a keypoint isn't confidently visible, no box is drawn for that part (so you
  won't always see all six boxes -- that's expected).
- **Facial expression (emotion) analysis**: uses DeepFace's pretrained FER2013-based model,
  7 categories (angry/disgust/fear/happy/sad/surprise/neutral). This is a known-imperfect,
  general-purpose classifier -- not a definitive psychological assessment, and should be
  treated as a rough signal for a human operator to interpret. If `deepface` isn't installed
  or fails to load, the feature disables itself silently; the app doesn't crash.

## Small/Distant Object Support (Tiling)

When a drone shoots from altitude, a person can occupy very few pixels, and YOLO
downscaling the whole frame in one pass can miss the detection. Setting
`ENABLE_TILED_DETECTION = True` in `config.py` makes the system split each frame into
overlapping tiles, scan each tile separately, then merge the results (deduplicating with
NMS). This improves detection quality but **noticeably slows things down**, since multiple
YOLO calls run per frame. Off by default -- there's no benefit for something like a webcam
where the person already appears large, only added latency. Recommended when testing with
high-altitude drone footage or datasets like VisDrone.

Related settings:
- `TILE_SIZE_PX`: pixel size of each tile (default 640, YOLO's native input size)
- `TILE_OVERLAP_RATIO`: overlap ratio between neighboring tiles (so edge objects aren't split)
- `TILING_NMS_IOU_THRESHOLD`: threshold for merging duplicate detections in overlapping regions
- `TILE_BATCH_SIZE`: tiles per detector call. Tiles are batched instead of one call each,
  and on CUDA they're cut directly in GPU memory (frame uploaded once, no per-tile CPU
  crop/letterbox). Measured with `yolov8m_visdrone` on an RTX 4060 Laptop: 720p 66.6 →
  45.1 ms/frame (1.47x), 4K 333.8 → 263.7 ms/frame (1.27x), 99.6–99.8% identical boxes.
  Without CUDA the same batching runs from numpy tiles (identical results, CPU speed).

## Distance Estimation

With `ENABLE_DISTANCE_ESTIMATION = True` (default) in `config.py`, a rough distance
estimate (e.g. "15.3M") is shown in the HUD panel for each target. Method: the classic
pinhole-camera approximation -- distance is computed from the target's apparent pixel
height on screen, the camera's vertical field of view (FOV), and an assumed person height
(1.7m).

**Important:** you need to set `CAMERA_VERTICAL_FOV_DEG` to match **your actual camera** --
the wrong FOV silently produces a plausible-looking but wrong distance. This method also
assumes the target is standing upright and fully visible; someone crouching, sitting, or
partially visible will appear farther away than they really are (because their apparent
height shrinks, but not due to distance).

## Thermal / Infrared Camera Support

The video input layer (`app/main.py --video`) accepts anything `cv2.VideoCapture`
understands -- this includes a thermal camera that exposes itself as a standard UVC
webcam, so it can be connected at the I/O level with no extra code changes. **However**,
here's what doesn't work: every detection/pose/Re-ID model in this project is trained on
ordinary RGB imagery. In thermal frames, people appear as undifferentiated bright blobs
(no clothing color/texture), which measurably degrades off-the-shelf RGB model accuracy
(published results on datasets like Teledyne FLIR ADAS demonstrate this). Adding real
thermal support is a model-training project (e.g. fine-tuning YOLO on a thermal dataset),
not a config flag -- not implemented yet, noted here as a future direction.

## Known Limitations / Next Steps

- **Real drone feed**: an RTSP stream URL can be used instead of
  `cv2.VideoCapture(CAMERA_INDEX)` to connect to an actual drone video feed. The
  `app/main.py --video` argument supports both local video files and RTSP/HTTP stream URLs.
- **Multiple similar-looking people**: if someone else is wearing the same color clothing,
  there's a risk of mismatching; adjusting `REID_MATCH_THRESHOLD` and/or adding another
  feature (e.g. gait) may be needed.
- **Thermal camera**: as described above, supported at the I/O level but needs
  thermal-specific training for real model accuracy.