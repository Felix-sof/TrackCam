"""Second opinion on scene alarms from a vision-language model.

The scene monitor only knows that something is *statistically unusual for
this camera* -- a person standing 3 minutes where people normally pass, or
someone running. Most such things are harmless (a queue, a photo stop, a
jogger). This module shows each alarm's picture to a vision-language model
and asks what is actually happening and whether a guard should look, so a
person reads "a group of tourists waiting to cross, no concern" next to the
alarm instead of only the statistics.

Design:
- Never blocks the video loop: alarms go into a small queue that a worker
  thread drains. If the queue is full, the alarm keeps its statistical reason
  and is not reviewed.
- Paced for free API quotas: at most one request per `min_interval_s`, at
  most `max_per_day` a day, and a back-off when the service says the quota
  is used up (HTTP 429).
- Sends as little as needed: by default only a crop around the flagged
  person (their box drawn in red), not the whole frame, so fewer bystanders
  leave the machine.
- Results come back through `poll()` on the caller's thread, so they can be
  written to the (single-threaded) SQLite memory.
- The model backend is a plain callable (jpeg bytes, prompt) -> JSON text:
  `GeminiBackend` for the Gemini API, a fake one in the tests.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

CONCERN_LEVELS = ("none", "low", "medium", "high")

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "what_is_happening": {
            "type": "string",
            "description": "What the person or people marked in red are visibly doing, in one or two sentences.",
        },
        "concern": {
            "type": "string",
            "enum": list(CONCERN_LEVELS),
            "description": "How much a security guard should care.",
        },
        "why": {
            "type": "string",
            "description": "The visible evidence for the concern level, in one sentence.",
        },
        "suggested_action": {
            "type": "string",
            "description": "What a guard should do: e.g. nothing, keep an eye on it, check in person, call for help.",
        },
    },
    "required": ["what_is_happening", "concern", "why", "suggested_action"],
}

SYSTEM_INSTRUCTION = """\
You help a security guard triage alarms from a fixed public camera.
An automatic system learned what is normal for this camera and raised an alarm
because something was statistically unusual HERE (for example someone standing
still where people normally walk past, or moving much faster than usual).
One exception: "zone_intrusion" alarms are not statistical -- the operator drew
a restricted area and someone is inside it; judge whether that looks
legitimate (staff, a delivery) or not.
Unusual is not the same as dangerous: most alarms are harmless, such as people
queueing, waiting for friends, taking photos, a jogger, or a delivery.

Look at the image. The person or people the alarm is about are marked with a
red box. Judge only what is visible:
- Describe behaviour and situation, never identity. Do not guess anyone's
  name, age, ethnicity, religion, nationality or other personal traits, and do
  not describe faces.
- "none": clearly ordinary. "low": slightly odd, not worth action.
  "medium": worth keeping an eye on. "high": a guard should act now (e.g. a
  fight, a fall, someone in danger, a break-in).
- If the image is too small or unclear to tell, say so and use "low".
- A single still image cannot show what happened before or after; do not
  invent it.
Write every text field (what_is_happening, why, suggested_action) in
{language} only, with that language's proper spelling and characters, even
when the situation is ordinary -- never switch to another language. Keep
each field to one or two short sentences. The "concern" field stays one of
the English codes none / low / medium / high. Answer as JSON matching the
schema."""


@dataclass
class ReviewRequest:
    event_id: str
    kind: str
    reason: str
    jpeg: bytes
    when: str | None = None
    camera_id: str | None = None
    people_in_view: int | None = None
    site_context: str | None = None      # what the operator says about this camera
    queued_at: float = field(default_factory=time.monotonic)
    attempts: int = 0


@dataclass
class Review:
    event_id: str
    kind: str
    model: str
    concern: str | None
    what_is_happening: str | None
    why: str | None
    suggested_action: str | None
    reviewed_wall: str
    latency_s: float | None
    error: str | None = None
    raw: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def line(self) -> str:
        if not self.ok:
            return f"[REVIEW {self.event_id}] failed: {self.error}"
        return (f"[REVIEW {self.event_id}] concern={self.concern}: {self.what_is_happening} "
                f"| {self.why} | -> {self.suggested_action}")


class QuotaExceeded(Exception):
    """The service refused because a rate or daily quota is used up."""


# ----------------------------------------------------------------------
def crop_for_review(frame: np.ndarray, box, mode: str = "context", max_side: int = 768,
                    context: float = 3.0) -> bytes:
    """JPEG of what the model should see. `context`: a square around the box,
    `context` box-heights wide, box drawn in red. `full`: the whole frame.
    Alarms without a box (crowd, odd hour) always send the whole frame."""
    img = frame
    H, W = frame.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
        img = frame.copy()
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), max(2, int(round(max(W, H) / 640))))
        if mode == "context":
            side = int(max(context * (y2 - y1), context * (x2 - x1), 160))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            left = int(min(max(cx - side // 2, 0), max(W - side, 0)))
            top = int(min(max(cy - side // 2, 0), max(H - side, 0)))
            img = img[top:top + side, left:left + side]
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode the review image")
    return buf.tobytes()


def build_prompt(req: ReviewRequest) -> str:
    parts = []
    if req.site_context:
        parts.append(f"About this camera, from its operator: {req.site_context.strip()}")
    parts += [f"Alarm type: {req.kind}.", f"Why it was flagged: {req.reason}."]
    if req.when:
        parts.append(f"Local time at the camera: {req.when}.")
    if req.people_in_view is not None:
        parts.append(f"People in view right now: {req.people_in_view}.")
    parts.append("What is happening, and should a guard care?")
    return " ".join(parts)


def parse_review(text: str, req: ReviewRequest, model: str, latency_s: float) -> Review:
    data = json.loads(text)
    concern = str(data.get("concern", "")).strip().lower()
    if concern not in CONCERN_LEVELS:
        raise ValueError(f"unexpected concern level {concern!r}")
    return Review(
        event_id=req.event_id, kind=req.kind, model=model, concern=concern,
        what_is_happening=str(data.get("what_is_happening", "")).strip(),
        why=str(data.get("why", "")).strip(),
        suggested_action=str(data.get("suggested_action", "")).strip(),
        reviewed_wall=datetime.now().isoformat(timespec="seconds"),
        latency_s=round(latency_s, 2), raw=text,
    )


# ----------------------------------------------------------------------
class GeminiBackend:
    """Gemini API through the google-genai SDK (Interactions API). The key is
    read from GEMINI_API_KEY (or GOOGLE_API_KEY) by the SDK itself -- it is
    never passed on the command line or written to disk here."""

    def __init__(self, model: str, language: str = "English", timeout_s: float = 60.0):
        from google import genai            # optional dependency: pip install google-genai
        self.model = model
        self.timeout_s = timeout_s
        self.system_instruction = SYSTEM_INSTRUCTION.replace("{language}", language)
        self._client = genai.Client()

    def __call__(self, jpeg: bytes, prompt: str) -> str:
        import base64
        from google.genai import errors
        try:
            interaction = self._client.interactions.create(
                model=self.model,
                system_instruction=self.system_instruction,
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "image", "data": base64.b64encode(jpeg).decode("ascii"),
                     "mime_type": "image/jpeg"},
                ],
                response_format={"type": "text", "mime_type": "application/json",
                                 "schema": REVIEW_SCHEMA},
                store=False,                # don't keep the interaction on Google's side
                timeout=self.timeout_s,
            )
        except errors.APIError as exc:
            if getattr(exc, "code", None) == 429:
                raise QuotaExceeded(str(exc)) from exc
            raise
        text = interaction.output_text
        if not text:
            raise ValueError(f"empty answer (status {getattr(interaction, 'status', '?')})")
        return text


# ----------------------------------------------------------------------
class EventReviewer:
    def __init__(self, backend, model_name: str, min_interval_s: float = 6.0,
                 max_per_day: int = 200, max_queue: int = 10, max_attempts: int = 3,
                 backoff_s: float = 60.0, max_backoff_s: float = 900.0,
                 max_wait_s: float = 600.0, clock=time.monotonic, sleep=time.sleep):
        self.backend = backend
        self.model_name = model_name
        self.min_interval_s = min_interval_s
        self.max_per_day = max_per_day
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self.max_wait_s = max_wait_s          # an alarm older than this isn't worth reviewing
        self._clock, self._sleep = clock, sleep
        self._in: queue.Queue = queue.Queue(maxsize=max_queue)
        self._out: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._last_request = -1e18
        self._day = datetime.now().date()
        self.sent_today = 0
        self.dropped = 0
        self.failed = 0
        self._backoff = backoff_s
        self._thread = threading.Thread(target=self._run, name="vlm-review", daemon=True)
        self._thread.start()

    # -- caller side ----------------------------------------------------
    def submit(self, req: ReviewRequest) -> bool:
        try:
            self._in.put_nowait(req)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def submit_event(self, ev, frame, crop_mode: str = "context", camera_id: str | None = None,
                     people_in_view: int | None = None, site_context: str | None = None) -> bool:
        if frame is None:
            return False
        try:
            jpeg = crop_for_review(frame, ev.box, mode=crop_mode)
        except Exception as exc:
            print(f"[vlm] could not prepare the image for {ev.id}: {exc}")
            return False
        when = ev.start_wall.strftime("%Y-%m-%d %H:%M") if ev.start_wall else None
        return self.submit(ReviewRequest(event_id=ev.id, kind=ev.kind, reason=ev.reason, jpeg=jpeg,
                                         when=when, camera_id=camera_id,
                                         people_in_view=people_in_view,
                                         site_context=site_context or None))

    def poll(self) -> list[Review]:
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                return out

    def close(self, timeout_s: float = 20.0) -> list[Review]:
        """Stop after the request in flight (if any); return what's finished."""
        self._stop.set()
        self._thread.join(timeout_s)
        return self.poll()

    # -- worker ---------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                req = self._in.get(timeout=0.5)
            except queue.Empty:
                continue
            self._handle(req)

    def _wait(self, seconds: float) -> bool:
        """Sleep in small steps; False if asked to stop meanwhile."""
        end = self._clock() + seconds
        while not self._stop.is_set():
            left = end - self._clock()
            if left <= 0:
                return True
            self._sleep(min(left, 0.5))
        return False

    def _handle(self, req: ReviewRequest) -> None:
        while True:
            if self._clock() - req.queued_at > self.max_wait_s:
                self._fail(req, "skipped: waited too long for quota")
                return
            today = datetime.now().date()
            if today != self._day:
                self._day, self.sent_today = today, 0
            if self.sent_today >= self.max_per_day:
                self._fail(req, f"skipped: daily limit of {self.max_per_day} reviews reached")
                return
            if not self._wait(self._last_request + self.min_interval_s - self._clock()):
                return
            self._last_request = self._clock()
            self.sent_today += 1
            req.attempts += 1
            started = self._clock()
            try:
                text = self.backend(req.jpeg, build_prompt(req))
                review = parse_review(text, req, self.model_name, self._clock() - started)
                self._backoff = self.backoff_s
                self._out.put(review)
                return
            except QuotaExceeded:
                if req.attempts >= self.max_attempts:
                    self._fail(req, "quota exceeded")
                    return
                print(f"[vlm] quota exceeded; waiting {self._backoff:.0f}s")
                if not self._wait(self._backoff):
                    return
                self._backoff = min(self._backoff * 2, self.max_backoff_s)
            except Exception as exc:          # bad answer, network, auth: never crash the camera
                if req.attempts >= self.max_attempts or not _retryable(exc):
                    self._fail(req, f"{type(exc).__name__}: {exc}"[:300])
                    return

    def _fail(self, req: ReviewRequest, error: str) -> None:
        self.failed += 1
        self._out.put(Review(event_id=req.event_id, kind=req.kind, model=self.model_name,
                             concern=None, what_is_happening=None, why=None,
                             suggested_action=None,
                             reviewed_wall=datetime.now().isoformat(timespec="seconds"),
                             latency_s=None, error=error))


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code >= 500 or code == 408
    # connection problems and malformed answers are worth one more try
    return isinstance(exc, (ConnectionError, TimeoutError, ValueError, json.JSONDecodeError))
