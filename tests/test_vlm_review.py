"""Alarm review by a vision-language model: fake backends only, no network."""

import json
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pytest

from src.memory_store import MemoryStore
from src.vlm_review import (
    REVIEW_SCHEMA, EventReviewer, GeminiBackend, QuotaExceeded, ReviewRequest,
    build_prompt, crop_for_review,
)

GOOD = json.dumps({"what_is_happening": "Two people wait at the kerb.", "concern": "none",
                   "why": "They look at the traffic, relaxed.", "suggested_action": "Nothing."})


def _frame(w=1280, h=720):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def _req(i=0, reason="stationary for 2m10s"):
    return ReviewRequest(event_id=f"e{i}", kind="loitering", reason=reason, jpeg=b"jpeg",
                         when="2026-12-22 14:05", people_in_view=12)


def _wait_for(reviewer, n, timeout=5.0):
    got, end = [], time.monotonic() + timeout
    while len(got) < n and time.monotonic() < end:
        got += reviewer.poll()
        time.sleep(0.01)
    return got


def _reviewer(backend, **kw):
    kw.setdefault("min_interval_s", 0.0)
    kw.setdefault("backoff_s", 0.05)
    return EventReviewer(backend, "fake-model", **kw)


class _Event:
    def __init__(self, box):
        self.id, self.kind, self.reason, self.box = "e1", "loitering", "stationary", box
        self.start_wall = datetime(2026, 12, 22, 14, 5)


# ----------------------------------------------------------------------
def test_context_crop_is_a_small_square_around_the_person():
    jpeg = crop_for_review(_frame(), (600, 300, 640, 400), mode="context")
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[0] == img.shape[1] == 300           # 3 box-heights, not the whole frame


def test_full_frame_and_boxless_alarms_send_the_whole_picture():
    for jpeg in (crop_for_review(_frame(), (600, 300, 640, 400), mode="full"),
                 crop_for_review(_frame(), None, mode="context")):
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (432, 768)                 # downscaled, aspect kept


def test_crop_near_the_edge_stays_inside_the_frame():
    jpeg = crop_for_review(_frame(), (0, 600, 30, 719), mode="context")
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[0] == img.shape[1] == 357


def test_prompt_carries_the_statistical_reason():
    p = build_prompt(_req())
    assert "stationary for 2m10s" in p and "loitering" in p and "12" in p


def test_review_comes_back_through_poll():
    seen = []

    def backend(jpeg, prompt):
        seen.append((jpeg, prompt))
        return GOOD

    r = _reviewer(backend)
    assert r.submit(_req())
    (review,) = _wait_for(r, 1)
    r.close()
    assert review.ok and review.concern == "none" and review.event_id == "e0"
    assert "wait" in review.what_is_happening and seen[0][0] == b"jpeg"
    assert "[REVIEW e0] concern=none" in review.line()


def test_submit_event_builds_the_image_from_the_frame():
    jpegs = []
    r = _reviewer(lambda jpeg, prompt: jpegs.append(jpeg) or GOOD)
    assert r.submit_event(_Event((600, 300, 640, 400)), _frame())
    _wait_for(r, 1)
    r.close()
    assert jpegs and jpegs[0][:2] == b"\xff\xd8"           # a JPEG


def test_bad_answers_become_a_failed_review_not_a_crash():
    calls = []

    def backend(jpeg, prompt):
        calls.append(1)
        return json.dumps({"what_is_happening": "?", "concern": "maybe", "why": "",
                           "suggested_action": ""})

    r = _reviewer(backend, max_attempts=2)
    r.submit(_req())
    (review,) = _wait_for(r, 1)
    r.close()
    assert not review.ok and "concern" in review.error and len(calls) == 2


def test_quota_exceeded_backs_off_and_retries():
    calls = []

    def backend(jpeg, prompt):
        calls.append(time.monotonic())
        if len(calls) == 1:
            raise QuotaExceeded("429 RESOURCE_EXHAUSTED")
        return GOOD

    r = _reviewer(backend, backoff_s=0.2)
    r.submit(_req())
    (review,) = _wait_for(r, 1)
    r.close()
    assert review.ok and len(calls) == 2 and calls[1] - calls[0] >= 0.2


def test_requests_are_spaced_out():
    calls = []
    r = _reviewer(lambda j, p: calls.append(time.monotonic()) or GOOD, min_interval_s=0.3)
    r.submit(_req(1))
    r.submit(_req(2))
    _wait_for(r, 2)
    r.close()
    assert len(calls) == 2 and calls[1] - calls[0] >= 0.29


def test_daily_limit():
    r = _reviewer(lambda j, p: GOOD, max_per_day=1)
    r.submit(_req(1))
    r.submit(_req(2))
    reviews = sorted(_wait_for(r, 2), key=lambda x: x.event_id)
    r.close()
    assert reviews[0].ok and "daily limit" in reviews[1].error


def test_full_queue_drops_instead_of_blocking_the_camera():
    gate = threading.Event()
    r = _reviewer(lambda j, p: gate.wait(5) and GOOD, max_queue=2)
    accepted = [r.submit(_req(i)) for i in range(6)]
    gate.set()
    r.close()
    assert not all(accepted) and r.dropped >= 1


def test_review_is_stored_next_to_its_event(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite", camera_id="cam-a", commit_every_s=0.0)
    r = _reviewer(lambda j, p: GOOD)
    r.submit(_req(7))
    (review,) = _wait_for(r, 1)
    r.close()
    store.add_review(review)
    rows = store.query("SELECT * FROM reviews")
    store.close()
    assert rows[0]["event_id"] == "e7" and rows[0]["concern"] == "none"
    assert rows[0]["camera_id"] == "cam-a" and rows[0]["error"] is None


# ----------------------------------------------------------------------
class _FakeInteractions:
    def __init__(self, result=None, exc=None):
        self.kwargs, self.result, self.exc = None, result, exc

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        return self.result


class _FakeClient:
    def __init__(self, interactions):
        self.interactions = interactions


def _backend(interactions):
    pytest.importorskip("google.genai")
    b = object.__new__(GeminiBackend)        # skip the real client (it needs a key)
    b.model, b.timeout_s, b.system_instruction = "gemini-test", 30.0, "sys"
    b._client = _FakeClient(interactions)
    return b


def test_gemini_request_shape():
    class Result:
        output_text, status = GOOD, "completed"

    fake = _FakeInteractions(result=Result())
    assert _backend(fake)(b"\xff\xd8jpeg", "prompt") == GOOD
    kw = fake.kwargs
    assert kw["model"] == "gemini-test" and kw["store"] is False
    assert kw["input"][0] == {"type": "text", "text": "prompt"}
    assert kw["input"][1]["type"] == "image" and kw["input"][1]["mime_type"] == "image/jpeg"
    assert kw["response_format"]["schema"] is REVIEW_SCHEMA


def test_gemini_429_becomes_quota_exceeded():
    errors = pytest.importorskip("google.genai.errors")
    exc = errors.ClientError(429, {"error": {"code": 429, "message": "quota",
                                             "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(QuotaExceeded):
        _backend(_FakeInteractions(exc=exc))(b"jpeg", "prompt")


def test_prompt_carries_the_operators_note_and_language_rule():
    from src.vlm_review import SYSTEM_INSTRUCTION, ReviewRequest, build_prompt
    req = ReviewRequest(event_id="e", kind="zone_intrusion", reason="inside 'Back door'",
                        jpeg=b"", site_context="Closed shop; nobody should be at the back door.")
    text = build_prompt(req)
    assert text.startswith("About this camera, from its operator: Closed shop")
    assert "zone_intrusion" in text
    assert "zone_intrusion" in SYSTEM_INSTRUCTION and "{language} only" in SYSTEM_INSTRUCTION
    assert "About this camera" not in build_prompt(ReviewRequest(
        event_id="e", kind="crowd", reason="r", jpeg=b""))
