"""Detects the hand seal (both hands pressed together, fingers up, in front of the chest).

MediaPipe's hand landmarker gives 21 points per hand. The seal is: two hands, wrists close together,
index and middle fingertips close together and above the wrists, fingers mostly extended. It must be
held for `hold` seconds; after firing it re-arms only once the hands come apart.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

WRIST, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, RING_TIP = 0, 5, 8, 9, 12, 16


class SealDetector:
    def __init__(self, model: Path, hold: float = 0.35, width: int = 640):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._hold = hold
        self._width = width
        self._since: float | None = None
        self._armed = True
        self._last_ts = -1
        self.score = 0.0          # 0..1, how close the current pose is to the seal (for the HUD)
        self.hands: list = []

    def close(self) -> None:
        self._landmarker.close()

    def __call__(self, frame_bgr: np.ndarray, t: float) -> bool:
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self._width, int(h * self._width / w)))
        ts = max(int(t * 1000), self._last_ts + 1)
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, ts)
        self.hands = [np.array([(p.x * w, p.y * h) for p in hand]) for hand in result.hand_landmarks]
        sealed = self._is_seal(self.hands)
        if not sealed:
            self._since = None
            if self.score < 0.3:
                self._armed = True
            return False
        if self._since is None:
            self._since = t
        if self._armed and t - self._since >= self._hold:
            self._armed = False
            return True
        return False

    def _is_seal(self, hands: list) -> bool:
        if len(hands) < 2:
            self.score = 0.0
            return False
        a, b = hands[0], hands[1]
        size = 0.5 * (np.linalg.norm(a[WRIST] - a[MIDDLE_MCP]) + np.linalg.norm(b[WRIST] - b[MIDDLE_MCP]))
        if size < 1:
            self.score = 0.0
            return False

        def near(p, q, k):  # 1 when touching, 0 at k hand-sizes apart
            return float(np.clip(1 - np.linalg.norm(p - q) / (k * size), 0, 1))

        tips_together = max(near(a[INDEX_TIP], b[INDEX_TIP], 0.9), near(a[MIDDLE_TIP], b[MIDDLE_TIP], 0.9))
        wrists_together = near(a[WRIST], b[WRIST], 1.4)
        # Fingers point up: tips above wrists (image y grows downwards).
        up = float(np.clip(((a[WRIST, 1] - a[MIDDLE_TIP, 1]) + (b[WRIST, 1] - b[MIDDLE_TIP, 1])) / (2.4 * size), 0, 1))
        # Extended fingers: tip farther from the wrist than the knuckle.
        ext = np.mean([np.linalg.norm(hand[tip] - hand[WRIST]) > 1.25 * np.linalg.norm(hand[MIDDLE_MCP] - hand[WRIST])
                       for hand in (a, b) for tip in (INDEX_TIP, MIDDLE_TIP)])
        self.score = 0.4 * tips_together + 0.25 * wrists_together + 0.2 * up + 0.15 * ext
        return tips_together > 0.45 and wrists_together > 0.2 and up > 0.35 and ext >= 0.5


class AsyncSealDetector:
    """Runs the detector on its own thread on the newest frame only, so hand tracking never slows the
    video. `poll()` reports a seal once."""

    def __init__(self, detector: SealDetector, max_hz: float = 20.0):
        self.detector = detector
        self._min_gap = 1.0 / max_hz
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: tuple | None = None
        self._fired = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="seal", daemon=True)
        self._thread.start()

    @property
    def score(self) -> float:
        return self.detector.score

    @property
    def hands(self) -> list:
        return self.detector.hands

    def submit(self, frame: np.ndarray, t: float) -> None:
        with self._lock:
            self._pending = (frame, t)
        self._wake.set()

    def poll(self) -> bool:
        with self._lock:
            fired, self._fired = self._fired, False
        return fired

    def _run(self) -> None:
        last = -1e9
        while not self._stop:
            self._wake.wait(0.2)
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                continue
            frame, t = job
            if t - last < self._min_gap:
                continue
            last = t
            if self.detector(frame, t):
                with self._lock:
                    self._fired = True

    def close(self) -> None:
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=1.0)
        self.detector.close()
