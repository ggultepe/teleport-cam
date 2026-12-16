"""Learns the empty room so the person can be erased from the live picture.

Every third frame, pixels the matte calls background and that are not moving are blended into a running
plate (a body the matte lags behind is moving, so it never gets in). Pixels that have never
been seen (behind the person, who has not moved) are filled by inpainting at low resolution. A clean
plate taken while the user is out of frame replaces the learned one and is still refreshed around them,
so lighting changes in the room keep up.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class BackgroundModel:
    def __init__(self, learn_rate: float = 0.08):
        self._rate = learn_rate
        self._plate: np.ndarray | None = None   # float32 BGR
        self._seen: np.ndarray | None = None    # float32 confidence 0..1
        self._filled: np.ndarray | None = None
        self._dirty = True
        self._frames_since_fill = 0
        self._prev_small: np.ndarray | None = None   # last frame seen by update(), for motion
        self._prev_clean: np.ndarray | None = None   # last frame seen by capture_clean()
        self._clean_frames: list[np.ndarray] = []

    @staticmethod
    def _gray_small(frame: np.ndarray, w: int, h: int) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (w, h),
                          interpolation=cv2.INTER_AREA).astype(np.float32)

    def update(self, frame: np.ndarray, alpha: np.ndarray) -> None:
        self._tick = getattr(self, "_tick", 0) + 1
        if self._plate is not None and self._tick % 3:
            return  # the room changes slowly: learning every third frame is plenty
        f = frame.astype(np.float32)
        if self._plate is None:
            self._plate = f.copy()
            self._seen = np.zeros(frame.shape[:2], np.float32)
        # Only learn from pixels clearly outside the person, with a safety margin around them.
        # Weight by distance from the person: nothing within 16 px, full weight from 48 px. Hair fringe and
        # motion blur never reach the plate.
        h, w_ = alpha.shape
        outside = (cv2.resize(alpha, (w_ // 2, h // 2), interpolation=cv2.INTER_AREA) < 0.01).astype(np.uint8)
        dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3) * 2.0
        w_half = np.clip((dist - 16.0) / 32.0, 0.0, 1.0)
        # Only still pixels: something moving there now (someone walking out of frame faster than the matte
        # follows, a chair turning) must not become part of the room.
        g = self._gray_small(frame, w_ // 2, h // 2)
        if self._prev_small is not None:
            motion = cv2.dilate(cv2.GaussianBlur(np.abs(g - self._prev_small), (0, 0), 2.0),
                                np.ones((9, 9), np.uint8))
            w_half *= np.clip((8.0 - motion) / 4.0, 0.0, 1.0)
        else:
            w_half *= 0.0
        self._prev_small = g
        w = cv2.resize(w_half, (w_, h), interpolation=cv2.INTER_LINEAR)
        # Unseen pixels take the first observation at once; seen ones follow slowly.
        rate = np.where(self._seen > 0.5, self._rate, 1.0).astype(np.float32) * w
        self._plate += (f - self._plate) * rate[..., None]
        self._seen = np.maximum(self._seen, w)
        self._dirty = True

    def capture_clean(self, frame: np.ndarray, alpha: np.ndarray | None = None, still_frames: int = 30,
                      samples: int = 9) -> bool:
        """Call once per frame after asking the user to leave. Returns True once the room has been empty
        and still for `still_frames` frames in a row; the plate is then the per-pixel median of the last
        `samples` of them (camera noise averages out, and a single bad matte cannot leak a body part in).
        Someone in the picture or anything moving restarts the wait."""
        g = self._gray_small(frame, 160, 90)
        empty = alpha is None or float((alpha > 0.2).mean()) < 0.002
        still = self._prev_clean is not None and float(np.abs(g - self._prev_clean).max()) < 14.0 \
            and float(np.abs(g - self._prev_clean).mean()) < 1.5
        self._prev_clean = g
        if not (empty and still):
            self._clean_frames.clear()
            return False
        self._clean_frames.append(frame.copy())
        if len(self._clean_frames) < still_frames:
            return False
        step = max(1, still_frames // samples)
        picked = self._clean_frames[-still_frames::step][-samples:]
        self._plate = np.median(np.stack(picked), axis=0).astype(np.float32)
        self._seen = np.ones(frame.shape[:2], np.float32)
        self._dirty = True
        self._frames_since_fill = 1 << 20
        self._clean_frames.clear()
        self._prev_clean = None
        return True

    @property
    def capturing(self) -> int:
        """Frames of empty, still room collected so far by capture_clean."""
        return len(self._clean_frames)

    @property
    def complete(self) -> bool:
        """True once every pixel of the room has been seen (clean plate, or the person moved enough)."""
        return self.coverage > 0.995

    def save(self, path: Path) -> None:
        if self._plate is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.clip(self._plate, 0, 255).astype(np.uint8))

    def restore(self, path: Path, frame: np.ndarray, alpha: np.ndarray) -> bool:
        """Loads a saved plate if the camera still sees the same room: the visible background must
        match it closely (lighting may drift a little; a moved camera or another room will not match)."""
        if not path.exists():
            return False
        saved = cv2.imread(str(path))
        if saved is None or saved.shape != frame.shape:
            return False
        visible = alpha < 0.01
        if visible.mean() < 0.3:
            return False
        small = lambda im: cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        vis = cv2.resize(visible.astype(np.uint8), (160, 90), interpolation=cv2.INTER_NEAREST).astype(bool)
        a, b = small(frame)[vis], small(saved)[vis]
        gain = (a.mean(axis=0) + 1) / (b.mean(axis=0) + 1)   # today's light vs the saved room's
        if float(np.abs(a - b * gain).mean()) > 9.0:
            return False
        self._plate = saved.astype(np.float32) * gain
        self._seen = np.ones(frame.shape[:2], np.float32)
        self._dirty = True
        self._frames_since_fill = 1 << 20
        return True

    @property
    def coverage(self) -> float:
        return 0.0 if self._seen is None else float((self._seen > 0.5).mean())

    def plate(self, frozen: bool = False) -> np.ndarray:
        """The empty room as uint8 BGR, holes inpainted. Rebuilt about twice a second; `frozen` keeps the
        current one (during a teleport, so the reveal does not shift under the crows)."""
        assert self._plate is not None
        self._frames_since_fill += 1
        if self._filled is not None and (frozen or not (self._dirty and self._frames_since_fill >= 15)):
            return self._filled
        plate = np.clip(self._plate, 0, 255).astype(np.uint8)
        hole = (self._seen < 0.5).astype(np.uint8)
        if hole.any():
            plate = self._inpaint(plate, hole)
        self._filled = plate
        self._dirty = False
        self._frames_since_fill = 0
        return plate

    @staticmethod
    def _inpaint(plate: np.ndarray, hole: np.ndarray) -> np.ndarray:
        h, w = hole.shape
        s = 4
        small = cv2.resize(plate, (w // s, h // s), interpolation=cv2.INTER_AREA)
        small_hole = cv2.resize(hole, (w // s, h // s), interpolation=cv2.INTER_NEAREST)
        small_hole = cv2.dilate(small_hole, np.ones((3, 3), np.uint8))
        filled = cv2.inpaint(small, small_hole, 6, cv2.INPAINT_TELEA)
        filled = cv2.GaussianBlur(filled, (0, 0), 2.0)
        up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        # Give the smooth fill the grain of the real camera so it does not look painted.
        grain = np.random.default_rng(7).normal(0, 2.2, up.shape).astype(np.float32)
        up += grain
        m = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
        out = plate.astype(np.float32) * (1 - m) + up * m
        return np.clip(out, 0, 255).astype(np.uint8)
