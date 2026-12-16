"""Learns the empty room so the person can be erased from the live picture.

Every third frame, pixels the matte calls background and that are not moving are blended into a running
plate (a body the matte lags behind is moving, so it never gets in). Pixels that have never
been seen (behind the person, who has not moved) are filled by inpainting at low resolution. A clean
plate taken while the user is out of frame replaces the learned one and is still refreshed around them,
so lighting changes in the room keep up.
"""
from __future__ import annotations

import warnings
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
        self._clean_frames: list = []
        self._clean_count = 0
        self._clean_ref: np.ndarray | None = None
        self.clean_status = ""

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
            d = g - self._prev_small
            d -= float(np.median(d))   # a global brightness step (exposure, lamp flicker) is not motion
            motion = cv2.dilate(cv2.GaussianBlur(np.abs(d), (0, 0), 2.0),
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

    def capture_clean(self, frame: np.ndarray, alpha: np.ndarray | None = None, frames: int = 30,
                      samples: int = 9) -> bool:
        """Call once per frame after asking the user to leave. Collects frames while nobody is in the
        picture and returns True after `frames` of them in a row; the plate is then the per-pixel median of
        `samples` frames spread over that time, skipping pixels the matte calls person. The median drops
        whatever is only there briefly (a swivel chair still rocking, the matte missing someone for a
        frame) and the camera noise. Someone clearly in the picture restarts the wait."""
        person = 0.0 if alpha is None else float((alpha > 0.5).mean())
        static_shape = False
        if person > 0.01:
            # Something the matte calls a person is there. An empty office chair often is one (headrest and
            # back look like head and shoulders). Nobody can hold perfectly still for two seconds, a chair
            # can: if the shape has not changed at all since it was first seen, it is part of the room.
            g = self._gray_small(frame, 160, 90)
            m = cv2.resize(alpha, (160, 90), interpolation=cv2.INTER_AREA) > 0.5
            if self._clean_ref is None or not m.any():
                self._clean_ref = g
                self._clean_frames.clear()
                self._clean_count = 0
                self.clean_status = f"someone in view ({person * 100:.0f}% of the picture)"
                return False
            gain = float(np.median((g + 1.0) / (self._clean_ref + 1.0)))   # exposure / lamp flicker is
            d = np.abs(g - self._clean_ref * gain)[m]                         # not movement
            # Measured on a user sitting quietly: over 2 s the 99th percentile change inside them is 28-66
            # grey levels; a chair stays within the camera noise (a few levels).
            if float(d.mean()) > 1.5 or float(np.percentile(d, 99)) > 8.0:
                self._clean_ref = g
                self._clean_frames.clear()
                self._clean_count = 0
                self.clean_status = f"someone in view ({person * 100:.0f}% of the picture, moving)"
                return False
            static_shape = True
            frames *= 2   # be sure it is really not a person sitting still
            self.clean_status = f"a still person-like shape ({person * 100:.0f}%): taking it as part of the room"
        else:
            self._clean_ref = None
            self.clean_status = "room empty"
        self._clean_count += 1
        step = max(1, frames // samples)
        if self._clean_count % step == 1 or step == 1:   # keep only the frames the median will use
            keep_out = None if (alpha is None or static_shape) else (alpha > 0.05).astype(np.uint8)
            self._clean_frames.append((frame.copy(), keep_out))
        if self._clean_count < frames:
            return False
        picked = self._clean_frames[-samples:]
        stack = np.stack([f for f, _ in picked]).astype(np.float32)
        for k, (_, al) in enumerate(picked):
            if al is not None:
                near = cv2.dilate(al, np.ones((25, 25), np.uint8)).astype(bool)
                stack[k][near] = np.nan
        with warnings.catch_warnings():   # all-NaN columns (always behind someone) are expected
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stack, axis=0) if np.isnan(stack).any() else np.median(stack, axis=0)
        known = ~np.isnan(med).any(axis=2)
        plate = self._plate if self._plate is not None else stack[0]
        self._plate = np.where(known[..., None], med, np.nan_to_num(plate)).astype(np.float32)
        self._seen = np.where(known, 1.0, 0.0 if self._seen is None else self._seen).astype(np.float32)
        self._dirty = True
        self._frames_since_fill = 1 << 20
        self._clean_frames.clear()
        self._clean_count = 0
        self._clean_ref = None
        return True

    @property
    def capturing(self) -> int:
        """Frames of empty room counted so far by capture_clean."""
        return self._clean_count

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
