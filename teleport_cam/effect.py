"""The crow teleport: the person bursts into crows and vanishes, and later reassembles from them.

States: PRESENT -> VANISHING -> ABSENT -> APPEARING -> PRESENT.

The person dissolves along a field that mixes distance from the burst point (the hands) with smooth
noise, so the body breaks up from the seal outward in ragged patches. Just before a patch goes it turns
feather-black; when it goes, crows and feathers are spawned from exactly those pixels. While ABSENT the
person is erased from the live picture with the learned empty-room plate.
"""
from __future__ import annotations

import enum
import math

import cv2
import numpy as np

from .flock import Flock
from .sprites import SpriteBank

DOWN = 4                  # the dissolve field and spawn bookkeeping run at 1/4 resolution
EDGE = 0.022              # width of the soft cut in field units
BAND = 0.11               # width of the darkening band ahead of the cut


class State(enum.Enum):
    PRESENT = "present"
    VANISHING = "vanishing"
    ABSENT = "absent"
    APPEARING = "appearing"


def _smooth_noise(h: int, w: int, rng: np.random.Generator, cells=(48, 22, 9)) -> np.ndarray:
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for cell in cells:
        gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
        g = rng.random((gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    out /= total
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _bbox(mask: np.ndarray, margin: int):
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    h, w = mask.shape
    return (max(rows[0] - margin, 0), min(rows[-1] + margin + 1, h),
            max(cols[0] - margin, 0), min(cols[-1] + margin + 1, w))


def erase_matte(alpha: np.ndarray) -> np.ndarray:
    """A matte that over-covers the person, so no fringe of hair or motion blur survives the erase.
    Over-erasing is harmless: the plate holds the same empty room there."""
    h, w = alpha.shape
    small = cv2.resize(alpha, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((6, 6), np.uint8))
    small = cv2.GaussianBlur(small, (0, 0), 2)
    grown = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(alpha, np.minimum(grown * 1.8, 1.0))


def _ease_vanish(u: float) -> float:
    # Fast start (the burst), long tail for the last patches.
    return 1 - (1 - min(max(u, 0.0), 1.0)) ** 1.8


class CrowTeleport:
    def __init__(self, bank: SpriteBank, vanish: float = 1.7, appear: float = 1.5,
                 crows: int = 120, feathers: int = 36, seed: int | None = None):
        self.bank = bank
        self.flock = Flock(bank, seed)
        self.rng = np.random.default_rng(seed)
        self.vanish_time, self.appear_time = vanish, appear
        self.total_crows, self.total_feathers = crows, feathers
        self.state = State.PRESENT
        self._t0 = 0.0
        self._field: np.ndarray | None = None
        self._prev_gone: np.ndarray | None = None
        self._budget = (0.0, 0.0)
        self._area = 1.0
        self._centre = np.zeros(2, np.float32)
        self._wingspan = 80.0

    # --- control -----------------------------------------------------------------------------------
    def trigger(self, t: float, alpha: np.ndarray, focus: np.ndarray | None = None) -> None:
        if self.state == State.PRESENT:
            self._start(t, alpha, focus, State.VANISHING)
        elif self.state == State.ABSENT:
            self._start(t, alpha, focus, State.APPEARING)

    @property
    def busy(self) -> bool:
        return self.state in (State.VANISHING, State.APPEARING) or self.flock.active

    def _start(self, t: float, alpha: np.ndarray, focus: np.ndarray | None, state: State) -> None:
        h, w = alpha.shape
        sh, sw = h // DOWN, w // DOWN
        a = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        person = a > 0.5
        if person.sum() < 50:
            return
        ys, xs = np.nonzero(person)
        if focus is None:
            # Default burst point: the chest, a third of the way down the person's silhouette.
            focus = np.array([np.median(xs), ys.min() + 0.45 * (ys.max() - ys.min())], np.float32) * DOWN
        self._centre = np.asarray(focus, np.float32)
        fx, fy = self._centre / DOWN
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        dist = np.hypot(xx - fx, (yy - fy) * 0.9)
        dist /= max(np.percentile(dist[person], 98), 1.0)
        noise = _smooth_noise(sh, sw, self.rng)
        fine = _smooth_noise(sh, sw, self.rng, cells=(5, 2))
        # Coarse noise breaks the body into patches; fine noise makes every cut ragged like plumage.
        field = 0.45 * dist + 0.4 * noise + 0.15 * fine
        # Normalise over the person so progress 0..1 sweeps the whole body evenly.
        lo, hi = np.percentile(field[person], 1), np.percentile(field[person], 99.5)
        self._field = np.clip((field - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
        self._field_full = cv2.resize(self._field, (w, h), interpolation=cv2.INTER_LINEAR)
        grain = _smooth_noise(h // 2, w // 2, self.rng, cells=(3, 1))
        self._grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)
        self._area = float(person.sum())
        self._person = person
        height = (ys.max() - ys.min()) * DOWN
        self._wingspan = float(np.clip(height * 0.2, 50, 190))
        self._budget = (float(self.total_crows), float(self.total_feathers))
        self._t0 = t
        self.state = state
        if state == State.VANISHING:
            self._prev_gone = np.zeros((sh, sw), bool)
        else:
            self._schedule_arrivals(t, person)

    def _progress(self, t: float) -> float:
        if self.state == State.VANISHING:
            return -BAND + (1 + BAND + EDGE) * _ease_vanish((t - self._t0) / self.vanish_time)
        if self.state == State.APPEARING:
            u = min(max((t - self._t0) / self.appear_time, 0.0), 1.0)
            # Reverse: the body comes back from the outside in, last patch at the seal.
            return (1 + EDGE) - (1 + BAND + EDGE) * (u ** 1.4)
        return 1 + EDGE if self.state == State.ABSENT else -BAND

    def _schedule_arrivals(self, t: float, person: np.ndarray) -> None:
        ys, xs = np.nonzero(person)
        n = min(self.total_crows, len(xs))
        pick = self.rng.choice(len(xs), n, replace=False)
        pts = np.stack([xs[pick], ys[pick]], 1).astype(np.float32)
        f = self._field[ys[pick], xs[pick]]
        # A patch at field value f reappears when progress drops below it: solve the ease for u.
        u = np.clip(((1 + EDGE) - f) / (1 + BAND + EDGE), 0, 1) ** (1 / 1.4)
        arrivals = t + 0.25 + u * self.appear_time * 0.92
        jitter = self.rng.uniform(-0.5, 0.5, pts.shape) * DOWN
        self.flock.converge(pts * DOWN + jitter + DOWN / 2, arrivals, t, self._wingspan,
                            (person.shape[1] * DOWN, person.shape[0] * DOWN))
        self._t0 = t + 0.25    # the body starts returning once the first birds are close

    # --- per frame ---------------------------------------------------------------------------------
    def render(self, frame: np.ndarray, alpha: np.ndarray, plate: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Returns the output frame (uint8 BGR). Only the region around the person is composited in
        float; crows and feathers are blended straight into the uint8 frame, one sprite at a time."""
        if self.state == State.PRESENT and not self.flock.active:
            return frame
        out = frame.copy()
        if self.state in (State.ABSENT, State.VANISHING, State.APPEARING):
            a = erase_matte(alpha)
            roi = _bbox(a > 0.002, margin=8)
            if roi is not None:
                y0, y1, x0, x1 = roi
                f, p = frame[y0:y1, x0:x1], plate[y0:y1, x0:x1]
                ar = np.ascontiguousarray(a[y0:y1, x0:x1])
                if self.state == State.ABSENT:
                    out[y0:y1, x0:x1] = cv2.blendLinear(f, p, 1.0 - ar, ar)
                else:
                    out[y0:y1, x0:x1] = self._dissolve(f, p, ar, alpha[y0:y1, x0:x1], (y0, y1, x0, x1), t)
            if self.state == State.VANISHING:
                self._spawn(self._progress(t), t)
        self.flock.step(out, t, dt, self._grade(frame))
        if self.state == State.VANISHING and t - self._t0 >= self.vanish_time:
            self.state = State.ABSENT
        elif self.state == State.APPEARING and t - self._t0 >= self.appear_time:
            self.state = State.PRESENT
        return out

    def _dissolve(self, f: np.ndarray, p: np.ndarray, a: np.ndarray, alpha: np.ndarray, roi, t: float) -> np.ndarray:
        """f, p: uint8 frame and plate crops; a: erase matte, alpha: tight matte. Returns uint8."""
        y0, y1, x0, x1 = roi
        prog = self._progress(t)
        # The masks are smooth, so they are computed at half resolution and scaled up.
        h, w = y1 - y0, x1 - x0
        hs = (max(1, w // 2), max(1, h // 2))
        field = cv2.resize(self._field_full[y0:y1, x0:x1], hs, interpolation=cv2.INTER_AREA)
        grain = cv2.resize(self._grain[y0:y1, x0:x1], hs, interpolation=cv2.INTER_AREA)
        keep = _smoothstep(prog, prog + EDGE, field)                    # 0 = gone
        dark = 1 - _smoothstep(prog + EDGE, prog + EDGE + BAND, field)  # 1 right at the cut
        d = (dark * keep * (0.55 + 0.45 * grain)) ** 1.2
        keep = cv2.resize(keep, (w, h), interpolation=cv2.INTER_LINEAR)
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR) * alpha
        # Feather-black: near-neutral black that keeps a trace of the original shading.
        lum = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        black = cv2.merge([cv2.convertScaleAbs(lum, alpha=k, beta=c) for k, c in ((0.08, 12.7), (0.07, 11.5), (0.065, 12.2))])
        darkened = cv2.blendLinear(f, black, 1.0 - d, d)
        gone = np.ascontiguousarray(a * (1 - keep))
        return cv2.blendLinear(darkened, p, 1.0 - gone, gone)

    def _spawn(self, prog: float, t: float) -> None:
        gone = (self._field < prog) & self._person
        person_now = gone & ~self._prev_gone
        self._prev_gone |= gone
        ys, xs = np.nonzero(person_now)
        if len(xs) == 0:
            return
        share = len(xs) / self._area
        crows_left, feathers_left = self._budget
        n_crows = min(int(round(share * self.total_crows + self.rng.random() - 0.5)), int(crows_left), len(xs))
        n_feathers = min(int(round(share * self.total_feathers + self.rng.random() - 0.5)), int(feathers_left))
        if n_crows > 0:
            pick = self.rng.choice(len(xs), n_crows, replace=False)
            pts = np.stack([xs[pick], ys[pick]], 1) * DOWN + DOWN / 2
            self.flock.burst(pts.astype(np.float32), self._centre, t, self._wingspan)
        if n_feathers > 0:
            pick = self.rng.choice(len(xs), n_feathers, replace=True)
            pts = np.stack([xs[pick], ys[pick]], 1) * DOWN + DOWN / 2
            self.flock.shed(pts.astype(np.float32), t, self._wingspan * 0.28)
        self._budget = (crows_left - max(n_crows, 0), feathers_left - max(n_feathers, 0))

    @staticmethod
    def _grade(frame: np.ndarray) -> np.ndarray:
        """Matches sprite exposure and white balance to the room."""
        mean = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).reshape(-1, 3).mean(axis=0) / 255.0
        level = float(np.clip(mean.mean() / 0.45, 0.6, 1.4))
        tint = mean / max(mean.mean(), 1e-3)
        return (level * (0.75 + 0.25 * tint)).astype(np.float32)
