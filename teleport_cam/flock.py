"""Crows and loose feathers as particles in a 2.5D space.

Screen position is in pixels; `z` is closeness to the camera (0 = at the person's depth, 1 = touching
the lens). A crow's apparent size and speed grow with 1 / (1 - z), so birds flying at the camera swell,
blur and leave the frame the way they do in the reference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .sprites import SpriteBank, blit, prepare

FLAP_HZ = (7.5, 10.5)


def _depth_scale(z: float) -> float:
    return 1.0 / max(1.0 - z, 0.12)


@dataclass
class Crow:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    wingspan: float          # pixels at z = 0
    flap_hz: float
    phase: float
    born: float
    turn: float              # yaw rate of the velocity vector, rad/s
    # Appearing crows follow a fixed path to a target and vanish on arrival.
    path: tuple | None = None   # (p0, p1, p2, t_start, t_end) quadratic Bezier in (x, y, z)
    alive: bool = True
    grow: float = 0.18       # seconds to unfold from the body to full size

    def update(self, t: float, dt: float, rng: np.random.Generator) -> None:
        if self.path is not None:
            p0, p1, p2, t0, t1 = self.path
            u = (t - t0) / max(t1 - t0, 1e-3)
            if u >= 1.0:
                self.alive = False
                return
            u = max(u, 0.0)
            pos = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2
            vel = (2 * (1 - u) * (p1 - p0) + 2 * u * (p2 - p1)) / max(t1 - t0, 1e-3)
            self.x, self.y, self.z = pos
            self.vx, self.vy, self.vz = vel
            return
        age = t - self.born
        # Bank and climb: the velocity vector slowly turns; birds lift and accelerate as they escape.
        c, s = math.cos(self.turn * dt), math.sin(self.turn * dt)
        self.vx, self.vy = self.vx * c - self.vy * s, self.vx * s + self.vy * c
        self.vy -= 140.0 * dt
        boost = 1.0 + 0.9 * dt if age < 1.2 else 1.0
        self.vx *= boost
        self.vy *= boost
        k = _depth_scale(self.z)
        self.x += self.vx * k * dt
        self.y += self.vy * k * dt
        self.z = min(self.z + self.vz * dt, 0.9)

    def draw(self, canvas: np.ndarray, bank: SpriteBank, t: float, dt: float, grade: np.ndarray,
             shutter: float = 0.5) -> None:
        k = _depth_scale(self.z)
        age = t - self.born
        unfold = 1.0 if self.path is not None else min(1.0, 0.35 + 0.65 * age / self.grow)
        if self.path is not None:
            # Shrink into the body over the last part of the path.
            p0, p1, p2, t0, t1 = self.path
            u = (t - t0) / max(t1 - t0, 1e-3)
            unfold = min(1.0, 0.35 + 0.65 * (1 - u) / 0.25) if u > 0.75 else 1.0
        span = self.wingspan * k * unfold
        # Sprite direction from the 3D velocity: 0 right, 90 away, 180 left, 270 towards the camera.
        vz_px = self.vz * 900.0
        yaw = math.degrees(math.atan2(-vz_px, self.vx)) % 360
        elevation = 35 if self.vy < -0.15 * (abs(self.vx) + 1) or self.y < canvas.shape[0] * 0.55 else 0
        frame = int((t * self.flap_hz + self.phase) * bank.frames) % bank.frames
        sprite = bank.crow(elevation, bank.nearest_yaw(yaw), frame, span)
        horizontal = abs(self.vx) / (math.hypot(self.vx, vz_px) + 1e-3)
        tilt = -math.degrees(math.atan2(-self.vy, abs(self.vx) + 1e-3)) * horizontal
        tilt = max(-35.0, min(35.0, tilt)) * (1 if self.vx >= 0 else -1)
        speed = math.hypot(self.vx, self.vy) * k
        blur = min(speed * dt * shutter, 28.0)
        angle = -math.degrees(math.atan2(self.vy, self.vx))
        defocus = max(0.0, (k - 2.2) * 1.6)
        opacity = min(1.0, max(age, 0.0) / 0.06) if self.path is None else 1.0
        blit(canvas, prepare(sprite, tilt, blur, angle, defocus, opacity), self.x, self.y, grade)

    def offscreen(self, w: int, h: int) -> bool:
        m = self.wingspan * _depth_scale(self.z)
        return self.x < -m or self.x > w + m or self.y < -m or self.y > h + m or self.z >= 0.89


@dataclass
class Feather:
    x: float
    y: float
    vx: float
    vy: float
    angle: float
    spin: float
    size: float
    index: int
    born: float
    life: float
    sway: float = field(default=0.0)

    def update(self, t: float, dt: float) -> None:
        drag = math.exp(-2.4 * dt)
        self.vx *= drag
        self.vy = self.vy * drag + 90.0 * dt
        sway = math.sin((t - self.born) * 3.1 + self.sway) * 40.0
        self.x += (self.vx + sway) * dt
        self.y += self.vy * dt
        self.angle += self.spin * dt

    def draw(self, canvas: np.ndarray, bank: SpriteBank, t: float, grade: np.ndarray) -> None:
        age = t - self.born
        fade = min(1.0, age / 0.1) * min(1.0, max(0.0, (self.life - age) / 0.6))
        if fade <= 0:
            return
        s = bank.feather(self.index, int(self.size))
        blit(canvas, prepare(s, self.angle, 0, 0, 0.0, fade), self.x, self.y, grade * 0.7)


class Flock:
    def __init__(self, bank: SpriteBank, seed: int | None = None):
        self.bank = bank
        self.crows: list[Crow] = []
        self.feathers: list[Feather] = []
        self.rng = np.random.default_rng(seed)

    def clear(self) -> None:
        self.crows.clear()
        self.feathers.clear()

    @property
    def active(self) -> bool:
        return bool(self.crows or self.feathers)

    def burst(self, points: np.ndarray, centre: np.ndarray, t: float, wingspan: float) -> None:
        """Spawns one escaping crow per point; they fly outward from `centre`, mostly up and sideways."""
        rng = self.rng
        for px, py in points:
            d = np.array([px, py], np.float32) - centre
            n = float(np.linalg.norm(d))
            d = d / n if n > 1 else np.array([rng.uniform(-1, 1), -1.0], np.float32)
            ang = math.atan2(d[1], d[0]) + rng.normal(0, 0.45)
            ang = ang - 0.35 * math.cos(ang) * (1 if math.sin(ang) > 0 else 0.3)  # pull downward ones up
            speed = rng.uniform(260, 620)
            vx, vy = math.cos(ang) * speed, math.sin(ang) * speed - rng.uniform(60, 220)
            towards = rng.random() < 0.28
            vz = rng.uniform(0.35, 0.8) if towards else rng.uniform(-0.12, 0.18)
            self.crows.append(Crow(
                x=float(px), y=float(py), z=0.0, vx=vx, vy=vy, vz=vz,
                wingspan=wingspan * rng.uniform(0.7, 1.25), flap_hz=rng.uniform(*FLAP_HZ),
                phase=rng.random(), born=t, turn=rng.normal(0, 0.6)))

    def converge(self, targets: np.ndarray, arrivals: np.ndarray, t: float, wingspan: float,
                 frame_size: tuple[int, int]) -> None:
        """Spawns crows that fly in from outside and land on `targets` at the given arrival times."""
        w, h = frame_size
        rng = self.rng
        for (tx, ty), arrive in zip(targets, arrivals):
            flight = rng.uniform(0.75, 1.2)
            start = max(t, arrive - flight)
            ang = rng.uniform(-math.pi * 0.95, -math.pi * 0.05) if rng.random() < 0.8 else rng.uniform(0, math.pi)
            dist = rng.uniform(0.45, 0.8) * max(w, h)
            z0 = rng.uniform(0.45, 0.75) if rng.random() < 0.3 else rng.uniform(-0.1, 0.15)
            p0 = np.array([tx + math.cos(ang) * dist, ty + math.sin(ang) * dist * 0.7, z0])
            p2 = np.array([tx, ty, 0.0])
            bend = rng.normal(0, 0.25) * dist
            p1 = (p0 + p2) / 2 + np.array([-math.sin(ang) * bend, math.cos(ang) * bend, 0.0])
            c = Crow(x=p0[0], y=p0[1], z=z0, vx=0, vy=0, vz=0,
                     wingspan=wingspan * rng.uniform(0.7, 1.25), flap_hz=rng.uniform(*FLAP_HZ),
                     phase=rng.random(), born=start, turn=0.0, path=(p0, p1, p2, start, max(arrive, start + 0.2)))
            self.crows.append(c)

    def shed(self, points: np.ndarray, t: float, size: float) -> None:
        rng = self.rng
        for px, py in points:
            self.feathers.append(Feather(
                x=float(px), y=float(py), vx=rng.normal(0, 160), vy=rng.uniform(-260, -40),
                angle=rng.uniform(0, 360), spin=rng.normal(0, 240), size=size * rng.uniform(0.6, 1.3),
                index=int(rng.integers(len(self.bank.feathers))), born=t, life=rng.uniform(1.4, 2.6),
                sway=rng.uniform(0, 6.28)))

    def step(self, canvas: np.ndarray, t: float, dt: float, grade: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        for f in self.feathers:
            f.update(t, dt)
        self.feathers = [f for f in self.feathers if t - f.born < f.life and f.y < h + 50]
        for f in self.feathers:
            f.draw(canvas, self.bank, t, grade)
        for c in self.crows:
            if t >= c.born:
                c.update(t, dt, self.rng)
        self.crows = [c for c in self.crows if c.alive and not (c.path is None and c.offscreen(w, h))]
        # Far birds first, near (bigger) birds on top.
        for c in sorted(self.crows, key=lambda c: c.z):
            if t >= c.born:
                c.draw(canvas, self.bank, t, dt, grade)
