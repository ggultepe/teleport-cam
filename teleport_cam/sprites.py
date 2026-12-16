"""Crow and feather sprites (rendered in Blender, see blender/crows.py) and the code that draws them.

Sprites are kept premultiplied in float32. Every draw can scale, tilt, motion-blur and defocus a sprite,
so a crow looks like it was filmed by the same webcam rather than pasted on top.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


def _load_premultiplied(path: Path, desaturate: float = 0.55, darken: float = 0.85) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[2] != 4:
        raise FileNotFoundError(f"RGBA sprite missing: {path}")
    img = img.astype(np.float32) / 255.0
    # The renders carry a slate-blue sheen; on a webcam a crow reads as nearly neutral black.
    grey = img[..., :3].mean(axis=2, keepdims=True)
    img[..., :3] = (img[..., :3] * (1 - desaturate) + grey * desaturate) * darken
    img[..., :3] *= img[..., 3:4]
    return img


class SpriteBank:
    def __init__(self, root: Path):
        manifest = json.loads((root / "manifest.json").read_text())
        self.yaws: list[int] = manifest["yaws"]
        self.elevations: list[int] = manifest["elevations"]
        self.frames: int = manifest["frames_per_cycle"]
        self.size: int = manifest["sprite_size"][0]
        self.wingspan_px: float = manifest["wingspan_px"]
        pattern = manifest["file_pattern"]
        self._crows = {
            (e, y, f): _load_premultiplied(root / pattern.format(elev=e, yaw=y, frame=f))
            for e in self.elevations for y in self.yaws for f in range(self.frames)
        }
        fp = manifest["feathers"]["file_pattern"]
        self.feathers = [_load_premultiplied(root / fp.format(i=i)) for i in range(manifest["feathers"]["count"])]
        self._scaled_cache: dict = {}

    def crow(self, elevation: int, yaw: int, frame: int, wingspan: float) -> np.ndarray:
        """A crow sprite scaled so its full wingspan is `wingspan` pixels (cached in 2 px steps)."""
        scale = min(max(wingspan, 4.0), 520.0) / self.wingspan_px
        px = max(4, int(round(self.size * scale / 2)) * 2)
        key = (elevation, yaw, frame, px)
        hit = self._scaled_cache.get(key)
        if hit is None:
            src = self._crows[(elevation, yaw, frame)]
            interp = cv2.INTER_AREA if px < self.size else cv2.INTER_CUBIC
            hit = cv2.resize(src, (px, px), interpolation=interp)
            if len(self._scaled_cache) > 6000:
                self._scaled_cache.clear()
            self._scaled_cache[key] = hit
        return hit

    def feather(self, index: int, px: int) -> np.ndarray:
        px = max(4, px // 2 * 2)
        key = ("feather", index, px)
        hit = self._scaled_cache.get(key)
        if hit is None:
            hit = cv2.resize(self.feathers[index], (px, px), interpolation=cv2.INTER_AREA)
            self._scaled_cache[key] = hit
        return hit

    def nearest_yaw(self, yaw_deg: float) -> int:
        yaw_deg %= 360
        return min(self.yaws, key=lambda y: min(abs(y - yaw_deg), 360 - abs(y - yaw_deg)))


def prepare(sprite: np.ndarray, tilt_deg: float = 0.0, blur_px: float = 0.0, blur_angle: float = 0.0,
            defocus: float = 0.0, opacity: float = 1.0) -> np.ndarray:
    """Rotates, motion-blurs and defocuses a premultiplied sprite. Pads so nothing is clipped."""
    pad = int(math.ceil(blur_px / 2 + defocus * 3)) + 2
    s = cv2.copyMakeBorder(sprite, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    h, w = s.shape[:2]
    centre = (w / 2, h / 2)
    if blur_px >= 3:
        # Rotate the motion direction onto the x axis, box-blur along x (separable, fast), rotate back
        # with the tilt folded in. Same smear as a line kernel at a fraction of the cost.
        length = int(min(blur_px, 25)) | 1
        to_x = cv2.getRotationMatrix2D(centre, -blur_angle, 1.0)
        s = cv2.warpAffine(s, to_x, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        s = cv2.blur(s, (length, 1), borderType=cv2.BORDER_CONSTANT)
        back = cv2.getRotationMatrix2D(centre, blur_angle + tilt_deg, 1.0)
        s = cv2.warpAffine(s, back, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    elif abs(tilt_deg) > 0.5:
        rot = cv2.getRotationMatrix2D(centre, tilt_deg, 1.0)
        s = cv2.warpAffine(s, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if defocus > 0.4:
        s = cv2.GaussianBlur(s, (0, 0), defocus, borderType=cv2.BORDER_CONSTANT)
    if opacity < 1:
        s = s * opacity
    return s


def blit(canvas: np.ndarray, sprite: np.ndarray, cx: float, cy: float, grade: np.ndarray | None = None) -> None:
    """Composites a premultiplied sprite onto a uint8 BGR canvas, centred at (cx, cy)."""
    sh, sw = sprite.shape[:2]
    H, W = canvas.shape[:2]
    x0, y0 = int(round(cx - sw / 2)), int(round(cy - sh / 2))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    part = sprite[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    rgb, a = part[..., :3], part[..., 3:4]
    if grade is not None:
        rgb = rgb * grade
    region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    region = region * (1.0 - a) + rgb * 255.0
    canvas[cy0:cy1, cx0:cx1] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
