"""Person matting with Robust Video Matting (RVM, MobileNetV3, ONNX).

RVM is recurrent: it carries four hidden states from frame to frame, which keeps the matte stable and
gives hair-level edges. The model runs on CoreML (Apple Silicon) when available, else on the CPU.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def _providers() -> list:
    available = ort.get_available_providers()
    chosen = []
    if "CoreMLExecutionProvider" in available:
        chosen.append(("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}))
    if "CUDAExecutionProvider" in available:
        chosen.append("CUDAExecutionProvider")
    chosen.append("CPUExecutionProvider")
    return chosen


class PersonMatter:
    """Returns a float32 alpha matte (H, W) in 0..1 for each BGR frame."""

    def __init__(self, model: Path, width: int = 640, downsample_ratio: float = 0.4):
        self._model = model
        try:
            self._session = self._open(_providers())
        except Exception as exc:  # noqa: BLE001
            print(f"matting: accelerated session failed ({exc}); using the CPU")
            self._session = self._open(["CPUExecutionProvider"])
        self._width = width
        self._ratio = np.array([downsample_ratio], dtype=np.float32)
        self.reset()

    @staticmethod
    def _options() -> ort.SessionOptions:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return options

    def _open(self, providers) -> ort.InferenceSession:
        return ort.InferenceSession(str(self._model), self._options(), providers=providers)

    @property
    def provider(self) -> str:
        return self._session.get_providers()[0]

    def reset(self) -> None:
        zero = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._state = [zero] * 4

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        mw = min(self._width, w)
        mh = int(round(h * mw / w / 2)) * 2
        small = cv2.resize(frame_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
        src = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        src = src.transpose(2, 0, 1)[None]
        feed = {"src": src, "r1i": self._state[0], "r2i": self._state[1], "r3i": self._state[2],
                "r4i": self._state[3], "downsample_ratio": self._ratio}
        try:
            fgr, pha, *state = self._session.run(None, feed)
        except Exception as exc:  # noqa: BLE001 - CoreML can reject dynamic shapes; the CPU never does
            if self.provider == "CPUExecutionProvider":
                raise
            print(f"matting: {self.provider} failed ({exc}); falling back to the CPU")
            self._session = self._open(["CPUExecutionProvider"])
            fgr, pha, *state = self._session.run(None, feed)
        self._state = state
        alpha = pha[0, 0]
        if (mw, mh) != (w, h):
            # Upscale the matte guided by the full-resolution frame so edges follow the real image.
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
            guide = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            if hasattr(cv2, "ximgproc"):
                alpha = cv2.ximgproc.guidedFilter(guide, alpha, 4, 1e-3)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)
