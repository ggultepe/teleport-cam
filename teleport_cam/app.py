"""teleport-cam: webcam -> crow teleport effect -> OBS Virtual Camera -> Teams.

Live:      python -m teleport_cam                     (built-in camera, sends to the OBS virtual camera)
Offline:   python -m teleport_cam --input clip.mp4 --output out.mp4 --trigger-at 2.0 5.5

Keys in the preview window: Space = teleport, B = take a clean plate (3 s countdown, step out of
frame), H = hide/show the HUD, Q or Esc = quit. The hand seal (both hands pressed together, fingers up)
does the same as Space.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .background import BackgroundModel
from .effect import CrowTeleport, State
from .gesture import AsyncSealDetector, SealDetector
from .matting import PersonMatter
from .sprites import SpriteBank

ROOT = Path(__file__).resolve().parent.parent
PLATES = Path.home() / ".teleport-cam"
PREVIEW_WIDTH = 960   # preview only; the virtual camera always gets the full frame


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="teleport-cam", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="auto",
                    help="camera index or part of its name, e.g. 'MacBook' (default: the built-in camera)")
    ap.add_argument("--input", type=Path, help="read a video file instead of the webcam")
    ap.add_argument("--output", type=Path, help="write the result to a video file")
    ap.add_argument("--trigger-at", type=float, nargs="*", default=[], help="(file input) teleport at these seconds")
    ap.add_argument("--clean-plate-at", type=float, help="(file input) take the clean plate at this second")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--matte-width", type=int, default=640, help="matting resolution (lower = faster)")
    ap.add_argument("--no-vcam", action="store_true", help="do not send to the virtual camera")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seed", type=int)
    return ap.parse_args(argv)


def open_vcam(w: int, h: int, fps: int):
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                  backend="obs" if sys.platform == "darwin" else None)
        print(f"virtual camera: {cam.device}")
        return cam
    except Exception as exc:  # noqa: BLE001 - tell the user why and keep the preview running
        print(f"virtual camera unavailable ({exc}).\n"
              "  macOS: install OBS Studio, open it once, click 'Start Virtual Camera', approve the camera\n"
              "  extension in System Settings > General > Login Items & Extensions, then stop it in OBS.")
        return None


class MattedSource:
    """Reads frames and mattes them. Live, this runs on its own thread one frame ahead of the
    compositor (newest frame wins), so matting and compositing overlap."""

    def __init__(self, cap, matter: PersonMatter, size: tuple[int, int], live: bool, fps: float):
        self._cap, self._matter, self._size, self._live, self._fps = cap, matter, size, live, fps
        self._idx = 0
        self._t0 = time.monotonic()
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = False
        if live:
            threading.Thread(target=self._run, name="matte", daemon=True).start()

    def _read(self):
        ok, frame = self._cap.read()
        if not ok:
            return None
        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        t = time.monotonic() - self._t0 if self._live else self._idx / self._fps
        self._idx += 1
        return frame, self._matter(frame), t

    def _run(self) -> None:
        while not self._stop:
            item = self._read()
            if item is None:
                time.sleep(0.01)
                continue
            try:
                self._queue.get_nowait()   # drop a frame the compositor has not taken yet
            except queue.Empty:
                pass
            self._queue.put(item)

    def next(self):
        if not self._live:
            return self._read()
        return self._queue.get()

    def stop(self) -> None:
        self._stop = True


SKIP_CAMERAS = ("obs", "virtual")   # our own output: reading it back would loop the picture
PREFER_CAMERAS = ("macbook", "facetime", "built-in", "integrated")


def list_cameras() -> list[tuple[int, str]]:
    """(index, name) of the cameras OpenCV can open, in its own index order (empty if it cannot tell)."""
    try:
        devices = cv2.videoio_registry.enumerateDevices(cv2.CAP_ANY)
    except (AttributeError, cv2.error):
        return []
    seen, out = set(), []
    for d in devices:
        if d.cam_idx not in seen:
            seen.add(d.cam_idx)
            out.append((int(d.cam_idx), d.cam_name or f"camera {d.cam_idx}"))
    return out


def pick_camera(choice: str) -> tuple[int, str]:
    """Resolve --camera to (index, name). 'auto' takes the built-in camera and never the OBS virtual
    camera; Continuity Camera (an iPhone) is only used when nothing else is there or when asked for."""
    cams = list_cameras()
    if cams:
        print("cameras: " + ", ".join(f"{i}: {n}" for i, n in cams))
    if choice.isdigit():
        idx = int(choice)
        return idx, dict(cams).get(idx, f"camera {idx}")
    if choice != "auto":
        for i, n in cams:
            if choice.lower() in n.lower():
                return i, n
        raise SystemExit(f"no camera matches '{choice}'")
    usable = [(i, n) for i, n in cams if not any(k in n.lower() for k in SKIP_CAMERAS)]
    for i, n in usable:
        if any(k in n.lower() for k in PREFER_CAMERAS):
            return i, n
    return usable[0] if usable else (0, "camera 0")


def label(img: np.ndarray, text: str, org: tuple[int, int], scale: float, color, weight: int = 1) -> None:
    """Text with a dark outline. The outline is the same glyphs shifted around, not a thicker stroke:
    since OpenCV 5 the stroke thickness also changes letter widths, so a thick outline drifts off the text."""
    x, y = org
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), weight,
                            cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def hud(img: np.ndarray, effect: CrowTeleport, seal: SealDetector, bg: BackgroundModel, fps: float,
        countdown: float | None) -> np.ndarray:
    out = img.copy()
    lines = [f"{effect.state.value}  seal {seal.score:.2f}  room {bg.coverage * 100:.0f}%  {fps:.0f} fps",
             "space teleport | b clean plate | h hud | q quit"]
    for i, s in enumerate(lines):
        label(out, s, (12, 28 + 26 * i), 0.7, (240, 240, 240))
    for hand in seal.hands:
        for x, y in hand:
            cv2.circle(out, (int(x), int(y)), 3, (80, 220, 80), -1)
    if countdown is None and not bg.complete:
        s = "room not fully known: press B and step out of frame for a clean vanish"
        label(out, s, (12, out.shape[0] - 18), 0.7, (80, 200, 255))
    if countdown is not None:
        s = f"step out of frame: {countdown:.0f}" if countdown > 0.5 else \
            ("hold on, capturing the room" if bg.capturing else "step fully out of the camera view (B: cancel)")
        tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0][0]
        label(out, s, ((out.shape[1] - tw) // 2, out.shape[0] // 2), 1.2, (255, 255, 255), 2)
        if countdown <= 0.5 and bg.clean_status:
            tw = cv2.getTextSize(bg.clean_status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0]
            label(out, bg.clean_status, ((out.shape[1] - tw) // 2, out.shape[0] // 2 + 40), 0.7, (200, 230, 255))
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    W, H = args.width, args.height
    live = args.input is None
    cam_idx, cam_name = pick_camera(args.camera) if live else (0, "")
    if live:
        print(f"using camera {cam_idx}: {cam_name}  (choose another with --camera <index or name>)")
    cap = cv2.VideoCapture(cam_idx if live else str(args.input))
    if live:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        print("could not open the camera. macOS: allow camera access for your terminal in "
              "System Settings > Privacy & Security > Camera.")
        return 1
    fps = args.fps if live else (cap.get(cv2.CAP_PROP_FPS) or args.fps)

    matter = PersonMatter(ROOT / "models" / "rvm_mobilenetv3_fp32.onnx", width=args.matte_width)
    print(f"matting on {matter.provider}")
    detector = SealDetector(ROOT / "models" / "hand_landmarker.task")
    seal = AsyncSealDetector(detector) if live else None
    bank = SpriteBank(ROOT / "assets" / "crows")
    effect = CrowTeleport(bank, seed=args.seed)
    bg = BackgroundModel()
    vcam = None if (args.no_vcam or not live) else open_vcam(W, H, int(fps))
    writer = None
    if args.output:
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    triggers = sorted(args.trigger_at)
    show_hud, plate_at = True, (None if live else args.clean_plate_at)
    cam_key = "".join(c if c.isalnum() else "_" for c in cam_name.lower()).strip("_") or f"cam{cam_idx}"
    plate_file = PLATES / f"plate_{cam_key}_{W}x{H}.png"
    restore_tried = False
    source = MattedSource(cap, matter, (W, H), live, fps)
    last, meter = None, 0.0
    try:
        while True:
            item = source.next()
            if item is None:
                break
            frame, alpha, t = item
            dt = 1.0 / fps if last is None or not live else max(1e-3, min(t - last, 0.1))
            last = t
            if plate_at is not None and t >= plate_at:
                if bg.capture_clean(frame, alpha, frames=max(5, int(fps))):   # ~1 s of empty room
                    plate_at = None
                    print("clean plate captured")
                    if live:
                        bg.save(plate_file)
                elif live and int(t) != int(t - dt):
                    print(f"empty-room plate: waiting ({bg.clean_status})")
            if live and not restore_tried and t > 1.0:
                restore_tried = True
                if bg.restore(plate_file, frame, alpha):
                    print(f"empty-room plate restored from {plate_file}")
            bg.update(frame, alpha)

            if seal is not None:
                seal.submit(frame, t)
                fire = seal.poll()
            else:
                fire = detector(frame, t)
            while triggers and t >= triggers[0]:
                triggers.pop(0)
                fire = True
            if fire and not (effect.state in (State.VANISHING, State.APPEARING)):
                focus = None
                hands = detector.hands
                if len(hands) == 2:
                    focus = 0.5 * (hands[0][8] + hands[1][8])
                effect.trigger(t, alpha, focus)

            out = effect.render(frame, alpha, bg.plate(frozen=effect.busy), t, dt)
            if vcam is not None:
                vcam.send(out)
            if writer is not None:
                writer.write(out)

            if not args.no_preview:
                meter = 0.9 * meter + 0.1 * (1.0 / dt)
                countdown = None if plate_at is None else plate_at - t
                view = hud(out, effect, detector, bg, meter, countdown) if show_hud else out
                if view.shape[1] > PREVIEW_WIDTH:   # an oversized window gets rescaled by macOS and ghosts
                    view = cv2.resize(view, (PREVIEW_WIDTH, view.shape[0] * PREVIEW_WIDTH // view.shape[1]),
                                      interpolation=cv2.INTER_AREA)
                cv2.imshow("teleport-cam", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" ") and effect.state not in (State.VANISHING, State.APPEARING):
                    effect.trigger(t, alpha)
                if key == ord("b"):
                    plate_at = t + 3.0 if plate_at is None else None   # B again while waiting cancels
                if key == ord("h"):
                    show_hud = not show_hud
    finally:
        source.stop()
        time.sleep(0.05)
        cap.release()
        (seal or detector).close()
        if writer is not None:
            writer.release()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
