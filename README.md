# teleport-cam

A webcam effect for video calls. Make the hand seal (both hands pressed together, fingers up, in front
of your chest) and your body bursts into a flock of crows that fly off the frame; you vanish from the
picture while the room stays live. Make the seal again and the crows fly back in and reassemble you.
The result goes to the OBS Virtual Camera, which Teams, Zoom and Meet can select as a camera.

Written from scratch; the idea follows the "crow clone" teleport in adamosmanski/Vision (Windows only),
but no code is taken from it.

## How it works

| Stage | Module | What it does |
|---|---|---|
| Matting | `matting.py` | Robust Video Matting (MobileNetV3, ONNX) cuts the person out with hair-level edges; CoreML on Apple Silicon, CPU fallback. |
| Empty room | `background.py` | Learns the room from pixels well away from the person; holes are inpainted. `B` takes a clean plate. |
| Hand seal | `gesture.py` | MediaPipe hand landmarker on its own thread; the seal must be held 0.35 s. |
| Effect | `effect.py`, `flock.py` | The body dissolves from the seal outward along a noise field; each patch turns feather-black, then becomes crows and loose feathers. Crows fly in 2.5D (they grow, blur and defocus as they reach the camera). |
| Sprites | `sprites.py`, `blender/crows.py` | A procedural Blender crow, 12-frame flap cycle x 8 directions x 2 elevations, plus 8 loose feathers. |

## macOS setup

1. Install [OBS Studio](https://obsproject.com) (30 or newer). Open it, click **Start Virtual Camera**,
   approve the camera extension in *System Settings > General > Login Items & Extensions > Camera
   Extensions*, then **Stop Virtual Camera** and quit OBS. This only installs the camera; OBS does not need
   to run afterwards.
2. Install uv (no admin rights needed): `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. In this folder: `./run.sh`. The first run creates `.venv`, installs the packages and downloads the two
   models (checked against their SHA-256). macOS asks to let your terminal use the camera: allow it.
   It uses the built-in camera and never the OBS Virtual Camera; the cameras it found are printed at
   start. Pick another with `./run.sh --camera <index or part of its name>`, e.g. `--camera iPhone`.
4. In Teams: *Settings > Devices > Camera* → **OBS Virtual Camera**.
5. Press `B` in the preview window and step out of the frame within 3 s, leaving your chair where it
   normally stands: this takes the empty-room plate. It waits until nobody has been in the picture for a
   second and takes the per-pixel median of those frames, so a chair still rocking or a frame where the
   matte missed you does not get in. An empty office chair can look like a person to the matte; a
   person-like shape that stays perfectly still for two seconds is taken as part of the room. The
   preview shows why it is still waiting. It is saved in `~/.teleport-cam/` and restored on the
   next start if the camera still sees the same room (lighting may change; a moved camera or another
   room is rejected). Without a plate the part of the room you have never uncovered is inpainted, which
   cannot recover large objects behind you; the HUD warns until the room is fully known.

Keys (preview window focused): `Space` teleport, `B` clean plate, `H` HUD, `Q`/`Esc` quit.

## Offline render (for tuning)

    .venv/bin/python -m teleport_cam --input clip.mp4 --output out.mp4 --trigger-at 2.0 6.0 --no-preview

## Licences

- Robust Video Matting weights: GPL-3.0 (PeterL1n/RobustVideoMatting). Downloaded at setup, not shipped.
- MediaPipe hand landmarker: Apache-2.0.
- Crow sprites: rendered from `blender/crows.py` in this repo.
