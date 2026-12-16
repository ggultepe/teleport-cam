#!/usr/bin/env bash
# One-step setup and start: creates .venv with uv, installs the packages, downloads and verifies the
# two models from their official sources, then starts teleport-cam with any arguments you pass.
#   ./run.sh                 webcam -> OBS Virtual Camera, with a preview window
#   ./run.sh --camera 1      another camera
set -euo pipefail
cd "$(dirname "$0")"
# Trust the system certificate store (macOS keychain) instead of uv's bundled list, so downloads work
# behind company proxies that re-sign HTTPS with their own root certificate.
export UV_SYSTEM_CERTS=1

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it (no admin rights needed) with:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "then open a new terminal and run ./run.sh again."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
fi
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  uv pip install --python .venv -r requirements.txt
  touch .venv/.installed
fi

fetch() {  # url file sha256
  local url="$1" file="models/$2" sum="$3"
  if [ -f "$file" ] && echo "$sum  $file" | shasum -a 256 -c - >/dev/null 2>&1; then return; fi
  mkdir -p models
  echo "downloading $2"
  curl -fL --progress-bar -o "$file.part" "$url"
  if ! echo "$sum  $file.part" | shasum -a 256 -c - >/dev/null 2>&1; then
    echo "checksum mismatch for $2; not using it" >&2; rm -f "$file.part"; exit 1
  fi
  mv "$file.part" "$file"
}
fetch https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx \
  rvm_mobilenetv3_fp32.onnx 88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828
fetch https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
  hand_landmarker.task fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1

exec .venv/bin/python -m teleport_cam "$@"
