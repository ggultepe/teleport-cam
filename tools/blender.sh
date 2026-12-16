#!/usr/bin/env bash
# Run a Blender 4.0 Python script headless in Docker, reusing tower-proto's Blender image.
# The repo is mounted at /workspace; paths are repo-relative.
#   tools/blender.sh blender/crows.py [-- args]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="tower-proto/blender:4.0.2-arm64"
SCRIPT="${1:?usage: blender.sh <repo-relative script.py> [-- args]}"; shift
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "missing $IMAGE: run tower-proto/tools/blender.sh once" >&2; exit 1; }
docker run --rm --user "$(id -u):$(id -g)" --env HOME=/home/blender --label teleport-cam.runner=blender \
  --cpus "${BLENDER_CPUS:-12}" \
  --volume "$ROOT:/workspace" --entrypoint timeout "$IMAGE" -k 10 "${BLENDER_TIMEOUT:-3600}" /usr/bin/blender \
  --background --factory-startup --python "/workspace/$SCRIPT" "$@"
