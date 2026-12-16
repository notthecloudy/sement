#!/usr/bin/env bash
# Build the production stdio sidecar (PyInstaller onedir) into the Tauri
# resources tree: apps/desktop/src-tauri/resources/sidecar/sidecar
#
# Packaging measurement (2026-12-15, this host, --exclude-module torch et al.):
#   onedir : 334 MB on disk, cold handshake ~0.42 s (3 runs: 421-428 ms)
#   onefile: 124 MB single file, cold handshake ~1.6 s (1572-1646 ms)
# Onedir wins: the shell respawns the sidecar on every workspace change and
# onefile pays temp-extraction on each spawn. Bundle as a RESOURCE dir and
# spawn <resource_dir>/sidecar/sidecar (see src-tauri/src/main.rs).
# Base bundle excludes torch/diffusers/transformers: frozen capabilities
# honestly report lama-onnx/sd-inpaint/grounding-sam = missing_weights,
# manual/classical-telea/core-color/core-warp = available.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RES="$ROOT/apps/desktop/src-tauri/resources"
DIST="$RES/.sidecar-build-dist"
WORK="$RES/.sidecar-build-work"

rm -rf "$DIST" "$WORK" "$RES/sidecar"
uv run --project "$ROOT" --with pyinstaller \
  python -m PyInstaller --noconfirm --clean --onedir --name sidecar \
  --paths "$ROOT/src" \
  --exclude-module torch --exclude-module torchvision \
  --exclude-module diffusers --exclude-module transformers \
  --exclude-module accelerate \
  --distpath "$DIST" --workpath "$WORK" \
  "$ROOT/apps/desktop/scripts/sidecar_entry.py"

mkdir -p "$RES"
mv "$DIST/sidecar" "$RES/sidecar"
rm -rf "$DIST" "$WORK"
echo "sidecar built: $RES/sidecar/sidecar ($(du -sh "$RES/sidecar" | cut -f1))"
