# sement

Offline-first, local-first 2D character image understanding and editing engine,
with CLI, MCP server, and a desktop editor in development.

`sement` analyses an existing raster image (photo, anime, illustration,
3D render, pixel art), builds an editable 2D representation of its
characters and regions, and applies targeted edits while preserving every
pixel outside the declared affected region byte-for-byte.

## Status (honest, measured)

Implemented and tested (212 Python tests, 44 frontend tests):

- **Manual editing workflow (primary):** import image → manual masks →
  refine → recolour/fill/warp previews → commit/reject → undo/redo → export.
  Works with zero AI models installed.
- **Engine:** schema-v2 projects (SQLite + content-addressed blobs),
  hash-chained operation history, preview/commit transactions, project
  lock, `verify`/`gc`, crash-safe writes.
- **Providers (optional, user-installed):** GroundingDINO+SAM2 proposals,
  LaMa inpainting, Stable Diffusion inpainting — all behind a capability
  registry that reports `missing_weights` honestly and never downloads
  implicitly.
- **Desktop (Linux):** Tauri shell + React/WebGL2 editor built and smoked
  on Linux (`.deb` + AppImage). Windows/macOS builds run via GitHub
  Actions but are not yet verified on real installs; builds are unsigned.

Known limitations (see validation reports):

- Automatic part localisation is **39.9% correct** overall (pixel art
  15.6%; left/right limbs unreliable). AI output is proposals-only —
  always inspect and correct before use. Manual selection is first-class.
- Confidence scores are **not calibrated** enough for autonomous edits;
  there is deliberately no auto-apply path.
- Structural warp edits (extend/shorten/move) often leave holes or
  ghosting in vacated areas; previews show the expanded affected region
  and degraded results require explicit confirmation.
- No telemetry, no cloud inference, no weight bundling. Stable Diffusion
  weights are OpenRAIL-M and user-downloaded only (explicit confirm in
  the install flow); all other bundled-candidate weights are Apache-2.0.

## Quickstart (engine / CLI)

Requires Python 3.12 (via [uv](https://docs.astral.sh/uv/)).

```sh
uv sync
uv run python -m sement capabilities
uv run python -m sement init myproj photo.png --kind photo
uv run python -m sement import-masks myproj masks.json
uv run python -m sement recolour myproj --label shirt --target '#8B0000' --preview out.png
uv run python -m sement commit myproj --result <id>   # id printed by preview flows
uv run python -m sement export myproj edited.png
uv run pytest -q
```

## MCP server

```sh
uv run python -m sement.mcp_server --workspace <project-dir>
```

Workspace-confined, structured tools (inspect → analyse proposals →
accept/correct → preview → validate → commit/reject → undo/redo → export).
No shell or arbitrary-filesystem access.

## Desktop editor (development)

```sh
# engine bridge (dev transport)
.venv/bin/python -m sement.dev_bridge --workspace <project-dir>
# frontend
npm --prefix apps/web install
npm --prefix apps/web run dev
```

Packaged Linux build (sidecar + Tauri bundle): see
`apps/desktop/README.md`.

## Documentation

- `docs/final-report.md` — Phase 1 PoC report
- `docs/validation-2/report.md` — measured validation (segmentation,
  structural editing, confidence, generative safety)
- `docs/production/milestones/M0-report.md`, `M1-report.md`,
  `M2-report.md` — milestone completion reports
- `docs/production/architecture/overview.md` — production architecture
- `docs/production/desktop/implementation.md` — desktop as-built

## Licence

Source code: Apache-2.0 (see `LICENSE`). Model weights are not bundled
and keep their own licences (see
`docs/production/architecture/licensing-and-dependencies.md`).
