# Goals and non-goals

## Goals (PoC)

- Project format: source blob + manifest (characters, regions, landmarks, relations, ops, `head_op`) in a directory; SHA-256 CAS blobs (`store.py:CASStore`).
- Manual mask import → first-class regions with bbox, appearance (Lab stats), confidence slots, provenance (`providers/manual.py`, `appearance.py`).
- Three typed ops through one plan/preview/commit lifecycle: `color` recolour, `warp` axial stretch, `fill` classical inpaint (`engine.py:build_plan/execute_plan/commit`).
- Hard preservation gate: composite outside `affected` byte-identical, asserted inside `execute_plan` before any blob is stored.
- Undo/redo via `head_op` pointer; commit-after-undo truncates redo tail.
- Honest registry: `sement capabilities` lists available vs `missing_weights` providers with licence + VRAM estimate.
- CLI (14 verbs incl. `analyse`, JSON stdout, JSON errors on stderr, exit 1) as reference consumer; MCP server landed on same engine API (15 tools, stdio).

## Non-goals (PoC)

- ML providers landed (updated): `grounding-sam`, `lama-onnx`, `sd-inpaint` are real providers behind env-resolved weights (never bundled/downloaded by runtime). Legacy `sd2-inpaint` stub was removed (`be2f992`) — not a provider. Quality bounds: see failure-analysis F1–F13.
- No GUI canvas editor. Planned: Gradio thin client first, Tauri later (see framework-comparison).
- No warp re-layering/occlusion resolution: warp does not reorder overlapping regions.
- No blob GC, no branching history DAG, no multi-op chained plans, no plugin loading.
- No composite confidence/style score, no calibrated thresholds (0.45 gate is uncalibrated; see metrics.md).
- No bundled weights, no scraped images, no training/fine-tuning, no cloud, no auth/DB/queue.
- No natural-language edit planning. Typed structured ops only (CLI/MCP args).
