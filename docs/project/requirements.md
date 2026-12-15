# Requirements

Derived from code as landed; planned items marked. Research rationale in `docs/research/`.

## Functional

| ID | Requirement | Status / where |
|---|---|---|
| F1 | `init` project from image: store source blob, width/height, `kind` ∈ photo/anime/render/pixel_art, rights note | current — `store.py:init_project`, CLI `init` |
| F2 | Import external mask PNGs + labels JSON → regions (+auto characters) | current — `ManualProvider.import_masks`, CLI `import-masks` |
| F3 | Select target by region id, or character+label; refuse on no match (`E_NO_TARGET`) / multiple matches (`E_AMBIGUOUS`) | current — `engine.py:_select_region` |
| F4 | Plan: validate head state, stale region, confidence gate, provider availability+kind, affected area >0 and ≤95% of image | current — `build_plan` |
| F5 | Preview = build+execute without committing; result persisted as pending for cross-process commit/discard | current — `preview`, `save_pending`, CLI `--preview`, `commit`, `discard` |
| F6 | Recolour: Lab delta-shift keeping L, `strength` toward target hex | current — `ops/color.py:recolour` (`core-color`) |
| F7 | Warp: axial stretch anchor→tip→target_tip, scale ∈ [0.7,1.6]; holes Telea-filled + returned as uncertainty | current — `ops/warp.py:warp_stretch` (`core-warp`) |
| F8 | Fill: classical Telea inpaint, always `degraded=True` | current — `ops/inpaint_classical.py` (`classical-telea`) |
| F9 | Commit appends `OpRecord`, moves `head_op`, drops pending; colour commit refreshes region appearance; non-colour commit marks intersecting regions stale | current — `engine.py:commit` |
| F10 | Undo/redo move `head_op`; export current head image as PNG | current — CLI `undo`/`redo`/`export` |
| F11 | `inspect` dumps manifest JSON; `history` lists ops; `capabilities` lists providers | current — CLI |
| F12 | ML analyse (GDINO→SAM2.1), LaMa/diffusion fill, MCP server, GUI | **planned** — see roadmap; registry placeholders only |

## Non-functional

- **Offline-first:** runtime needs no network; `capabilities()` downloads/loads nothing (`registry.py:43`). Planned ML: `HF_HUB_OFFLINE=1`, pre-fetched hash-pinned weights (ADR-0003).
- **Preservation invariant (hard gate):** pixels outside `affected` byte-identical to input; `execute_plan` raises `E_PROVIDER_FAILED` if `outside_diff.max_absdiff != 0`. Any larger permitted region must be declared in op record.
- **Workspace safety:** all writes under project dir (blobs, manifest, pending, preview PNG) except explicit CLI output paths (`export out`, `--preview path`). No arbitrary FS/shell surface in engine.
- **Determinism:** colour/warp/classical ops deterministic; seed recorded in plan/op. Provider/version/params recorded for replay.
- **Atomic persistence:** manifest/pending/CAS writes via temp file + fsync + `os.replace` (`store.py:_atomic_write_bytes`); crash leaves old or new file, not partial.
- **Licence hygiene:** per-provider `licence_spdx`; OpenRAIL weights user-downloaded only, Apache/MIT/BSD weights bundle-safe (ADR-0001). Code licence Apache-2.0 ≠ weight licence.
- **Hardware ceiling:** RTX 3050 6 GiB VRAM, i7-6700, 31 GiB RAM (measured, environment-audit). Sequential model load rule for any future ML providers.
- **Error hygiene:** all failures coded (`E_NO_TARGET`, `E_AMBIGUOUS`, `E_STALE_PLAN`, `E_PROVIDER_MISSING`, `E_PROVIDER_FAILED`, `E_LOW_CONFIDENCE`, `E_INVALID_SCALE`, `E_INVALID_REGION`); CLI emits `{"code":..., "error":...}` JSON on stderr, exit 1.
