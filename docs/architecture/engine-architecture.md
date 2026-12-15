# Engine architecture

Modules as landed in `src/sement/` (1631 lines total core, excl. tests).

| Module | Role | Key symbols |
|---|---|---|
| `schema.py` (242) | Pydantic v1 manifest models + coded errors + seed labels | `ProjectManifest, Source, Character, Region, Landmark, Relation, OpRecord, Confidence, Appearance, Provenance`; `SEED_LABELS`; `SementError` subclasses `E_*` |
| `store.py` (156) | CAS + atomic persistence + project init | `CASStore.put_bytes/get_bytes`, `_atomic_write_bytes`, `init_project`, `save/load_manifest` |
| `engine.py` (725) | Plan/preview/commit lifecycle, selectors, gates, history | `Engine, Plan, Result, PlanRequest`, `build_plan, execute_plan, preview, commit, reject, undo, redo, import_masks` |
| `composite.py` (86) | Mask normalisation, feathering, compositing, outside-diff check | `to_bool_mask, feather_mask, composite, outside_diff` |
| `appearance.py` (49) | Deterministic Lab appearance stats | `compute_appearance` (mean, top-5 dominant bins, lum mean/std) |
| `registry.py` (65) | Static provider table + availability | `PROVIDERS, capabilities(), capabilities_dict(), get_provider_info, is_available, get_provider` |
| `providers/base.py` | `ProviderInfo` dataclass + segment/inpaint protocols | `ProviderInfo.to_dict`, `SegmentProvider`, `InpaintProvider` |
| `providers/manual.py` (171) | Manual mask import (only landed segmenter) | `ManualProvider.load_masks/import_masks/segment` |
| `providers/classical.py` (26) | Telea provider wrapper | `ClassicalTeleaProvider.inpaint` |
| `ops/color.py` (123) | Lab delta-shift recolour | `recolour`, `hex_to_lab` |
| `ops/warp.py` (146) | Axial stretch + hole detection/fill | `warp_maps, warp_stretch, destination_footprint` |
| `ops/inpaint_classical.py` (37) | Telea inpaint | `inpaint_classical` |
| `cli.py` (297) | argparse CLI → Engine, JSON out/err | `build_parser, main, _dispatch, _run_op` |
| `__main__.py`, `__init__.py` | `python -m sement` entry; package exports | — |

Dependency direction: `cli → engine → {ops, providers, registry, composite, appearance} → {schema, store}`. Ops/providers never import Engine. `core-color`/`core-warp` are engine-internal (registry `available`, but `get_provider()` returns `None` for them by design — engine calls `ops/` directly).

Tests mirror modules: `tests/test_{cli,color,composite,engine_history,preservation_export,store,warp}.py` + synthetic fixtures in `conftest.py`.
