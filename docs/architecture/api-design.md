# API design

## Engine Python API (`src/sement/engine.py`)

```python
Engine(project_dir)                      # loads manifest
Engine.create(project_dir, image_path, kind="photo", rights_note="")  # classmethod; aliases init_project/create_project
engine.import_masks(masks_json) -> list[Region]
engine.analyse(labels, provider_id="grounding-sam", threshold=0.25) -> {regions, analysis, provider, warnings}
engine.build_plan(request, head_state=None, **kw) -> Plan
engine.plan_recolour(target_hex, region_id=None, label=None, character_id=None, strength=1.0, feather_px=2.0, **kw) -> Plan
engine.execute_plan(plan) -> Result
engine.preview(request, head_state=None, **kw) -> Result   # build+execute, no commit
engine.save_pending(result) -> result_id; engine.load_pending(id) -> Result; engine.list_pending() -> list[dict]
engine.commit(result) -> OpRecord; engine.reject(result)  # alias discard
engine.undo() -> int; engine.redo() -> int; engine.history() -> list[dict]
engine.current_image_bytes() / current_array() / source_array(); engine.region_mask(region, shape)
engine.get_region(id); engine.save(); engine.reload()
```

Request accepted as dict, `PlanRequest`, or kwargs (`op/type/operation`, `region_id/region/id`, `character_id/character`, `label`, `params`, `confirm_low_confidence/confirm`, `provider_id/provider`, `seed`, plus top-level param folding: `target_hex/target, strength, feather_px, anchor, tip, target_tip, hole_fill, radius`). `Plan`/`Result` support attribute, dict-style (`plan["op_type"]`), `.get()`, `.to_dict()`, `.from_dict()`.

Errors: `SementError` subclasses with `.code`: `E_NO_TARGET, E_AMBIGUOUS, E_STALE_PLAN, E_PROVIDER_MISSING, E_PROVIDER_FAILED, E_LOW_CONFIDENCE, E_INVALID_SCALE, E_INVALID_REGION` (`schema.py`; class aliases exported so `pytest.raises(E_NO_TARGET)` works).

Registry API: `capabilities()`, `capabilities_dict()`, `get_provider_info(id)`, `is_available(id)`, `get_provider(id)`.

## CLI verb table (from `sement --help`, all JSON stdout; errors JSON stderr exit 1)

| Verb | Args | Output |
|---|---|---|
| `init` | `project_dir image [--kind photo\|anime\|render\|pixel_art] [--rights-note]` | project_id, source, head_op |
| `import-masks` | `project_dir masks_json` | created regions [{id,label,custom,character_id,bbox,mask_blob}] |
| `analyse` | `project_dir --labels "hair,face,upper clothing" [--provider grounding-sam] [--threshold 0.25]` | regions_created [{id,label,confidence,bbox}], provider, warnings |
| `inspect` | `project_dir` | full manifest JSON |
| `capabilities` | — | provider list (see model-orchestration) |
| `recolour` | `project_dir [--region\|--label\|--character] [--confirm-low-confidence] [--provider] --target HEX [--strength] [--feather] [--commit] [--preview [path]]` | result_id, plan_hash, metrics, preview path, committed/pending, head_op |
| `warp` | same selector + `--anchor x,y --tip x,y --target-tip x,y [--feather]` | as above |
| `fill` | same selector + `[--feather]` | as above |
| `commit` | `project_dir --result ID` | committed op_index/type/output_blob |
| `discard` | `project_dir --result ID` | discarded flag |
| `undo` / `redo` | `project_dir` | head_op |
| `export` | `project_dir out` | PNG path, head_op |
| `history` | `project_dir` | head_op + ops[] |

Points parse as `x,y` floats. `--preview` bare → `<project>/preview.png`; non-commit ops always write that default. `analyse` exists as CLI verb (above) and MCP tool; there is no `previews` CLI verb — pending results are addressed by `--result ID` on `commit`/`discard`, and MCP `preview_*` tools return the pending `result_id` directly.
