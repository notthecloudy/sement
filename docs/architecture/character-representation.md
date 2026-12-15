# Character representation (schema v1)

Source of truth: `src/sement/schema.py`. Models are Pydantic `BaseModel` with `extra="ignore"`, `populate_by_name=True`. `schema_version=1` on `ProjectManifest`.

## ProjectManifest

`project_id, source, characters[], regions[], landmarks[], relations[], analyses[] (free dicts, unused by landed code paths), ops[], head_op=-1`.

## Source

`blob` (CAS hash), `width, height`, `kind="photo"` (photo/anime/render/pixel_art), `rights_note=""`.

## Character

`id, label, bbox[]` — bbox `[x0,y0,x1,y1]`, x1/y1 exclusive. Auto-created on mask import from `character_id` (bbox = union of member region bboxes).

## Region

| Field | Type | Notes |
|---|---|---|
| `id` | str | `region-N` generated unless entry supplies id; collisions suffixed `-1,-2…` |
| `character_id` | str\|None | null allowed (shared props) |
| `label` | str | free normalized string, never enum |
| `custom` | bool | `label ∉ SEED_LABELS` (case-insensitive) |
| `mask_blob` | str | CAS hash of 0/255 PNG mask |
| `bbox` | list[int] | xyxy-exclusive, computed from mask |
| `depth_rank` | int=0 | higher = nearer; advisory only in PoC |
| `visible` | bool=True | |
| `occluded_by` | list[str] | region ids; advisory |
| `confidence` | `Confidence{detection,label,mask_iou_pred}` | all nullable; manual import sets all null (never fake 1.0) |
| `appearance` | `Appearance\|None` | Lab stats, see below |
| `stale` | bool=False | set/cleared by engine commit logic |
| `provenance` | `Provenance{source,provider_id,provider_version,params_hash,op_id}` | manual default; params_hash = sha256(mask_bytes+label+character_id) |

## Appearance

`mean_lab[3]|None`, `dominant_lab[{lab[3],weight}]` (top-5, 32-wide bins, deterministic order), `lum_mean, lum_std`. Computed by `appearance.py:compute_appearance` (OpenCV-scaled Lab from BGR). No embeddings.

## Landmark / Relation

`Landmark{id,character_id,name,x,y,visible,confidence}` — free-named points, no topology enforcement.
`Relation{type: PART_OF|OCCLUDES, from (alias; also accepts from_id), to}`.

## OpRecord

`index, type, plan_hash, input_blob, output_blob, affected_blob, uncertainty_blob, params{}, seed, providers_used[], degraded, metrics{}, ts (UTC ISO on commit)`. Hash properties `input_hash/output_hash/affected_hash/uncertainty_hash` alias blob fields.

## Seed labels

`SEED_LABELS` (~180 clothing/body/animal terms) is suggestion config for the `custom` flag only — replaceable/augmentable by callers (`seed_labels` param on `is_custom_label`). Never an enum gate; unknown labels are valid regions with `custom=True`.
