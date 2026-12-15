# Terminology

Canonical terms as used in code (`src/sement/`) and these docs. One term per concept.

| Term | Meaning |
|---|---|
| **Source** | Original input image. Stored once as a CAS blob; `Source{blob,width,height,kind,rights_note}` in manifest. Never mutated. |
| **Character** | First-class instance (`Character{id,label,bbox}`); regions link via `character_id` (nullable for shared props). |
| **Region** | One labelled part with a visible mask blob, bbox, depth_rank, visibility, confidence, appearance, provenance, stale flag (`Region`, schema.py). Flat list, no tree. |
| **Landmark** | Optional free-named point `{id,character_id,name,x,y,visible,confidence}`. No skeleton topology required. |
| **Relation** | Typed edge `PART_OF` or `OCCLUDES` between regions (`Relation{type,from,to}`; `from` serialized by alias). Advisory in PoC. |
| **Plan** | Immutable intent built at a specific `head_op`+input blob: op, resolved region, params, provider, seed, `plan_hash` (`Plan`/`plan_id=plan_hash[:16]`). Building a plan mutates nothing. |
| **Preview / Result** | Executed plan not yet committed: candidate image, composited preview, affected mask, optional uncertainty mask, metrics, `degraded` (`Result`). Persisted in `pending.json` by `result_id` for cross-process commit. |
| **Commit** | Appending the result as an `OpRecord` and advancing `head_op`; truncates redo tail first. Only commit changes the current image. |
| **Affected region/mask** | Pixels the engine may change: raw region mask (color/fill) or `destination_footprint ∪ mask` (warp), feathered: `affected = alpha > 1e-3`. Outside it, output is byte-identical to input. |
| **Candidate** | Provider's full-image output before compositing. Never shown as final; engine composites candidate into base inside `affected` only. |
| **CAS blob** | Content-addressed bytes in `blobs/<hh>/<rest>` named by full SHA-256 hex (`CASStore.put_bytes` returns hash). Identical bytes deduplicate. |
| **Manifest** | `manifest.json`: schema v1 project state (source, characters, regions, landmarks, relations, analyses, ops, head_op). Single source of truth, atomically saved. |
| **head_op** | Index of current op in `ops[]`; `-1` = source image. Undo decrements, redo increments. Plans/results snapshot the head they were built against. |
| **Stale region** | Region whose geometry/appearance may no longer match current image. Set by non-colour commits intersecting it; cleared by colour commit on its own region or mask re-import. Stale regions refused by plan/execute (`E_STALE_PLAN`). |
| **Stale plan/result** | Built against a different `head_op` than current manifest. Refused at execute/commit with `E_STALE_PLAN`. |
| **Degraded result** | Result whose provider could not do the job fully: classical fill always (`degraded=True`); warp when holes exist. Flagged in metrics + `OpRecord.degraded`, never hidden. |
| **Uncertainty mask** | Pixels sampled outside source part during warp (holes), Telea-filled; stored as blob when non-empty. Represents invention, not recovered ground truth. |
| **Confidence** | Separate fields `detection`, `label`, `mask_iou_pred` (all nullable; manual = all null, never fake 1.0). Gate in code: any non-null detection/label < 0.45 refuses unless `confirm_low_confidence`. Uncalibrated. |
| **Provider** | Named capability impl with registry entry (id, kind, version, licence_spdx, vram estimate, status, reason). Kinds: `segment`, `inpaint`, `color`, `warp`. |
| **`missing_weights`** | Registry status: provider known but weights not installed. Honest unavailability; engine raises `E_PROVIDER_MISSING`. |
| **Appearance** | Deterministic Lab stats for a region: `mean_lab`, top-5 `dominant_lab{lab,weight}`, `lum_mean`, `lum_std` (`appearance.py`). No embeddings in PoC. |
| **bbox** | `[x0,y0,x1,y1]` with **x1/y1 exclusive** (`max+1` in `manual.py:_bbox`). |
| **Kind** | Source image category: `photo`/`anime`/`render`/`pixel_art`. Drives warp interpolation (nearest for pixel_art). |
| **Op ladder** | Least-destructive-first method order: deterministic → warp → classical → LaMa → diffusion. |
