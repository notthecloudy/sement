# Editing pipeline

Lifecycle in `engine.py`: `build_plan → execute_plan (preview) → commit | discard`. `Engine.preview(req)` = build+execute. CLI ops default to preview+pending; `--commit` commits immediately.

## build_plan gates (in order, each coded error)

1. **Head state:** expected head ≠ current `head_op` → `E_STALE_PLAN`.
2. **Op alias:** `recolour/recolor/colour/color→color`, `warp/stretch→warp`, `fill/inpaint→fill`; unknown → `E_PROVIDER_FAILED`.
3. **Selector** (`_select_region`): region id wins; else character_id+label. No match → `E_NO_TARGET`; >1 match → `E_AMBIGUOUS` (use `--region`).
4. **Stale region** → `E_STALE_PLAN`.
5. **Confidence gate:** `CONFIDENCE_GATE=0.45`. Any non-null `detection`/`label` below gate → `E_LOW_CONFIDENCE` unless `confirm_low_confidence`. All-null (manual) passes. Note: research doc describes a 0.75 tier — **not implemented**; 0.45 is the only code gate, uncalibrated.
6. **Provider:** default per op (`color→core-color`, `warp→core-warp`, `fill→classical-telea`) or explicit `provider_id`; must exist, be `available`, kind-match → else `E_PROVIDER_MISSING` with registry reason.
7. **Affected area:** mask pixels >0 and ≤95% of image → else `E_INVALID_REGION`.
8. Default feather per op if unset: color 2.0, warp 3.0, fill 2.0.

`Plan.plan_hash = sha256(canonical_json(op, region, params, provider, head_op, input_blob, seed))`; `plan_id = plan_hash[:16]`.

## execute_plan

Re-check head/stale (race guard). Run op → candidate (+uncertainty for warp). Feather raw affected mask → `affected, alpha`. `composite(image, candidate, affected, alpha)`. **Hard gate:** `outside_diff` — any nonzero outside diff raises `E_PROVIDER_FAILED` and nothing is stored. Store preview/candidate/affected(/uncertainty) blobs; metrics gain `outside_diff`, `affected_pixels`, `affected_fraction`. Does not mutate manifest.

## commit / discard

`commit(result)`: head re-check → truncate redo tail (`ops[head+1:]` deleted) → append `OpRecord` → advance head → colour: recompute that region's appearance, clear its stale; non-colour: mark every region intersecting `affected_blob` stale → save manifest → drop pending entry.
`reject/discard(result)`: delete now-unreferenced preview/candidate/affected/uncertainty blobs (referenced set = source + masks + all op blobs), drop pending.

## Op ladder (least destructive first)

1. `color` deterministic Lab shift — landed, `degraded=False`.
2. `warp` axial stretch — landed, `degraded` iff holes.
3. `fill` classical Telea — landed, always `degraded=True`.
4. LaMa ONNX erase — landed, `degraded=False`, env-resolved weights (E2 measured; see [evaluation/results.md](../evaluation/results.md)).
5. SD1.5 diffusion inpaint — landed, user-downloaded OpenRAIL weights, pixel_art refused (E2 PASS; see [evaluation/results.md](../evaluation/results.md), [final-report.md](../final-report.md)).
