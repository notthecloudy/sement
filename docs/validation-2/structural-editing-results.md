# Structural editing results — axial warp + fill stages (Validation 2)

Source: `validation/results/structural.json` (header git `5e3b39c`; LaMa model sha256 `7df918ac…`, recorded in header). Script: `validation/structural_benchmark.py` (light `.venv`; temp projects under `/tmp/opencode/val2-structural/`). Cases run the landed `core-warp` axial warp on exact programmatic GT arm masks, with clean plates as reference. Visuals: `validation/results/structural/S*_after.png` / `S*_diff.png`.

**Verdict thresholds (from the JSON header, lane-stated before running):** *unsupported* = exception, outside-expanded-diff ≠ 0, missing endpoint, or endpoint error >40px. *limited* = degraded flag (holes), endpoint error 15–40px, or warp-only shorten/move leaving the vacated region unfilled. *supported* = completed, outside = 0, endpoint error ≤15px, not degraded.

**Metric caveat (header, verbatim substance):** the clean plate contains no character, so inside a warp hole the plate shows background. `hole_MAE_vs_plate` therefore measures deviation of the (should-be-arm-extended) hole pixels from background — it is **not** a texture-quality score for the extension. `vacated_MAE_vs_plate` measures output vs plate inside the vacated mask and *should* match background, so for vacated regions low = good.

Summary counts (S10 determinism excluded from op counts): extend — 0 supported, 5 limited, 1 unsupported, 1 skipped; shorten — 0 supported, 2 limited; move — 0 supported, 1 limited.

## Case table

| Case | Op / variant | Scene (arm) | Endpoint err | Hole px | Hole MAE vs plate | Vacated px | Vacated MAE vs plate | Outside-diff | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| S1 | extend ×1.30, warp only | B7 arm_right | 2.1px | 212 | 8.30 (PSNR 26.03) | — | — | 0 | limited |
| S2 | extend ×1.30, warp + LaMa hole fill | B7 arm_right | 2.1px | 212 | 8.46 (PSNR 26.16) | — | — | 0 | limited |
| S3 | shorten ×0.75, warp only | B8 arm_left | 0.8px | 140 | 15.52 | 1026 | 1.50 | 0 | limited |
| S4 | shorten ×0.75, warp + LaMa vacated fill | B8 arm_left | 0.8px | 140 | 15.37 | 1026 | 6.80 | 0 | limited |
| S5 | extend ×1.25 (bent/raised), warp only | B2 arm_right | 2.2px | 343 | 10.87 | — | — | 0 | limited |
| S6 | extend ×1.25 (occluded, vf 0.1909), warp only | B3 arm_left | 5.5px | 159 | 19.65 | — | — | 0 | limited |
| S7 | extend ×1.30, warp only (nearest) | P4 arm_right (pixel) | 47.3px | 0 | — (empty) | — | — | 0 | **unsupported** |
| S8 | extend ×1.30, warp only | F1 arm_right (flat) | 2.1px | 420 | 32.41 (PSNR 13.53) | — | — | 0 | limited |
| S9 | move (perp 40px + axial +15%), warp + LaMa vacated fill | B1 arm_right | 3.7px | 294 | 19.05 | 3089 | 27.49 | 0 | limited |
| S10 | determinism rerun of S1 | B7 arm_right | 2.1px | 212 | 8.30 | — | — | 0 | determinism_check |
| PHOTO | extend, warp only | photo_man | — | — | — | — | — | — | skipped_no_gt_mask |

Per-op reading:

- **Extend (S1, S5, S6, S8):** endpoint geometry is accurate in-canvas (2.1–5.5px) including the bent raised arm (S5, 343 hole px) and the heavily occluded arm (S6, visible_fraction 0.1909, err 5.5px — the worst in-canvas endpoint, still small). Every case is `limited` because the warp flags `degraded` holes. F1 flat extend (S8) has the worst hole deviation (420px, MAE 32.41, PSNR 13.53) — remember the caveat: this measures distance from background plate, so a large hole-filling arm *should* deviate; it is not by itself a quality failure.
- **Extend pixel (S7):** unsupported for a geometric reason, not a quality reason. Target tip x=558.2 falls off-canvas (image width 512); the warp is hole-free on the nearest path (0 hole px, not degraded) but the requested endpoint is unreachable — achieved tip stays at x=511, endpoint error 47.3px > 40px threshold. Off-canvas targets must be refused/clamped explicitly, not silently clipped.
- **Shorten (S3/S4):** endpoint error 0.8px (best in the benchmark). Warp-only vacated MAE 1.50 — the vacated arm pixels revert to near-plate background because the warp's Telea fill over the pre-warp image happens to reconstruct this synthetic background well. This is the one place LaMa was tried as a rescue and made things worse (next section).
- **Move (S9):** single case. Geometry works (see warp-math finding below): endpoint err 3.7px, scale 1.171. But the vacated region (3,089px) fills badly — MAE 27.49 vs plate with a visible ghost of the original arm. `limited`, and the weakest vacated result in the benchmark.

## Warp-math finding (move)

`ops/warp.py` supports "move" only as **rotation + axial scale about the anchor**: the perpendicular coordinate of each source pixel is preserved, and the axial scale `|target−anchor| / |tip−anchor|` must lie in [0.7, 1.6]. It does **not** bend limbs — a bent arm moved by a tip target gets rigidly rotated/scaled about the anchor, elbow angle preserved. S9's target (perp +40px, axial +15% of anchor→tip length; actual scale 1.171) sits inside that envelope, which is why the geometry lands. Any future "bend at elbow" op is new warp math, not a parameter of the current one.

## Staged-pipeline conclusion

The benchmark forces a separation the current single-shot warp does not have. A production structural op needs distinct stages, each validated separately:

1. **Target / identity stage** — resolve which part instance moves (character + label), not just a mask blob. (Segmentation left/right swaps land here; see [segmentation-results.md](segmentation-results.md).)
2. **Affected-expansion stage** — compute the true affected region: destination footprint + holes + **vacated region** as first-class sets, not one uncertainty blob.
3. **Reconstruction stage** — fill holes and vacated regions as *different problems* (see LaMa result below). Vacated fill needs background/occluder reasoning, not texture continuation.
4. **Transform stage** — the axial warp itself (rotation+scale about anchor for move; axial scale for extend/shorten).
5. **Composite stage** — engine compositing with the outside-expanded-diff invariant (this part already holds: 0 everywhere).
6. **Validate stage** — endpoint error, outside-diff, vacated-vs-plate MAE *where a reference plate exists*; degraded flags surfaced to the user, never hidden.

Today stages 2–3 are fused into the warp (holes Telea-filled, vacated left as-is), which is exactly why shorten/move read as `limited` even when geometry is right.

## LaMa stage-2 result (negative)

Stage-2 LaMa fill was tested in both roles:

- **Hole fill on extend (S2 vs S1):** no gain. Hole MAE 8.46 vs warp-only 8.30 (PSNR 26.16 vs 26.03 — a wash). LaMa over the 212px uncertainty blob neither helps nor hurts measurably on the plate metric.
- **Vacated fill on shorten (S4 vs S3):** strictly worse. Vacated MAE 6.80 vs warp-only 1.50. The learned fill hallucinates content into a region that should be plain background; the classical Telea fill was already near-perfect on this synthetic plate.
- **Vacated fill on move (S9):** MAE 27.49, ghost of the original arm visible. The vacated region borders the torso/other parts, and LaMa's continuation blends limb texture into it.

Conclusion: LaMa-as-generic-second-stage is rejected by this evidence. Erase/hole use remains plausible (Phase 1 evidence), but vacated-region reconstruction is unreliable and must not be presented as recovered background. Per-op verdicts below carry this forward.

## Determinism

S10 reruns S1 in a fresh project: output sha256 `e36a1126…` matches S1 exactly (`sha256_match_s1: true`), endpoint error and hole counts identical. The warp path is deterministic; nondeterminism risk sits in the model providers, not here.

## Photo skip

`PHOTO` verdict `skipped_no_gt_mask`: the photo (`/tmp/opencode/e1samples/photo_man.jpg`, 1280×2507) shows a man with both arms crossed over the torso — no free arm to extend — and no GT arm mask exists in the light environment (grounding-sam needs the generative extra). Segmentation predictions were not used as GT. Real-image structural evidence therefore remains absent (Phase 1 E3 still owed; F11 stands).

## Per-op verdicts

| Op | Verdict | Basis |
|---|---|---|
| Extend (in-canvas, warp) | Demonstrated with limitations | Endpoint ≤5.5px on render3d/flat; holes flagged `degraded` in every case; flat-art holes largest |
| Extend (off-canvas target) | Not demonstrated (unsupported) | S7: target off-canvas, err 47.3px; needs explicit refusal/clamp |
| Shorten (warp only) | Demonstrated with limitations | Err 0.8px; vacated revert-to-plate MAE 1.50 on synthetic background; `limited` because vacated handling is unfused/implicit |
| Shorten/move + LaMa vacated fill | Not demonstrated | Worse than warp-only (6.80 vs 1.50); move ghost MAE 27.49 |
| Move (geometry) | Experimental | Rotation+axial-scale envelope verified once (S9); no bending; n=1 |
| Preservation (outside-diff) | Demonstrated | 0 on all 9 completed cases + determinism rerun |

Continuity: F11 (warp holes filled+flagged, no re-layering) is confirmed and quantified; the new content is the vacated-region finding and the LaMa negative result, which Phase 1 did not measure.
