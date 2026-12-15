# Segmentation results — ground-truth eval (Validation 2)

Source: `validation/results/segmentation.json` (header git `5e3b39c`, input sha256 `eedf176e…`). Pipeline under test: the landed `grounding-sam` provider (Grounding DINO tiny → SAM 2.1 small), one top-box prediction per prompted label, threshold 0.25, prompts = GT label with `_`→space (provider appends the trailing period, F13 fix). Primary GT per label = union of that label's masks across characters. Correct = IoU ≥ 0.5. Overlays: `validation/results/overlays/<entry>.png` for the 16 programmatic images (committed); COCO overlays are under `/tmp/opencode/val2-eval/overlays/` and are not committed.

## Overall

28 GT images (16 programmatic + 12 COCO), 143 label rows, 0 errors, 0 missing predictions.

| Metric | Value |
|---|---|
| Correct (IoU ≥ 0.5) | 57 / 143 = 39.9% |
| Wrong-box (pred exists, IoU < 0.5) | 86 / 143 = 60.1% |
| Missing (no draft) | 0 / 143 = 0% |
| Median IoU | 0.287 |
| Median boundary-F1 | 0.370 |
| Median oracle IoU (GT-box control) | 0.936 cleaned / 0.860 raw bbox |

The failure mode is never absence — the detector always returns something above threshold. It returns the wrong thing 60.1% of the time. This quantifies Phase 1 F1–F4 at n=143 instead of n=1–2 anecdotes.

## Per-stratum results

| Stratum | n | Correct % | Wrong % | Median IoU | Median boundary-F1 | Median oracle cleaned / raw |
|---|---:|---:|---:|---:|---:|---|
| render3d | 65 | 44.6% (29) | 55.4% (36) | 0.410 | 0.484 | 0.942 / 0.436 |
| pixel_art | 32 | 15.6% (5) | 84.4% (27) | 0.053 | 0.158 | 0.961 / 0.961 |
| illustration_flat | 34 | 47.1% (16) | 52.9% (18) | 0.397 | 0.519 | 0.957 / 0.957 |
| coco_gt (person) | 12 | 58.3% (7) | 41.7% (5) | 0.722 | 0.359 | 0.796 / 0.799 |

Notes:

- **render3d raw oracle (0.436) is a GT artefact, not a SAM result.** Material-override decode specks sit far from the part and inflate the raw GT bbox to near-whole-body; SAM then segments the inflated box. The speck-cleaned bbox (components <0.5% of mask area dropped) is the primary oracle for this stratum (0.942). Cleaned ≈ raw on every other stratum, which confirms the specks are render3d-only.
- **coco_gt boundary-F1 (0.359) is low despite median IoU 0.722.** Boundary-F1 punishes thin, fragmented, and multi-person union shapes; a person-sized mask can overlap well while its boundary misses by more than the 2px tolerance over long perimeters. Per-image: all 6 single-person COCO rows are correct with IoU 0.86–0.94; the 2-person image (n=2) is correct at IoU 0.585; all 5 wrong rows are multi-person unions (n=3, 4, 8, 12, 13), where one top-box prediction cannot cover the union — deflation by design.
- **pixel_art is the worst stratum by every pipeline metric** (median IoU 0.053) while its oracle is the best (0.961): SAM segments pixel-art parts fine *given the right box*; the detector has essentially no pixel-art part concept (F3, now at n=32).

## Difficulty, occlusion, unusual anatomy

| Slice | n | Correct % | Median IoU |
|---|---:|---:|---:|
| Difficulty easy | 29 | 65.5% | 0.784 |
| Difficulty medium | 71 | 35.2% | 0.156 |
| Difficulty hard | 43 | 30.2% | 0.159 |
| Occluded (`occluded_by` non-empty) | 59 | 30.5% | 0.159 |
| Not occluded | 84 | 46.4% | 0.422 |
| Unusual anatomy present | 48 | 25.0% | 0.080 |
| Unusual anatomy absent | 95 | 47.4% | 0.448 |

Difficulty degrades monotonically; occlusion and unusual anatomy roughly halve accuracy. Oracle medians stay ≥0.81 in every slice (hard slice cleaned oracle 0.810), so these degradations are detector-side, not child-of-the-box SAM failures. Full per-slice IoU/boundary/oracle values are in `aggregates` in the JSON.

## Confusion analysis

For each of the 86 wrong rows, the best-matching *other* GT label (highest IoU of the predicted mask against any other label's GT) identifies what the prediction actually segmented:

| Predicted mask actually matches | Count of 86 wrong |
|---|---:|
| upper_clothing | 14 |
| body | 14 |
| arm_right | 12 |
| leg_right | 10 |
| hair | 10 |
| wing | 5 |
| arm_left / leg_left / person | 4 each |
| leg_front_right / leg_back_right / head / hat | 2 each |
| background_or_other | 1 |
| own label is still the best match (partial overlap, IoU <0.5) | 14 |

Reading: the dominant errors are semantic substitutions (the box names a neighbouring part — F1's clothing→hair and F2's arm→whole-figure/torso survive at scale), not background hallucinations (1/86). In 14/86 wrong rows the prediction's best match is still its own label — those are partial/oversized masks, not swaps. And 69/86 wrong rows have oracle IoU ≥0.5: with the correct box, SAM would have produced a correct mask for most of the failures. **The bottleneck is GDINO box semantics, specifically.**

## Left/right collapse

| Label | n | Correct | Rate |
|---|---:|---:|---:|
| arm_left | 14 | 1 | 7.1% |
| leg_left | 14 | 3 | 21.4% |
| arm_right | 14 | 6 | 42.9% |
| leg_right | 14 | 6 | 42.9% |

Left labels collapse while their right counterparts survive at 6× (arm) / 2× (leg) the rate. The mechanism is visible in the rows: prompts for left limbs return the right limb's box. Example (B1): prompt `leg left` → box on the right leg, predicted mask IoU **0.916 against the `leg_right` GT** (own-label IoU 0.0); prompt `arm left` → `arm_right` GT at IoU 0.717. The detector treats left/right prompts as near-duplicates and returns one side's box for both. Quadruped front/back-left labels show the same pattern at tiny n (leg_front_left 0/2 vs leg_front_right 2/2; leg_back_left 0/2 vs leg_back_right 2/2). Any left/right-sensitive downstream op (extend `arm_left`, recolour `leg_right`) inherits this swap risk directly.

## Oracle control interpretation

The oracle feeds SAM2 each GT label's bbox (one SAM load for all rows) and scores the result. Median oracle IoU 0.936 (cleaned) vs pipeline median 0.287 is the cleanest stage separation this project has:

- **SAM is fine.** Given the right box it produces the right mask almost everywhere, including pixel art (0.961), flat illustration (0.957), and occluded parts.
- **GDINO semantics are the bottleneck.** Wrong-part boxes, whole-figure boxes (F2), and left/right duplicates are all detector outputs; SAM faithfully segments whatever it is given (which is also why Phase 1 F5 holds: `pred_iou` stays ~0.98 even on wrong boxes — it measures box-mask fit).
- Exceptions where even the oracle is weak are concentrated where the GT bbox itself is ill-posed: multi-person COCO unions (oracle 0.796 median; single GT box vs union mask) and a few heavily occluded render3d parts whose cleaned bbox still spans fragments.

Caveat restated: for render3d, **cleaned is primary, raw is the artefact**. Reporting raw-bbox oracle for render3d without the speck explanation would misattribute a dataset decode defect to SAM2.

## Timing and memory

Measured during the eval run (single run, load included per provider call — providers load per call by design, Phase 1 F12):

| Quantity | Value |
|---|---|
| Grounding DINO load probe | 3.417 s |
| SAM2 load probe | 0.292 s |
| Per-image segment wall, programmatic (median) | 5.07 s (includes per-call model load; 7–13 prompts per image) |
| Per-image segment wall, COCO (median) | 1.79 s (1 prompt per image) |
| Peak VRAM, programmatic (median) | ~1079 MB |
| Peak RSS delta (coarse) | +3099.4 MB (`ru_maxrss` peak growth over the run — coarse peak, not steady-state RAM) |

The COCO/programmatic wall gap is mostly prompt count plus per-call load amortisation, not image size. Session caching (load once per provider per process) remains the known fix and is unchanged from the Phase 1 recommendation.

## Per-category conclusions (required)

- **Photo person (single):** auto + confirm is plausible. All 6 single-person COCO rows correct at IoU 0.86–0.94, and Phase 1 photo parts (hair/face/clothing) were correct. Still requires human confirmation of the preview — confidence does not license auto-accept (see [confidence-calibration.md](confidence-calibration.md)).
- **Photo person (multi):** manual-first. 5/5 multi-person union rows wrong by construction (one box vs union GT); per-instance prompting would be a different experiment.
- **Parts on render3d / flat illustration / creatures:** manual-first. Correct rates 44.6% / 47.1% with systematic left/right swaps and neighbouring-part substitutions are a draft to correct, not a segmentation to trust. Auto-draft + mandatory preview correction is the honest workflow.
- **Pixel art:** manual-only default. 15.6% correct, median IoU 0.053. Auto localisation on pixel art should not be offered as a path; manual masks + nearest-neighbour ops only (consistent with the existing pixel-art SD refusal).

Continuity with Phase 1: F1 (clothing→hair) ✓ quantified; F2 (arm→whole figure) ✓ quantified as body/upper_clothing confusions; F3/F4 (pixel/render small-part collapse) ✓ quantified, with the new oracle evidence that SAM was never the failing stage; F5 ✓ (`pred_iou` rejected again in [confidence-calibration.md](confidence-calibration.md)); F13 ✓ (trailing-period prompts in effect throughout).
