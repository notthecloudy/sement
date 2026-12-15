# Validation 2 report — executive summary and decision gate

Branch: `validation-2`. Phase 1 baseline: [../final-report.md](../final-report.md) (PoC at `be2f992`) and [../evaluation/failure-analysis.md](../evaluation/failure-analysis.md) (F1–F13). This report measures what Phase 1 left unmeasured: ground-truth segmentation quality, structural warp/fill behaviour, confidence calibration, SD safety-checker behaviour, and dataset licensing. All numbers below come from committed JSONs in `validation/results/` (plus `/tmp/opencode/val2-safety/results.json` for the safety experiment, which is not committed). Where a number in a lane summary and a committed JSON disagree, the JSON wins.

## Headline numbers

| Lane | Headline result |
|---|---|
| Segmentation (28 GT images, 143 label rows) | 57 correct (39.9%), 86 wrong-box (60.1%), 0 missing. Median IoU 0.287, median boundary-F1 0.370. Oracle (GT-box) median IoU 0.936 cleaned / 0.860 raw bbox. |
| Structural (S1–S10 + PHOTO) | Outside-expanded-diff 0 on every completed case. 0 supported, 8 limited, 1 unsupported (pixel off-canvas), 1 skipped (photo, no GT mask). LaMa vacated fill made shorten *worse*. |
| Confidence (n=143) | Detection score Brier 0.2416 vs base-rate 0.2397 (worse than constant), AUC 0.635. SAM `pred_iou` hypothesis rejected (median correct == wrong == 0.981934). No dev threshold reaches precision ≥0.90 at coverage ≥0.10. |
| SD safety (3 benign cases × checker on/off) | Checker ON falsely flags a benign gradient (C2) → 100% zero-pixel black frame. C1/C3 unaffected (identical on/off). Blocked is distinguishable by flags, not by pixels. |
| Preservation invariant | Held everywhere measured: segmentation oracle separation, structural outside-diff 0, engine compositing unchanged from Phase 1. |

## Decision gate

Status vocabulary: **Demonstrated** = works as claimed within measured scope. **Demonstrated with limitations** = works, but measured limits apply. **Experimental** = mechanism exists, evidence insufficient or mixed. **Not demonstrated** = evidence says do not claim it. **Requires additional research** = no adequate evidence yet.

| Capability | Status | One-line evidence |
|---|---|---|
| Automatic part localisation (GDINO prompt → box) | Experimental | 39.9% correct overall; pixel art 15.6%, left labels collapse (arm_left 1/14); photo single-person is the only strong stratum. See [segmentation-results.md](segmentation-results.md). |
| Segmentation provider architecture (GDINO→SAM2 behind registry) | Demonstrated with limitations | Oracle control median IoU 0.936 vs pipeline 0.287: SAM is fine given a box; the detector semantics are the bottleneck. Honest `missing_weights` behaviour unchanged from Phase 1. |
| Manual selection workflow (import masks, manual-first editing) | Demonstrated | Exact programmatic masks, manual import path, and compositing invariant all work; this is the reliable path for parts everywhere except single-person photos. |
| Structural extend/shorten (axial warp) | Demonstrated with limitations | Endpoint errors 0.8–5.5px on in-canvas cases, but every completed case is `limited` (holes/degraded); pixel extend off-canvas is unsupported. See [structural-editing-results.md](structural-editing-results.md). |
| Structural move | Experimental | One case (S9): geometry OK via rotation+axial-scale about anchor (endpoint err 3.7px), vacated fill poor (MAE 27.49, ghost visible). No bending support. Single case only. |
| Reconstruction — LaMa | Demonstrated with limitations | Hole fill ≈ no gain on extend (MAE 8.30 → 8.46); vacated fill on shorten is *worse* than warp-only (MAE 1.50 → 6.80). Erase/hole use is plausible; vacated-region reconstruction is unreliable. |
| Reconstruction — SD inpaint | Demonstrated with limitations | Phase 1 E2 PASS stands (coherent fill, artifacts F6). Validation 2 adds safety behaviour, not new quality evidence. Unattended use still blocked by artifacts + false-positive blocks. |
| Confidence / autonomous proceed | Not demonstrated | Detection score is not calibrated (Brier ≥ base rate); documented 0.75 auto tier would auto-proceed with 40% error on eval. Confirmation-driven workflow required. See [confidence-calibration.md](confidence-calibration.md). |
| Generative safety behaviour | Demonstrated with limitations | Default-on checker with `E_SAFETY_BLOCKED` never returns/commits a black frame; but default-on also blocks benign abstract fills like C2. See [generative-safety.md](generative-safety.md). |
| Preservation invariant (outside affected = byte-identical) | Demonstrated | Outside-expanded-diff 0 on all completed structural cases; engine compositing invariant from Phase 1 held in every Validation 2 lane. |

## What was measured, per lane

- **Segmentation** ([segmentation-results.md](segmentation-results.md)): 28 images with GT (16 programmatic + 12 COCO), 143 label rows, one top-box prediction per label at threshold 0.25. The Phase 1 failures F1–F4 (clothing→hair, arm→whole figure, pixel/3D small-part collapse) are now quantified, not anecdotal: the collapse persists at scale, with left/right swaps as a major mode (F1/F2/F10 continuity). F5 (SAM `predicted_iou` high on wrong boxes) is confirmed by the oracle control. F13 (trailing-period prompts) remains fixed — the eval uses the provider's prompt mapping.
- **Structural editing** ([structural-editing-results.md](structural-editing-results.md)): axial warp on exact GT arm masks with clean plates. Extend/shorten mechanics work in-canvas; vacated-region handling does not. This is F11 with numbers attached.
- **Confidence** ([confidence-calibration.md](confidence-calibration.md)): F10 measured for the first time. Detection score ranks weakly (AUC 0.635) and is not calibrated at any threshold; SAM `pred_iou` does not rank correctness at all. Label confidence equals detection score by construction (`grounding_sam.py:446`), so it is not independent evidence.
- **Generative safety** ([generative-safety.md](generative-safety.md)): F7 revisited with the checker re-enabled behind an explicit policy. The false-positive black frame is real (C2), and the fix is flag-based blocking, not pixel inspection.
- **Datasets and licensing** ([dataset.md](dataset.md), [licensing-review.md](licensing-review.md)): 37 manifest entries (16 programmatic committed, 12 COCO local-only, 9 Commons pending human masks). No additional permissive part-parsing dataset qualifies for bundling; LIP is local-eval-only and was not acquired.

## What was NOT done

- **9 Commons masks**: the 9 Wikimedia Commons images are acquired locally but have no GT part masks. They are excluded from every metric. Unblocking them requires a human annotator — see [dataset.md](dataset.md) for the exact smallest action.
- **Photo structural case**: `PHOTO` is `skipped_no_gt_mask`. The photo (`photo_man.jpg`, arms crossed) has no GT mask, and segmentation predictions must not be used as GT.
- **LIP**: not acquired (non-commercial, local-eval-only, probe only). No LIP numbers exist in this validation.
- **Multi-character analyse**: still single-character (F9). The segmentation eval records `n_characters` per image and deflates multi-character / multi-person unions by design; it does not fix F9.
- **Real-image warp seam study (Phase 1 E3)**: still not run. Structural evidence here is on rendered/drawn artwork with exact masks.
- **Runtime model experiments for this report**: none. All tables are extracted from the committed lane JSONs listed in [reproduction.md](reproduction.md).

## Repository and commits

Branch `validation-2`. Validation 2 commits (newest first at time of writing):

```
af755a2 exp(validation-2): confidence calibration (no auto threshold survives; detection Brier>=base, SAM pred_iou rejected)
9fbc431 exp(validation-2): structural benchmark (extend/shorten/move limited, pixel off-canvas unsupported, LaMa vacated-fill worse)
853321d exp(validation-2): GT segmentation eval 28 imgs/143 rows (39.9% correct, oracle 0.936 vs pipeline 0.287)
5e3b39c data(validation-2): programmatic GT dataset 16 scenes/153 exact part masks (generator + manifest)
082fa5c data(validation-2): external GT manifest (12 COCO local-eval + 9 Commons pending), report generated from manifest
13d380f feat(validation-2): SD safety policy default-on, blocked never returns black frame (E_SAFETY_BLOCKED)
```

Source JSONs: `validation/results/segmentation.json`, `validation/results/structural.json`, `validation/results/confidence.json`; manifests: `validation/manifests/programmatic.json`, `validation/manifests/external.json` (+ `external-report.md`); safety experiment: `/tmp/opencode/val2-safety/results.json`. Environment and exact reproduction commands: [reproduction.md](reproduction.md). Production consequences: [production-recommendations.md](production-recommendations.md).

**Bottom line:** the deterministic core and manual-first workflow are demonstrated. Automatic part localisation is experimental; autonomous proceed on confidence is not demonstrated. Structural warp works mechanically in-canvas but vacated-region reconstruction is the open problem. Nothing in Validation 2 licenses an unattended ML claim that Phase 1 did not already make.
