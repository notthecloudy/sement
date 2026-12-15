# Confidence calibration — detection score, SAM pred_iou, label confidence (Validation 2)

Source: `validation/results/confidence.json` (deterministic, no timestamp; input `segmentation.json` sha256 `eedf176e…`; output sha256 `a9d9e197…`, identical on rerun). Correctness = IoU ≥ 0.5, derived per row and cross-checked against row `status` (0 mismatches). n=143 throughout unless stated.

## Three quantities — never merged

| Quantity | Meaning | Source field |
|---|---|---|
| (a) Detection score | Grounding DINO score for the prompted part | `segmentation.json` rows: `detection_score` (copied from `Confidence.detection`) |
| (b) SAM `pred_iou` (`sam_mask_iou_pred`) | SAM's predicted mask IoU — box–mask fit quality, **not** part correctness | rows: `sam_mask_iou_pred` (copied from `Confidence.mask_iou_pred`) |
| (c) Label confidence | `Confidence.label` | **Not a separate field in segmentation.json.** By construction `Confidence(detection=score, label=score, mask_iou_pred=iou)` — `src/sement/providers/grounding_sam.py:446`. (a) == (c) identically. |

(c) is not independent evidence for (a). Any presentation that shows detection and label confidence side-by-side as two corroborating signals is double-counting one number. This is Phase 1 F10/F5, now verified in code and measured.

## Headline calibration metrics

| Predictor of correct (IoU≥0.5) | Brier | Base-rate Brier | ECE (10-bin) | AUC | Spearman vs IoU | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Detection score | 0.2416 | 0.2397 | 0.1002 | 0.635 | 0.295 | **Worse than constant base-rate.** Weak ranking, no calibrated threshold. |
| SAM `pred_iou` | 0.5696 | 0.2397 | 0.5746 | 0.545 | −0.031 | Useless as correctness signal; strongly miscalibrated (predicts ~0.98, right 39.9%). |

Base rate: 57/143 = 0.3986 correct. A constant predictor at the base rate beats the detector's own score on Brier — the score ordering carries a little signal (AUC 0.635) but the score *values* are not probabilities of correctness at any operating point.

## Reliability tables

Detection score bins (accuracy = fraction correct in bin):

| Detection score bin | n | Accuracy |
|---|---:|---:|
| [0.25, 0.45) | 72 | 0.278 |
| [0.45, 0.60) | 49 | 0.510 |
| [0.60, 0.75) | 10 | 0.500 |
| [0.75, 0.90) | 7 | 0.286 |
| [0.90, 1.0] | 5 | 1.000 |

Accuracy is non-monotonic: the [0.75, 0.90) bin (0.286, n=7) is *worse* than [0.45, 0.60) (0.510, n=49). The only perfect bin rests on n=5. There is no threshold above which "high score ⇒ correct" holds in this data.

SAM `pred_iou` bins:

| SAM pred_iou bin | n | Accuracy |
|---|---:|---:|
| [0.75, 0.90) | 4 | 0.500 |
| [0.90, 1.0] | 139 | 0.396 |

139/143 rows sit in [0.9, 1] with 39.6% accuracy — the base rate. `pred_iou` saturates near 1 regardless of correctness.

Per-stratum detection AUC: coco_gt 0.714, render3d 0.667, illustration_flat 0.615, pixel_art 0.600. Weak ranking everywhere; **score scales also differ by stratum** (COCO median detection ≈0.89 overall, correct ≈0.92 / wrong ≈0.86; render3d median ≈0.42, correct ≈0.45 / wrong ≈0.41). A single global threshold conflates stratum scale with correctness. No calibrated threshold exists per-stratum either (n per stratum is 12–65).

## Rejected hypothesis: high SAM pred_iou ⇒ correct part

Tested directly in the JSON (`high_pred_iou_hypothesis_test`):

- Median `pred_iou` for correct rows: **0.981934**. For wrong rows: **0.981934**. Identical.
- `pred_iou ≥ 0.95`: accuracy 0.406 on n=128. `≥0.98`: 0.413 on n=75. `≥0.99`: 0.500 on n=12.

Verdict in JSON: **REJECTED** — "high pred_iou does not imply the correct part… pred_iou measures box-mask fit." This re-confirms Phase 1 F5/E1 at n=143. `pred_iou` is diagnostic-only (it tells you SAM fit the given box); it must never gate acceptance.

## Dev/eval method and imbalance caveat

- **Split (predeclared, deterministic):** entry → dev iff `md5(entry_id)[0] % 2 == 0`, else eval. Dev: 67 rows / 10 entries. Eval: 76 rows / 18 entries. All rows of an entry share its side.
- **Thresholds chosen on dev only, applied on eval only.** Dev grid: t ∈ 0.30…0.95 step 0.05.
- **Chosen high:** criterion smallest t with dev precision(score≥t) ≥ 0.90 **and** coverage ≥ 0.10. **No t qualifies** (`chosen_high: null`). Best at coverage ≥0.10 is t=0.45: precision 0.481, coverage 0.403 (n=27 above threshold). The unconstrained best (t=0.90, precision 1.0) rests on n=1 above threshold — meaningless.
- **Chosen low:** 0.35 (largest t ≤0.75 cap with dev accuracy below t ≤0.20 — actual 0.143 — and fraction below ≥0.10). **Fragile:** n_below = 7 dev rows. One row flipping would move it.
- **Imbalance caveat:** only 15/143 rows (10.5%) score ≥0.75 at all, and only 5 score ≥0.90. High-score behaviour is estimated from a handful of rows; any high-band claim is small-n by construction. Dev accuracy (0.358) vs eval accuracy (0.434) also differ — the split is entry-level, so stratum mix differs by side.

## Policy evaluation on eval (76 rows)

**Current code + documented tiers.** Code implements only `CONFIDENCE_GATE = 0.45` in `src/sement/engine.py:51`. The 0.75 auto tier exists in docs (`docs/research/character-understanding.md` initial gates; `docs/architecture/editing-pipeline.md` states it is not implemented) — it is **docs-only, never implemented as a code gate**. Evaluated as documented:

| Band (documented policy) | Rule | n | Accuracy | Error |
|---|---|---:|---:|---:|
| low_manual_refuse | score < 0.45 | 32 | 0.281 | 0.719 |
| mid_preview_confirm | 0.45 ≤ score < 0.75 | 34 | 0.529 | 0.471 |
| high_auto | score ≥ 0.75 | 10 | 0.600 | **0.400** |

The documented 0.75 auto tier would auto-proceed on 13.2% of eval selections (10/76) with a **40% error rate**. That tier must not be implemented on this evidence.

**Dev-chosen policy on eval:** 0% auto-proceed (no high band exists), 97.4% preview-confirm (74/76), 2.6% manual (2/76 below 0.35, both wrong). This is the only policy the data supports: when in doubt, show the user.

## Recommended production policy

1. **No auto-proceed on detection score alone, at any threshold.** Confirmation-driven workflow is required: preview → user confirms → commit. (Decision-gate status: confidence/autonomous proceed = **Not demonstrated**.)
2. **< 0.35 → provisional manual.** Treat as "detector likely wrong; expect to draw or correct the mask yourself." Flagged fragile (dev n_below=7) — re-derive on a larger calibration set before hardening.
3. **≥ 0.35 → preview-confirm.** Present the mask for eyeball confirmation; never commit silently. The existing 0.45 code gate may remain as a *refuse-unless-confirmed* floor, but it must not be described as a correctness gate, and `--confirm-low-confidence`-style overrides must stay explicit.
4. **`pred_iou` is diagnostic-only.** Useful for debugging box fit; forbidden as an acceptance signal (rejected hypothesis above).
5. **Label == detection, documented.** API/docs must state that label confidence is the same number as detection confidence for grounding-sam regions (and null for manual regions). Never present them as independent corroboration.
6. **Per-stratum scales differ.** If bands are ever reintroduced, they need per-stratum (or per-category) calibration on a much larger set — COCO-scale scores (~0.9) and render-scale scores (~0.4) cannot share a threshold meaningfully.

## API / MCP representation recommendation

- **Keep the three fields separate** (`detection`, `label`, `mask_iou_pred`) exactly as today; do not merge into a single "confidence" float.
- **Document the aliasing at the schema level:** for grounding-sam regions, `label == detection` by construction; for manual regions, all three are null. Surface this in tool descriptions so MCP clients do not double-count.
- **Do not add band metadata yet.** A `band` field (low/preview/auto) would imply calibration that n=143 does not support. Revisit only with a larger calibration set (order-of-magnitude more rows, balanced across strata), and then add band + evidence-count (n behind the band) together — a band without its evidence count is the 0.75-tier mistake repeated.
- **If banding is added later:** bands must be `manual` / `preview-confirm` only (no auto band) until an eval set demonstrates precision ≥0.90 at coverage ≥0.10 out-of-sample.

Continuity: F10 (uncalibrated confidence, detection aliases as label) is now measured, not just catalogued. The Phase 1 placeholder gate survives only as a confirm-first floor; every auto-accept reading of it is withdrawn.
