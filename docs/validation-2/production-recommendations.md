# Production recommendations — what carries forward (Validation 2)

Builds on Phase 1's [../final-report.md](../final-report.md) §5 and [../production/technical-debt.md](../production/technical-debt.md), updated with Validation 2 measurements. Disposition vocabulary: **retain** (carry forward as-is), **extend** (keep the seam, add the missing piece), **redesign/research** (do not carry forward unchanged).

## Retain

| Item | Why (measured basis) |
|---|---|
| Schema, manifest + CAS blob store, op log | No Validation 2 lane contradicts the Phase 1 design; determinism (S10 sha match) and preview/commit lifecycle held throughout. |
| Engine-side compositing invariant (outside affected = byte-identical) | Outside-expanded-diff 0 on every completed structural case; oracle separation confirms the invariant is engine-guaranteed, not model-guaranteed. This is the project's core trust property. |
| Provider registry + honest statuses (`missing_weights`, degraded flags) | Honesty machinery proved load-bearing: structural `degraded` flags, safety metrics, and `skipped_no_gt_mask` all surfaced instead of hiding. Keep the pattern for every future provider. |
| Manual-first workflow (import masks, manual correction always available) | The only path demonstrated correct for parts across all styles. Auto-drafts are proposals; manual masks are ground truth. |
| MCP + CLI parity | No lane found a parity gap; keep both surfaces exercising the same engine ops. |
| Safety-blocked pattern (`E_SAFETY_BLOCKED`, flagged-black never returned/committed, unflagged-black = distinct `RuntimeError`, metrics recorded) | Measured correct on the exact failure Phase 1 F7 exposed. Reuse this shape for any future gated provider. |
| Benchmark harnesses (`validation/` scripts + committed JSONs) | GT eval, structural benchmark, and confidence analysis are now rerunnable measurement infrastructure, not one-off spikes. Keep them in CI-adjacent rotation even though model lanes are manual. |

## Extend

| Item | Extension | Basis |
|---|---|---|
| Structural pipeline | **Staged pipeline with explicit vacated-region reconstruction:** target/identity → affected-expansion (destination + holes + vacated as separate sets) → per-region reconstruction → transform → composite → validate (endpoint, outside-diff, vacated-vs-plate where a reference exists). Refuse or clamp off-canvas targets explicitly (S7). | Vacated handling is the measured weak point: shorten warp-only MAE 1.50 vs LaMa-fill 6.80; move ghost MAE 27.49. Fused warp+Telea cannot express "reconstruct background here, texture there". |
| Confidence representation | **Bands in API/MCP only after a larger calibration set** (order-of-magnitude more rows, stratum-balanced, predeclared split). Bands ship with evidence counts (n behind each band) or not at all. Until then: separate fields, documented label==detection aliasing, confirm-first floor only. | n=143 cannot support an auto band (best precision 0.481 at coverage 0.403; documented 0.75 tier errs 40%). See [confidence-calibration.md](confidence-calibration.md). |
| Per-category selection strategies | Photo single-person: auto-draft + confirm. Render/flat/creature parts: manual-first with auto-draft correction. Pixel art: manual-only default, no auto path offered. Multi-person photos: per-instance prompting required before any auto claim. | Stratum results: COCO single-person IoU 0.86–0.94 all correct; pixel 15.6% correct / median IoU 0.053; multi-person unions 0/5. |
| Model session caching | Cache one resident model per provider per process behind a VRAM mutex (one-model-resident rule preserved), replacing per-call reload. Fixes F12 latency (per-image segment wall 5.07s programmatic includes reloads; load probes 3.417s GDINO + 0.292s SAM2 per call). | Measured load costs; Phase 1 recommendation unchanged, now quantified per-image. |
| GT dataset | Complete the 9 Commons entries via human annotation (smallest unblock in [dataset.md](dataset.md)); keep BY-SA local-only. Add a second COCO-style photo stratum only under the same local-eval rules. | 9/37 manifest entries currently contribute no metrics; anime/creature/traditional styles have no GT at all. |

## Redesign / research

| Item | Direction | Basis |
|---|---|---|
| Part localisation strategy | Research required. Candidates, in order: (1) **per-instance prompting** (character-scoped prompts) to fix multi-character/multi-person unions; (2) **left/right handling** — resolve laterality outside the detector (pose/keypoints → side assignment → box→SAM), since prompting alone demonstrably collapses left onto right; (3) **pose-keypoint → box → SAM path** from Phase 1 ADR-0002, still unimplemented — now the leading candidate because the oracle proves SAM fine and keypoints supply the side/part identity GDINO lacks; (4) dedicated anime/creature part models — none permissive-licence found in either phase's research, so this stays research-only until a licensable model exists. | Wrong-box is 60.1% of rows; 69/86 wrong rows are oracle-solvable (detector semantics, not SAM). Left labels: arm_left 1/14, leg_left 3/14 vs right 6/14 each. |
| Vacated-region reconstruction | Research: background/occluder-aware fill (plate-style validation where a reference exists; inpainting conditioned on surrounding parts, not generic texture continuation). Generic LaMa second-stage is measured-rejected — do not retry unchanged. | S4 worse than S3; S9 ghost. |
| SD unattended fill | Blocked pending artifact mitigation (F6: headband/text/hairline hallucinations) and acceptance of false-positive blocks (C2). Preview/commit with user eyeball remains the only demonstrated-safe mode. | Phase 1 E2 + F6; Validation 2 C2 false positive. |
| Multi-character `analyse` (F9) | Redesign: character splitting/assignment before per-character parts. Current single-character assumption attaches everything to `characters[0]` with a warning. | Unchanged from Phase 1; eval now quantifies multi-person/multi-char deflation but does not fix the product path. |

## Production rewrite scope

**Carries forward verbatim:** core schema + CAS store; engine compositing invariant; preview/commit/undo lifecycle; provider registry with honest statuses; manual provider; classical Telea fill; core colour/warp ops (warp math as the transform *stage* of the staged pipeline); LaMa provider for erase/hole-class fills; SD provider + safety policy; MCP/CLI surfaces; validation harnesses.

**Redesigned around the carried-forward core:** part localisation (detector-semantics problem — new strategy per above, SAM retained); structural ops orchestration (staged pipeline; warp demoted to one stage); confidence UX (confirm-first, bands only with evidence); multi-character analysis.

**Explicitly not carried forward:** the documented 0.75 auto-proceed tier (docs-only, 40% eval error — withdraw the docs claim, do not implement); any reading of SAM `pred_iou` as correctness; generic second-stage LaMa vacated fill; silent checker-disable (already removed by the safety lane); per-call model reload as the permanent lifecycle (session caching replaces it).

## Prioritised unresolved risks

1. **Wrong-box semantics (60.1% of eval rows).** Every auto-mask consumer inherits neighbouring-part substitutions (upper_clothing/body 14 each). Mitigation today: manual-first + confirm. Blocker for any unattended localisation claim.
2. **Left/right swaps.** Left limbs systematically return the right limb's box (arm_left 1/14 correct). Any side-specific op on auto masks is currently unsafe without human verification.
3. **Pixel-art parts.** 15.6% correct, median IoU 0.053. Manual-only default until a pixel-aware localiser exists (none found).
4. **Vacated-region reconstruction ghosting.** Move/shorten leave visible ghosts (MAE 27.49 on S9); LaMa fill worsens shorten. Staged pipeline + dedicated reconstruction research required.
5. **SD artifacts + false-positive blocks.** Hallucinated accessories/text (F6) plus benign-content refusals (C2 gradient) bound SD to preview/commit use.
6. **Calibration fragility.** n=143; dev low band rests on 7 rows; high bands on ≤15 rows (eval ≥0.75: n=10). No threshold claim survives contact with more data until re-derived at larger n. Score scales differ by stratum.
7. **Annotation debt.** 9 Commons images pending human masks; anime/creature/traditional styles have zero GT. Every style claim beyond render3d/pixel/flat/photo-person is currently unmeasured.
8. **Multi-character analyse (F9).** Single-character assumption merges identities; eval deflation on multi-char/multi-person scenes is the measurement shadow of this product gap.

**Bottom line:** production can be built on the deterministic core + manual-first workflow today. Automatic part localisation, autonomous confidence, and vacated-region reconstruction are the three research items gating any stronger claim — in that order.
