# Character understanding and representation

## Representation decision: flat regions + lite relations (no tree, no fixed anatomy)

A single-parent hierarchy breaks real cases: accessories cross characters, hair occludes
torso, a held weapon spans two hands. The PoC representation is therefore a flat region
list plus typed edges (`PART_OF`, `OCCLUDES`), persisted with the project manifest
(schema v1; see architecture ADRs and `src/sement/schema.py` when landed).

Each region carries: semantic label (free normalized string, seed prompt list is a
suggestion config, never an enum), `custom` flag for unknown anatomy, visible mask blob
(PNG), bbox, depth rank, visibility, appearance descriptors (Lab mean, top-5 dominant
Lab bins, luminance mean/std — deterministic, no embeddings in PoC), separate confidence
fields, provenance (model/manual/derived + provider + params hash + op id), stale flag.
Characters are first-class instances; `character_id: null` is allowed for shared props.
Landmarks are optional free-named points — no skeleton topology required. Multiple
characters, overlapping parts, and unnamed appendages all representable by construction.

## Understanding pipeline (capability-driven, optional stages)

Image inspection → open-vocab detection (Grounding DINO tiny) → promptable segmentation
(SAM 2.1 small) → optional cutout (BiRefNet lite) / face / pose stages → appearance and
confidence computation → editable representation. No stage is mandatory: manual mask
import is a guaranteed baseline provider, so the engine remains demonstrable even if
every ML stage fails on a given image. See `docs/research/segmentation-and-parsing.md`.

## Confidence semantics (no composite score)

- `detection`: detector score that the part is present.
- `label`: score for the assigned text label (reuses detection score in PoC; correlated, documented as such).
- `mask_iou_pred`: SAM predicted IoU, raw and uncalibrated.
- Manual regions: all null (never fake 1.0); gates pass.

Initial gates: ≥0.75 → plan+commit after preview; 0.45–0.75 → preview only unless
`confirm_low_confidence`; <0.45 → target refused, suggest manual mask. Validation:
hand masks on benchmark samples only; log score-vs-IoU, check monotonic correlation,
pick thresholds by bin precision. Numbers reported, not assumed.

## Identity preservation (per style — no single metric)

- **Photo:** face-region consistency can be measured, but PoC makes no face-recognition identity claim.
- **Anime/illustration:** conventional face embeddings are not valid identity measures; identity = protected-region pixel exactness + feature/shape/colour-marking consistency assessed structurally and by human rating.
- **Animals/creatures:** distinctive markings/colours/shape preserved via mask-scoped edits and outside-region exactness; no human facial structure assumed.
Cross-cutting measure that *is* universal: pixels outside the declared affected region
are byte-identical, and inside-region change is quantified per op (coverage, mean |Δ|).

## Style preservation (per category)

Style is not one embedding in the PoC. Preservation strategy is structural: least-destructive
op ladder (deterministic → warp → classical → LaMa → diffusion), mask-scoped compositing,
and per-category rules (pixel-art: no generative fill, no feather, nearest resampling;
anime: no photo-biased generation by default). Linework/palette/texture drift inside a
generative fill is a known, reported failure mode (E2), not hidden by a similarity score.
