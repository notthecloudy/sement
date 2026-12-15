# Licensing review — datasets and weights (Validation 2)

Sources: `validation/manifests/external.json` + `external-report.md` (acquired strata, computed from the manifest), `validation/manifests/programmatic.json` (own-work stratum), and the licence-lane research recorded in the lane brief (candidate datasets probed, not acquired). Project licence stance: [../decisions/ADR-0001-project-and-weights-licensing.md](../decisions/ADR-0001-project-and-weights-licensing.md).

Verdict vocabulary: **BUNDLE_OK** = may be committed/redistributed in this repo. **LOCAL_EVAL_ONLY** = may be used locally for evaluation; not committed, not redistributed. **REJECT** = do not use (no licence, incompatible terms, or wrong data).

## Candidate matrix

| Source | Images | Annotations | Size | Verdict | Notes |
|---|---|---|---|---|---|
| Programmatic generator (own work) | Apache-2.0 (project) | Apache-2.0 (project) | 16 scenes, 153 masks, committed (~3.8 MB file bytes; `du` 4.2M) | **BUNDLE_OK** | The only committed GT stratum. Blender material-override specks caveat in [dataset.md](dataset.md). |
| COCO val2017 person | Flickr, mixed per-image licences (`coco_licence_id` per entry) | CC BY 4.0 | 12 images acquired locally | **LOCAL_EVAL_ONLY** | Images/masks only under `/tmp/opencode/val2-ext/`; repo holds manifest + provenance (sha256, licence id, flickr_url, coco_url). Never redistribute images. |
| Wikimedia Commons pending (9) | Per-file: CC BY-SA 3.0 ×4, CC BY-SA 4.0 ×2, CC BY 4.0 ×1, CC0 ×1, CC BY 2.5 ×1 | none yet (pending human masks) | 9 images acquired locally | **LOCAL_EVAL_ONLY** (BY-SA) / bundle only per-file after masks | BY-SA material stays local-only in this project. Even the CC0/BY files are not bundled until human masks exist and per-file terms are rechecked. See Commons recipe below. |
| LIP (human parsing) | Non-commercial terms | Non-commercial terms | 628 MB images + 82 MB annotations (probe figures) | **LOCAL_EVAL_ONLY** | Not acquired in Validation 2 (probe only; quota/licence rule). No LIP entries in any manifest; no LIP numbers exist. |
| Pascal Person-Part | No licence found | No licence found | — | **REJECT** | No usable licence could be located. |
| AnimeIns | No licence anywhere found | No licence anywhere found | ~15 GB | **REJECT** | Instance-level only in any case; size + no licence. |
| AP-10K | CC BY claimed upstream, but… | Keypoints only — **no masks** | not acquired | **REJECT** (for masks) | Wrong annotation type for a mask eval; not acquired. |
| HF human-parsing small datasets | None qualifies | None qualifies | small | **REJECT** (all sampled) | Every probed HF dataset failed on licence and/or size (no licence found, or terms/size unsuitable). No HF parsing dataset is used. |

## Acquired strata in detail

- **COCO (12):** `LOCAL_EVAL_ONLY` is recorded verbatim in every manifest entry's `licence` field. Redistribution bar applies to images; annotations (CC BY 4.0) are the shareable part, but the rasterized masks live with the images under `/tmp` and are treated as local-only artifacts. Reacquisition pointer: `validation/acquire_external.py` (see [reproduction.md](reproduction.md)).
- **Commons (9):** per-file licences differ, so there is no single stratum licence. Four CC BY-SA entries cannot be bundled into an Apache-2.0 repo distribution; the CC0 and CC BY files could in principle be bundled *with* attribution after human annotation, but nothing is bundled today because no masks exist. Local file paths + sha256 are in external.json.

## Commons recipe (for future bundled Commons data)

To add a Commons image to the *committed* dataset:

1. Pick files whose licence is **CC0, public domain, or CC BY** (any version) — the bundle-safe accept-list. **CC BY-SA and NC-licensed files are local-eval-only**: acquire locally under `/tmp`, never commit.
2. Record per file: `source_url`, `commons_title`, author attribution string, licence (exact version), original dimensions, sha256 of the acquired file.
3. Human-annotate visible-part masks (see [dataset.md](dataset.md) unblock action); model predictions are not GT.
4. Bundle only the image (at acquired resolution), the human masks, the attribution, and the manifest entry. Keep the licence + attribution adjacent to the asset so downstream redistribution remains lawful.

The 9 pending entries were acquired under local-only handling regardless of per-file licence, because annotation does not exist yet; the recipe governs any future promotion to committed data.

## Project licence stance (unchanged)

sement code and committed own-work assets: **Apache-2.0**. Validation 2 introduces no licence change. ADR-0001's rule stands: weights and third-party data are separate from the project licence, never bundled under it, and never downloaded by the runtime. In particular:

- No COCO/Commons/LIP/AnimeIns/Pascal/AP-10K data is committed.
- New committed validation data is generator output only (Apache-2.0).
- Any future bundled dataset must pass the matrix above as BUNDLE_OK *before* acquisition into the repo, not after.

## Weights (reference)

Weights are user-downloaded, env-var-pointed, and never bundled or fetched by the runtime (Phase 1 stance, unchanged). Full table in [../final-report.md](../final-report.md) §3.3; summary:

| Provider weights | Licence | Bundled? |
|---|---|---|
| Grounding DINO tiny | Apache-2.0 | No — user-downloaded snapshot |
| SAM 2.1 small | Apache-2.0 | No — user-downloaded snapshot |
| LaMa ONNX (`inpainting_lama_2025jan.onnx`, sha256 `7df918ac…`) | Apache-2.0 | No — user-downloaded file |
| SD1.5-inpaint | CreativeML OpenRAIL-M | No — user-downloaded snapshot; user-download-only |

## Bottom line

Validation 2's licence posture is conservative by construction: everything committed is own work; everything external is local-eval-only with provenance recorded; every probed alternative part-parsing dataset was rejected on licence, size, or annotation type. The binding constraint on future GT data is not tooling — it is finding (or paying a human to create) mask annotations under bundle-safe terms.
