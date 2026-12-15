# Validation 2 dataset — 37 manifest entries

Two manifests, 37 entries total: `validation/manifests/programmatic.json` (16 entries) and `validation/manifests/external.json` (21 entries). Only the programmatic stratum is committed. COCO images/masks and Commons images live only under `/tmp/opencode/val2-ext/`; see [licensing-review.md](licensing-review.md) for why.

## Strata

| Stratum | Manifest | Entries | Images in repo? | GT masks in repo? | Used in segmentation eval? |
|---|---|---:|---|---|---|
| `render3d` (programmatic) | programmatic.json | 8 (B1–B8) | Yes | Yes — 65 label rows in eval (union per label across characters) | Yes |
| `pixel_art` (programmatic) | programmatic.json | 4 (P1–P4) | Yes | Yes | Yes |
| `illustration_flat` (programmatic) | programmatic.json | 4 (F1–F4) | Yes | Yes | Yes |
| `coco_gt` (photo) | external.json | 12 | No — `/tmp/opencode/val2-ext/coco/` only | No — rasterized to `/tmp` only | Yes (masks read from `/tmp` at eval time) |
| `commons_pending` | external.json | 9 | No — `/tmp/opencode/val2-ext/commons/` only | No masks exist | No — excluded from all metrics |
| **Total** | | **37** | | | 28 images / 143 label rows evaluated |

Programmatic data: 16 scenes, 153 exact part masks, 3,791,065 bytes of committed files under `validation/data/programmatic/` (`du` reports 4.2M with block rounding). Every programmatic entry also has a `clean_plate.png` (background without character), which the structural benchmark uses as its reference.

## Per-source provenance, licence, and annotation method

### Programmatic (16) — own work, committed

- **Source:** `validation/gen_programmatic.py` (project generator, deterministic/seeded).
- **Licence:** Apache-2.0 (project-generated asset), per entry `licence` field.
- **Annotation method by category:**
  - `render3d` (B1–B8): Blender scenes. GT by material-override pass — unique flat emission colour per part, Raw view transform, nearest-palette decode. Visible masks are correct by construction (the override render shows which part is frontmost at each pixel). Also renders a white silhouette pass (union sanity check) and per-part solo amodal renders for occluded parts.
  - `pixel_art` (P1–P4): numpy/PIL layers on a native 64×96 grid, upscaled NEAREST ×8. Visible mask = layer alpha minus all layers above it.
  - `illustration_flat` (F1–F4): PIL polygons/layers at 640×960, same layer logic.
- **Annotation status:** `programmatic_exact` on every entry. Masks are never derived from any segmentation engine.
- **Known GT defect (render3d decode specks):** nearest-palette decode leaves anti-aliasing-edge specks — stray pixels decoded as the wrong part. Recorded per entry in `notes` as `decode_confusion_px` (range 2,211–4,217 px per scene). These specks can sit far from the part and inflate its raw bounding box to whole-body size. Consequences handled downstream: the segmentation oracle uses a speck-cleaned bbox as primary (raw recorded alongside), and the structural benchmark speck-filters GT masks before deriving anchor/tip. See [segmentation-results.md](segmentation-results.md) and [structural-editing-results.md](structural-editing-results.md).

### COCO (12) — local eval only, not committed

- **Source:** COCO val2017 person images (`images.cocodataset.org/val2017/<id>.jpg`), selected by a deterministic rule in `validation/acquire_external.py` (person category, non-crowd, non-empty polygon, width ≥480, summed person bbox within 5–85% of image area, aspect-bucketed round-robin). No cherry-picking by difficulty of outcome.
- **Licence:** `LOCAL_EVAL_ONLY`. Images are Flickr-sourced with mixed per-image licences (`coco_licence_id` + `flickr_url` recorded per entry); annotations are CC BY 4.0. Images and rasterized masks are never redistributed or committed.
- **Annotation method:** dataset-provided human instance annotations, rasterized by `acquire_external.py` to per-instance PNG masks plus a `union.png` per image (`annotation_status: dataset_provided_gt_rasterized`). Crowd/empty annotations skipped (recorded in `occlusion_notes`).
- **Character counts:** 1–13 persons per image. Six single-person images; the eval's five wrong rows are all multi-person unions (n=3–13) — see [segmentation-results.md](segmentation-results.md).
- **Entry ids:** `coco_val2017_000000002532`, `…000872`, `…000785`, `…005060`, `…004765`, `…000885`, `…011699`, `…009448`, `…001000`, `…012639`, `…022479`, `…001268` (full ids in external.json).

### Commons pending (9) — acquired locally, no GT masks

- **Source:** Wikimedia Commons files (per-entry `source_url`, `commons_title`, original dimensions, sha256 in external.json).
- **Licence:** per-file, recorded per entry: CC BY-SA 3.0 (×4: Anime girl at beach, Hentai yuuree redraw, Austrian Repressions, 1000 cubes), CC BY-SA 4.0 (×2: Gray cyan hair anime girl, Pet Portraits), CC BY 4.0 (×1: Eskimo dog lithograph), CC0 (×1: Margaret Harmsworth portrait), CC BY 2.5 (×1: Bridge of Sighs). BY-SA/NC-class Commons material is local-only in this project — see [licensing-review.md](licensing-review.md).
- **Annotation method:** none yet. `annotation_status: pending_manual_mask_review`, `annotator: none — pending human review`, `reviewed: false`, part placeholder with `mask_tmp_path: null`. Difficulty/`n_characters` were set by agent visual inspection only; no mask was drawn or derived from a model.
- **Categories:** anime ×3, animal ×2, traditional ×2, illustration ×2.

## Annotation schema

### Programmatic manifest entry

Fields: `id`, `category`, `source`, `licence`, `image`, `width`, `height`, `n_characters`, `parts`, `unusual_anatomy`, `difficulty`, `annotation_status`, `annotator`, `clean_plate`, `gt_method`, `notes`.

Part fields: `label`, `character_index`, `character_id`, `part_id`, `mask`, `visible_fraction`, `occluded_by`.

### External manifest entry

Common fields: `id`, `category`, `stratum`, `source_url`, `licence`, `attribution`, `local_file`, `local_abs_path_tmp`, `sha256`, `width`, `height`, `n_characters`, `parts`, `occlusion_notes`, `unusual_anatomy`, `difficulty`, `annotation_status`, `annotator`.

COCO-only fields: `coco_image_id`, `coco_licence_id`, `flickr_url`, `coco_url`, `download_via`. COCO part fields: `label` (`person`), `mask_tmp_path`, `character_index` (integer per instance; `null` for the union entry).

Commons-only fields: `commons_title`, `commons_original_width`, `commons_original_height`, `visible_parts_note`, `reviewed`. Commons part is a placeholder: `label` is the coarse category (`anime`/`animal`/`traditional`/`illustration`), `mask_tmp_path: null`, `character_index: 0`.

### Mask conventions

- **Format:** binary PNG, mode `L`, values 0/255 only (`mask_bool * 255` in the generator; validated).
- **Visible-only:** a mask marks pixels where that part is frontmost/visible. Occluded (amodal) extent is never drawn. This matches the eval's GT definition and the engine's manual-import semantics.
- **`label` vs `part_id`:** `label` is the semantic class used for prompting/scoring (`leg_left`, `wing`, `horn`, …). `part_id` distinguishes instances of the same label (`wing_far`/`wing_near`, `horn_1`/`horn_2`, `ear_far`/`ear_near`). The eval scores the union of all parts sharing a label across characters.
- **`character_index` / `character_id`:** 0-based character slot within the image (`charA`, `charB`, …). Multi-character scenes: B6 (2 humanoids), F3 (2 figures). Mask filenames are prefixed (`charA_leg_left.png`) when `n_characters > 1`.
- **`occluded_by`:** labels (or `charX:label` in multi-character scenes) of parts in front that overlap this part's amodal extent. Render3d: derived exactly by overlapping other visible masks against the solo amodal render. Pixel/flat: layers above with ≥4px overlap.
- **`visible_fraction`:** visible pixel count ÷ amodal (full, unoccluded) pixel count. Render3d: visible area from the material-override pass ÷ solo amodal render area, recorded only for parts flagged occluded; `null` otherwise (fully visible — never treat `null` as 0). Pixel/flat: visible layer-alpha area ÷ full layer-alpha area (numeric, including 1.0). COCO/Commons entries have no `visible_fraction` field.
- **`unusual_anatomy`:** per-entry list (e.g. `wings`, `horns`, `tail`, `three_arms`, `oversized_hair`, `pointed_ears`); empty when normal. The eval's unusual-anatomy aggregate keys off this field.
- **`difficulty`:** generator-assigned `easy`/`medium`/`hard` per entry (pose/occlusion design), not measured post hoc.

## Annotation workflow

1. **Programmatic (exact):** generate → masks by construction. No human annotation step exists; correctness is by construction plus the silhouette-union sanity check. The one imperfection is render3d decode specks (above).
2. **COCO (rasterized):** acquire annotations → rasterize polygons to per-instance + union PNGs under `/tmp`. Human annotation is upstream (COCO); the repo records provenance and sha256 only.
3. **Commons (pending queue):** **smallest unblock action — a human annotator exports one binary PNG mask per part, named `<entry_id>__<label>.png`, placed next to the image under `/tmp/opencode/val2-ext/commons/`, then flips the entry's `annotation_status` away from `pending_manual_mask_review` and fills the `annotator` field.** There is no mask tooling in the repo today, and model predictions must not be substituted for human masks (same rule that skipped the PHOTO structural case).

## Ambiguity and uncertainty handling

- Visible-only masks everywhere: an occluded limb's hidden extent is uncertainty the dataset deliberately does not invent. `visible_fraction` + `occluded_by` carry the occlusion facts instead.
- Render3d decode specks are the dataset's known measurement error. They are recorded per scene (`decode_confusion_px`), and downstream consumers either clean them (oracle bbox, structural mask filtering) or report both raw and cleaned variants. The cleaned variant is primary where stated; the raw variant is always recorded for comparison.
- COCO unions: multi-person images score a single top-box prediction against the union of all persons. That deflation is by design (recorded in the eval header), not hidden.
- Commons difficulty/`n_characters` are inspection estimates, not measurements; the entries contribute no metrics until masks exist.

## What requires human review

The 9 `commons_pending` entries, by id:

1. `commons_Anime_girl_at_beach_jpg_18445155` (anime, CC BY-SA 3.0)
2. `commons_Hentai_yuuree_redraw_jpg_15725026` (anime, CC BY-SA 3.0)
3. `commons_Gray_cyan_hair_anime_girl_png_108027051` (anime, CC BY-SA 4.0)
4. `commons_Head_of_the_famous_Eskimo_dog_Lithograph_by_H_Hawkins_Wellcome_V002184_36551471` (animal, CC BY 4.0)
5. `commons_Pet_Portraits_by_Suzanne_Anderson_jpg_68538323` (animal, CC BY-SA 4.0)
6. `commons_Artist_Margaret_Harmsworth_by_Reginald_Gray_jpg_14980576` (traditional, CC0)
7. `commons_Austrian_Repressions_Against_Animal_Rights_Activists_png_16970923` (traditional, CC BY-SA 3.0)
8. `commons_1000_cubes_jpg_1499020` (illustration, CC BY-SA 3.0)
9. `commons_The_Bridge_of_Sighs_jpg_1951760` (illustration, CC BY 2.5)

Until a human annotator completes the unblock action above, these nine are acquisition records, not dataset entries.
