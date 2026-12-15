# ADR-0002: Segmentation = Grounding DINO tiny (transformers) → SAM 2.1 small; no part parser adopted

- Status: Accepted; E1 measured 2026-12-15 (see addendum) — GT IoU study still owed
- Date: 2026-12-15

## Context

The engine needs open-vocabulary part identification + precise masks, offline, on
RTX 3050 6GB, across photo/anime/3D-render/pixel-art/creatures, with legally redistributable
weights. No maintained anime/animal part parser with permissive weight licence exists
(`docs/research/segmentation-and-parsing.md`). Manual mask import must always work.

## Decision

1. Detector: Grounding DINO tiny via `transformers` (Apache-2.0 weights 0.69GB), text/box prompts.
2. Segmenter: SAM 2.1 hiera-small fp16 (Apache-2.0, 176MB), box-prompted; promote to base+ only after measured headroom.
3. One GPU model resident at a time (detector unloaded before segmenter/inpainter); providers report `missing_weights`/`license_blocked` honestly, never fake a result.
4. Parts are synthesised (pose-boxes → SAM prompts) + manual mask import/correction; no parser in the critical path. SCHP and AnimeIns are comparison experiments only (licence paper trail incomplete).
5. Rejected on licence/offline: GDINO 1.5/1.6 (API-only), FastSAM (AGPL conflict), EdgeSAM/InsightFace-weights/SegFormer (non-commercial), RVM (GPL-3.0).
6. Face landmarks (optional): MediaPipe FaceLandmarker on CPU behind manual-point fallback. Pose (stage 2): ONNX DWPose/RTMPose Human-Art variants.

## Alternatives considered

OWLv2-base as primary detector (kept as fallback — weaker phrase grounding);
SAM 1 ViT-B (superseded, borderline VRAM); MobileSAM primary (kept as CPU fallback —
lower mask quality); mmcv-based stacks (source-build risk, avoided via ONNX/transformers).

## Consequences

Anime/pixel zero-shot quality is the product's biggest unknown — E1 spike gates any
per-style support claim. Pixel-art may need a nearest-neighbour pipeline variant because
SAM resizes to 1024². Detector→segmenter latency on i7-6700 CPU-only fallback is poor;
manual box is the documented CPU path.

## Evidence

Primary-source licence/weight-size verification 2026-12-15 (`docs/research/segmentation-and-parsing.md`).

## Revisit when

E1 IoU/latency/VRAM numbers exist; a permissive anime/creature parser appears;
or SAM2.1-small quality is insufficient and base+/challenger A/B (AnimeIns, ToonOut) is measured.

## Addendum 2026-12-15 — E1 outcome (chain adopted with prompt fix)

E1 spike run (6 images, 30 prompts; full numbers in `docs/evaluation/results.md`):

- **Adopted as landed:** `grounding-sam` provider (GDINO-tiny → SAM2.1-small,
  sequential unload, env-resolved snapshots). Stage peaks RTX 3050: GDINO
  1055 MB (~0.33 s/prompt), SAM 293 MB (~0.09–0.15 s/prompt). In-product smoke
  reproduced E1 photo scores exactly.
- **Prompt fix (required):** GDINO scores collapse without trailing period
  (`"person."` 0.925 vs `"person"` 0.044); provider appends `.` to every label.
- **Photo quality:** hair/face/upper-clothing/person correct on both CC BY-SA
  photos; arm weak both (whole-person / arms+torso).
- **Part-box failures:** flat synthetics upper-clothing→hair box 0/2,
  arm→whole-figure 0/2; pixel-art synthetic hair→whole-head, face PARTIAL
  (same head mask), clothing/arm wrong; Blender primitives hair/face/arm →
  whole-character masks. SAM `predicted_iou` 0.88–1.00 even on wrong boxes —
  not a correctness signal.
- **Kill criterion NOT formally evaluable:** no ground-truth masks were made,
  so median-anime-IoU < 0.50 cannot be computed. Eyeball proxy on flat
  synthetics = 4/8 wrong-region → treated as risk signal, not a pass.
- **Still owed:** ground-truth IoU study (M-gate), incl. real anime images
  (none measured yet) and oracle-box control. Decision stands meanwhile
  because manual-mask path carries demos without ML quality claims.
