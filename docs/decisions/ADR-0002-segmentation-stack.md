# ADR-0002: Segmentation = Grounding DINO tiny (transformers) → SAM 2.1 small; no part parser adopted

- Status: Accepted pending E1 measurements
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
