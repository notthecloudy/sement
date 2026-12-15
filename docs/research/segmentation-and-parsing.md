# Segmentation, parsing, detection — research findings

Access date: 2026-12-15. Primary sources only (official repos, papers, HF cards, licence
files, PyPI JSON), opened directly. `CLAIMED` = publisher figure on named hardware;
`ESTIMATE` = derived, not measured. No model was executed during research; hardware numbers
for the target RTX 3050 6GB must come from experiments E1/E2 (see `docs/poc/scope.md`).

## Adopted minimal PoC stack (sequential load/unload, never co-resident on 6GB)

| Stage | Choice | Weight | Licence (code/weights) | Notes |
|---|---|---|---|---|
| Detect | Grounding DINO tiny via `transformers` | 0.69GB safetensors | Apache-2.0 / Apache-2.0 | Text/box prompts. Avoid `groundingdino-py` (sdist source build). GDINO 1.5/1.6 = hosted API only, no local weights → **rejected** (fails offline-first) |
| Segment | SAM 2.1 hiera-small, fp16 | 176MB ckpt | Apache-2.0 / Apache-2.0 | Box-prompted. base+ (309MB) only after measured headroom. SAM 1024² resize likely harms pixel art — test in E1 |
| Cutout | BiRefNet lite-anime / lite-general | 85–170MB | MIT / MIT (anime ckpt: verify before redistribution) | Sequential after SAM2; A/B vs ToonOut |
| Face (optional) | MediaPipe FaceLandmarker `.task` | 3.6MB, CPU | Apache-2.0 code; bundle licence verify | Photo-trained; misses on anime expected — manual/SAM-point fallback mandatory |
| Pose (stage 2) | DWPose / RTMPose **ONNX** (Human-Art variants preferred) + RTMDet-nano | ~128MB | Apache-2.0 | ONNX route avoids mmcv source build. AP-10K RTMPose-m ONNX for creatures |

Fallback detector: OWLv2-base (Apache-2.0, 591MB). CPU fallback: MobileSAM (Apache-2.0)
with manual box/points; manual box is the honest CPU detector fallback (GDINO-tiny CPU
estimated 5–20s/image).

## Parsing verdict: none adopted

No credible maintained part-parsing model with permissive weights licence was found.

- **SCHP** (MIT code, Drive weights, licence unstated): photo fashion poses only, single-person. Reference only.
- **Graphonomy**: unmaintained, PyTorch 0.4-era. Rejected.
- **SegFormer + HF fine-tunes**: NVIDIA non-commercial code licence; community weights untrusted (one card self-reports mIoU 0.073). Rejected.
- **AnimeIns/CartoonSegmentation**: only credible anime-native *instance* segmenter (not part labels), but repo has no LICENSE file, README cites Bandai Namco research-only note vs HF card MIT claim; pins mmcv==2.1.0/torch2.1 (port needed). **Conditional experiment only**, research-internal until licence clarified.
- **Yet-Another-Anime-Segmenter**: detectron2/AdelaiDet source builds, superseded. Rejected.
- **Animal part parsing**: no PoC-ready permissive weights found. Gap — workaround is pose-keypoint boxes → SAM2.1 prompts.

PoC part decomposition is therefore *synthesised*: detector boxes + pose keypoints →
per-part boxes → SAM2.1 prompts, plus manual mask import/correction as the guaranteed path.

## Rejected on licence (verified primary text)

| Candidate | Reason |
|---|---|
| FastSAM | LICENSE file AGPL-3.0 vs README Apache claim — unresolved conflict; Drive-only weights |
| EdgeSAM | S-Lab License 1.0, non-commercial |
| InsightFace weights | "non-commercial research purposes only" (code MIT) |
| SegFormer | NVIDIA Source Code License §3.3 non-commercial |
| RVM matting | GPL-3.0 code+weights |
| SlimSAM / EfficientSAM | No licence file / no deployable artefacts located |
| Grounding DINO 1.5/1.6 | API-token gated, no local weights — fails offline-first |

## Evidence quality and unknowns (require hands-on experiments)

1. **Zero-shot quality per style is unproven**: no primary anime/pixel/3D evaluation exists for GDINO/SAM2 in official cards. → E1 spike (20–30 images/style, manual IoU eyeball + score log; kill/pivot if median major-region IoU < 0.50 on anime).
2. **Real RTX 3050 numbers unknown**: official speeds are A100/3090/5090 figures or absent. Measure VRAM/latency for SAM2.1-small @1024² fp16 and GDINO-tiny sequentially.
3. **Face/pose failure rates on anime unknown**: if MediaPipe/DWPose miss >~30% on anime, face features need SAM-point/manual design, not a model swap (no permissive anime-trained face/pose model found).

Python note: cp314 wheels now exist for torch/onnxruntime/transformers, but torchvision
excludes exactly 3.14.1 and the diffusers/mmpose tested matrix lags. PoC pins Python 3.12
via uv (ADR-0003); 3.14 is a later migration with a full GPU smoke test.
