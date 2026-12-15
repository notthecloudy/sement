# Bibliography (primary sources verified 2026-12-15)

## Detection and segmentation

- Grounding DINO — repo https://github.com/IDEA-Research/GroundingDINO ; paper arXiv:2303.05499 ; weights https://huggingface.co/IDEA-Research/grounding-dino-tiny (Apache-2.0)
- OWLv2 — https://huggingface.co/google/owlv2-base-patch16-ensemble ; arXiv:2306.09683 (Apache-2.0)
- SAM 2 / SAM 2.1 — https://github.com/facebookresearch/sam2 ; checkpoints https://huggingface.co/facebook/sam2.1-hiera-tiny (Apache-2.0)
- SAM (original) — https://github.com/facebookresearch/segment-anything (Apache-2.0)
- MobileSAM — https://github.com/ChaoningZhang/MobileSAM (Apache-2.0)
- CartoonSegmentation / AnimeIns — https://github.com/CartoonSegmentation/CartoonSegmentation ; arXiv:2312.01943 (licence conflict — see segmentation doc)
- SCHP — https://github.com/GoGoDuck912/Self-Correction-Human-Parsing (MIT code; weights licence unstated)
- BiRefNet — https://github.com/ZhengPeng7/BiRefNet ; arXiv:2401.03407 (MIT)
- MediaPipe Face Landmarker — https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- DWPose ONNX — https://github.com/IDEA-Research/DWPose/tree/onnx ; https://huggingface.co/yzd-v/DWPose (Apache-2.0)
- RTMPose/MMPose — https://github.com/open-mmlab/mmpose (Apache-2.0, ONNX route only)
- FastSAM (rejected, AGPL file) — https://github.com/CASIA-IVA-Lab/FastSAM
- EdgeSAM (rejected, non-commercial) — https://github.com/chongzhou96/EdgeSAM

## Generation, inpainting, reconstruction

- LaMa (OpenCV ONNX distribution) — https://huggingface.co/opencv/inpainting_lama ; https://github.com/advimman/LaMa (Apache-2.0)
- SD 1.5 / SD inpainting — https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting (OpenRAIL-M)
- SDXL — https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 (OpenRAIL++-M)
- FLUX.1 [dev] (rejected, non-commercial) — https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md ; [schnell] Apache-2.0 https://huggingface.co/black-forest-labs/FLUX.1-schnell
- Qwen-Image-Edit (licence-clean, size-rejected) — https://huggingface.co/Qwen/Qwen-Image-Edit ; https://github.com/QwenLM/Qwen-Image
- Step1X-Edit (size-rejected) — https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2
- PowerPaint (provenance unresolved) — https://github.com/open-mmlab/PowerPaint ; https://huggingface.co/JunhaoZhuang/PowerPaint-v2-1
- diffusers / transformers — https://github.com/huggingface/diffusers ; https://github.com/huggingface/transformers (Apache-2.0)

## Libraries and frameworks

- PyTorch (BSD-3-Clause) https://github.com/pytorch/pytorch/blob/main/LICENSE
- ONNX Runtime (MIT) https://github.com/microsoft/onnxruntime/blob/main/LICENSE
- OpenCV (Apache-2.0) https://raw.githubusercontent.com/opencv/opencv/master/LICENSE
- Pillow (MIT-CMU) https://github.com/python-pillow/Pillow/blob/main/LICENSE
- MCP Python SDK (MIT) https://github.com/modelcontextprotocol/python-sdk/blob/main/LICENSE
- Gradio (Apache-2.0) https://github.com/gradio-app/gradio/blob/main/LICENSE
- Tauri (MIT-or-Apache-2.0) https://github.com/tauri-apps/tauri/blob/dev/LICENSE-MIT
- insightface (weights non-commercial — rejected) https://github.com/deepinsight/insightface
- SegFormer (NVIDIA non-commercial — rejected) https://github.com/NVlabs/SegFormer/blob/master/LICENSE
- RobustVideoMatting (GPL-3.0 — rejected) https://github.com/PeterL1n/RobustVideoMatting

Full per-candidate evidence (sizes, hardware claims labelled CLAIMED/ESTIMATE, exact licence
clauses) is in `docs/research/segmentation-and-parsing.md` and
`docs/research/licensing-and-provenance.md`.
