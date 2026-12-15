# Framework comparison

## Python-first (ADR-0003)

Engine: Python 3.12 pinned via uv (`requires-python >=3.12,<3.13`), single process. Landed deps only: numpy, Pillow, opencv-python-headless, pydantic>=2 (`pyproject.toml`). System Python 3.14.10 explicitly not used: torchvision excludes 3.14.1, diffusers/transformers tested matrix lags, opencv cp314 abi3 unproven in this stack — despite cp314 wheels existing for torch/onnxruntime/Pillow/numpy.

**Rust triggers** (any one fires → PyO3 accelerator crate behind same op functions, not a rewrite): pixel ops >30% runtime after numpy optimisation; single-binary distribution required; large-resolution mask ops bottleneck. No Rust in PoC.

## ONNX vs torch split (planned ML, ADR-0002/0003)

| Runtime | For | Why |
|---|---|---|
| ONNX Runtime | LaMa, SAM-class inference, DWPose/RTMPose pose (stage 2) | Avoids mmcv source builds; small, pinned artefacts; CPU/GPU parity |
| PyTorch via transformers/diffusers | Grounding DINO tiny, SD 1.5 inpainting | Reference implementations live there; avoid `groundingdino-py` sdist builds |

One GPU model resident at a time on 6 GB VRAM: detector unloaded before segmenter/inpainter loads. Providers report VRAM estimates in registry.

## Pillow IO

Landed deps include Pillow, but decode path is OpenCV-first (`cv2.imdecode/imencode`, PNG blobs) with Pillow fallbacks where cv2 mishandles formats: `store.py:_image_size` (size probe), `manual.py:_read_mask` (palette/alpha modes → convert("L") >127). Pillow is fallback, not primary codec — keep it that way until a measured need (e.g. 16-bit PNG, EXIF) appears.

## GUI: Gradio now, Tauri later

PoC ships CLI + preview PNGs only. Planned thin Gradio client (Apache-2.0) over engine API after engine proves out — fastest path to mask preview/correction UI. Tauri (MIT-or-Apache) later for a packaged desktop shell calling the same Python engine (sidecar) — not a rewrite. Qt/PySide rejected: LGPL/GPL-or-commercial pollutes Apache-2.0 story (licensing doc).

## MCP SDK churn risk

MCP server **not landed** (design: [../architecture/mcp-design.md](../architecture/mcp-design.md)). Python MCP SDK (MIT) is pre-1.0-churn-prone: tool/transport APIs may break between releases. Mitigation: keep server a thin adapter over `engine.py` public API (Plan/Result/Engine methods) so SDK churn touches one file; pin SDK version; CLI remains reference consumer regardless of MCP state.
