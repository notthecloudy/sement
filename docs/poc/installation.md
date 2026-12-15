# Installation

Requires: uv, Python 3.12 (uv-managed; **never system python3.14** — ADR-0003), Linux. Network needed only for initial dep fetch; runtime offline.

```fish
cd ~/Documents/sement
export PATH="$HOME/.local/bin:$PATH"   # uv user-local install
uv sync --extra dev                    # creates .venv pinned to 3.12 (>=3.12,<3.13)
uv sync --extra generative             # optional ML extra (torch stack + diffusers)
uv run python -m sement --help
uv run pytest                          # light env: 79 passed, 3 skipped (env-gated real integrations)
uv run sement-mcp --workspace .        # MCP stdio server (15 tools), optional
```

Entry points: `uv run sement ...` (console script `sement = sement.cli:main`),
`uv run python -m sement ...`, `uv run sement-mcp --workspace <dir>`.
Core deps: numpy, Pillow, opencv-python-headless, pydantic>=2, `mcp==2.3.0`,
`onnxruntime>=1.32.0`; dev: pytest. Generative extra: `torch==2.6.0`,
`torchvision==0.21.0` (transformers Sam2 hard-requires it — `db3eff8`),
`transformers>=5.27.1`, `diffusers==0.43.0`, `accelerate>=1.16.0`.

**Weights are never bundled and never downloaded by the runtime.** Download
snapshots yourself, then point env vars at them:

| Provider | Env var | Source repo | Licence | Size / SHA-256 |
|---|---|---|---|---|
| grounding-sam detector | `SEMENT_GDINO_MODEL` | HF `IDEA-Research/grounding-dino-tiny` | Apache-2.0 | ~0.69 GB (ADR-0002); sha not recorded |
| grounding-sam segmenter | `SEMENT_SAM2_MODEL` | HF `facebook/sam2.1-hiera-small` | Apache-2.0 | ~176 MB (ADR-0002); sha not recorded |
| sd-inpaint | `SEMENT_SD_INPAINT_MODEL` | HF `stable-diffusion-v1-5/stable-diffusion-inpainting` (diffusers dir with `model_index.json`) | CreativeML OpenRAIL-M (user-download-only) | size/sha not recorded in measured evidence |
| lama-onnx | `SEMENT_LAMA_MODEL` (fallback `./models/lama.onnx`) | HF `opencv/inpainting_lama` → `inpainting_lama_2025jan.onnx` | Apache-2.0 | 92,591,623 bytes; sha256 `7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2` |

Verify honest capabilities (statuses recomputed per call from env/deps):

```fish
uv run python -m sement capabilities
# no weights: manual, classical-telea, core-color, core-warp = available;
#             lama-onnx, sd-inpaint, grounding-sam = missing_weights
# with env vars + generative extra: all seven = available (orchestrator-verified)
```

Ops note: keep the venv and weight snapshots off `/tmp` (tmpfs quota broke
downloads during E2; venv libs live under `~/.cache`).
