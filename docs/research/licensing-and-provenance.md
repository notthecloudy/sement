# Licensing and provenance

Technical licence research, not legal advice. Access date: 2026-12-15.
Sources are primary licence files and model cards, opened and verified during research.
Items marked **[COUNSEL]** need UK counsel review before redistribution.

## Project source licence

**Apache-2.0** for all project source code (`LICENSE` in repo root), with a `NOTICE` file
carrying upstream attributions. Rationale: express patent grant (better than MIT for
ML-adjacent code), NOTICE mechanism suits many-dependency distribution, permissive
combination with MIT/BSD/Apache dependencies, one-way compatible with GPLv3.
MPL-2.0 rejected (file-level copyleft friction); AGPL rejected (network copyleft deters
adoption, pointless for a local offline tool).

**Weights are never under the project licence.** Every model weight carries its own
licence, recorded per provider in the capability registry (`licence_spdx`, source URL,
checksum). Bundling default: Apache-2.0 weights only. OpenRAIL weights: user-downloaded
at first run with licence acceptance and checksum pinning, never silently bundled.
**[COUNSEL]** on the download-not-bundle posture and UK/EU enforceability of use restrictions.

## Licence matrix (code vs weights vs training data are separate)

| Component | Code licence | Weights licence | Commercial / redistribute | Trap |
|---|---|---|---|---|
| SAM 2 / SAM 2.1 | Apache-2.0 | Apache-2.0 | Yes / Yes | SA-V training dataset not redistributable |
| Grounding DINO (tiny 0.69GB, base 0.94GB) | Apache-2.0 | Apache-2.0 | Yes / Yes | Keep BERT tokenizer third-party notices |
| SD 1.5 / SD inpainting (diffusers) | Apache-2.0 (diffusers) | CreativeML OpenRAIL-M | Yes* / Yes* (*RAIL restrictions flow down) | HF repo is a mirror with no LICENSE file in-repo **[COUNSEL]** |
| SDXL base/inpainting | Apache-2.0 (diffusers) | OpenRAIL++-M / unverified (gated, HTTP 401) | Yes* / unknown | SDXL-inpainting licence text not yet obtained — do not bundle |
| FLUX.1 [schnell] | Apache-2.0 | Apache-2.0 | Yes / Yes | Gated click-through despite Apache terms |
| FLUX.1 [dev] family (Fill/Kontext/Depth/…) | Apache-2.0 (inference code) | **FLUX.1-dev Non-Commercial v1.1.1** | **No / No** | Blocks any "open source" redistribution claim; paid BFL licence adds usage tracking. **Excluded.** |
| Qwen-Image-Edit | Apache-2.0 | Apache-2.0 | Yes / Yes | Licence-clean but 20B params (~40GB bf16) — excluded on size for PoC hardware |
| Step1X-Edit v1p2 | Apache-2.0 | Apache-2.0 (card) | Yes / Yes (as stated) | Base-model provenance unverified **[COUNSEL]**; 18GB peak VRAM — excluded on size |
| PowerPaint v1 / v2-1 | MIT | v1: **no licence**; v2-1 card Apache-2.0 over SD/OpenRAIL base | Unproven | Card cannot relicense base. Bring-your-own-weights only, or exclude **[COUNSEL]** |
| InstructPix2Pix | MIT (card) | MIT (card) | Claimed yes | Same flow-down question over SD base **[COUNSEL]** |
| LaMa via OpenCV ONNX (`opencv/inpainting_lama`, 0.09GB) | Apache-2.0 | Apache-2.0 (OpenCV distribution) | Yes / Yes | Pin OpenCV/advimman source only; some third-party wrappers are GPL-3.0 |
| OpenCV, PyTorch (BSD-3 + bundled notices), ONNX Runtime (MIT), diffusers/transformers (Apache-2.0), Pillow (MIT-CMU), FastAPI (MIT), MCP Python SDK (MIT), Gradio (Apache-2.0) | as listed | n/a | Yes / Yes | Ship full third-party notice bundle, not just top-level LICENSE |

No weights licence grants rights in training data (e.g. LAION-Aesthetics). This project
ships no training or evaluation datasets. Output-copyright status for generated images is
unsettled in UK law — no output-ownership claims are made in docs/UI. **[COUNSEL]**

## Accepted / excluded summary

- **Bundle-safe (Apache/MIT/BSD):** SAM 2.1, Grounding DINO, LaMa-ONNX (OpenCV), all listed libraries.
- **User-download only (OpenRAIL flow-down):** SD 1.5 inpainting (PoC fill engine, pending E2 spike).
- **Excluded:** FLUX.1 [dev] family (non-commercial), SDXL-inpainting (licence unverified + oversized for 6GB),
  Qwen-Image-Edit and Step1X-Edit (size), PowerPaint weights (provenance), all community checkpoints
  without an in-repo licence file, Qt/PySide (LGPL/GPL-or-commercial pollutes Apache-2.0 story).
- **"Open source" claim hygiene:** OpenRAIL and FLUX-dev are not OSI-approved. Per-component
  licences stay prominent in repo, NOTICE, registry output, and first-run UI. **[COUNSEL]** review wording.

## Runtime posture

- No weight is downloaded implicitly at runtime. Fetch = explicit user action, licence shown,
  SHA-256 recorded in registry. Offline operation after install; `HF_HUB_OFFLINE=1` in engine.
- Gated HF repos (FLUX, SDXL-inpainting) need account click-through — a contract layer separate
  from copyright licence, and a reproducibility risk. Manual-download fallback documented.
