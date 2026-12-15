# Licensing and dependencies — register, bundle rules, SBOM discipline

Governing decision: ADR-0001 (project Apache-2.0; weights licensed separately, never bundled under the project licence). Unresolved **[COUNSEL]** items from the Phase-1 licensing review must be cleared before any binary release. This document is the production register: every adopted dependency and weight carries an SPDX id or a recorded restriction.

## 1. Bundle composition rules

- **Code:** Apache-2.0 project. NOTICE file lists upstream attributions.
- **Weights ship-adjacent only if Apache-2.0/MIT/BSD.** Anything else is user-download-only, checksum-pinned, licence-accepted explicitly at install time.
- **Base desktop bundle:** manual, classical-telea, core-colour, core-warp, LaMa only. No torch, no GDINO/SAM/SD weights.
- **Optional downloadable extras:** torch stack + GDINO/SAM/SD weights, installed via the provider manager with size + SHA-256 + licence shown before bytes move. Until installed and hash-verified, status is honest `missing_weights`.
- **Never bundled:** OpenRAIL-M SD weights (user-download-only), gated Hugging Face repos, FLUX.1 [dev] (non-commercial), SDXL-inpainting (licence unverified), PowerPaint (no/unproven licence), community checkpoints without in-repo licence.

## 2. Dependency register (adopted)

SPDX licence ids; "verify at lock" marks entries whose exact SPDX string must be confirmed against the pinned release's licence file before packaging (recorded here so the check is not forgotten, not because the verdict is in doubt).

| Component | Role | Licence (SPDX) | Notes |
|---|---|---|---|
| Python 3.12 (uv-managed) | Engine runtime | PSF-2.0 | ADR-0003 pin |
| numpy | Array ops | BSD-3-Clause | Core dep |
| Pillow | Image I/O | HPND (verify at lock) | Palette-PNG correctness is why it won tech-eval |
| opencv-python-headless | Classical ops (Telea, colour maths) | Apache-2.0 (**main modules only**) | **contrib modules rejected by default** — several are GPL/non-free; enabling any contrib module requires a register entry + counsel check |
| pydantic >=2 | Schema validation | MIT | Core dep |
| mcp ==2.3.0 | MCP SDK (Python server) | MIT | Pinned; thin-client official SDKs transitioning MIT→Apache-2.0 — register per contribution (§4) |
| onnxruntime >=1.32.0 | LaMa (and future ONNX) inference | MIT | Core dep |
| torch ==2.6.0 | GDINO/SAM/SD inference | BSD-3-Clause | Generative extra; hard-paired with torchvision |
| torchvision ==0.21.0 | transformers Sam2 requirement | BSD-3-Clause | Upgrades move with torch as a tested unit |
| transformers >=5.27.1 | GDINO/SAM2 runners | Apache-2.0 | Float pin today — must be exact-locked for release |
| diffusers ==0.43.0 | SD inpaint runner | Apache-2.0 | Pin discipline as above |
| accelerate >=1.16.0 | diffusers offload support | Apache-2.0 | — |
| pytest | Tests | MIT | Dev only, never shipped |
| SQLite | Project DB (Docs-B storage) | Public domain operand | `sqlite3` stdlib; no licence friction |
| Tauri 2.x (shell) | Desktop shell | MIT-or-Apache-2.0 → **Apache-2.0 leg** | Pinned stable 2.x, not 3.0 alpha (ADR-0008) |
| PyInstaller | Sidecar packaging | GPL-2.0-or-later (tooling) | Build tool only; bootloader exception applies — **[COUNSEL] confirm at packaging** that frozen-app distribution terms are satisfied and recorded in NOTICE/SBOM |

Rejected-by-licence (recorded so they stay rejected): Qt LGPL-3.0-only + GPL module traps for the shell role; Slint custom royalty-free/GPL/commercial; FastSAM (AGPL); RVM (GPL-3.0); EdgeSAM/InsightFace weights, SegFormer (non-commercial terms).

## 3. Weights register

| Weights | Licence | Distribution | Known size / hash |
|---|---|---|---|
| Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`) | Apache-2.0 | Optional extra (downloadable, hash-verified) | ~0.69 GB; **SHA-256 to record at packaging** |
| SAM 2.1 hiera-small (`facebook/sam2.1-hiera-small`) | Apache-2.0 | Optional extra | ~176 MB; **SHA-256 to record at packaging** |
| LaMa ONNX (`opencv/inpainting_lama`, inpainting_lama_2025jan.onnx) | Apache-2.0 | **Base bundle** | 92,591,623 bytes; SHA-256 `7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2` |
| SD1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`) | CreativeML OpenRAIL-M | **User-download-only, never bundle** | Size/hash recorded at user install; explicit licence acceptance |
| Gated HF repos (any) | Per-repo | **Never bundle/fetch by runtime** | Manual local-snapshot path only (env var) |

Per ADR-0002/ADR-0001 evidence, GDINO/SAM/SD SHA-256 digests **were not recorded in measured evidence** — production packaging must record them before any "hash-verified" claim is made in UI or docs.

## 4. SBOM and per-contribution recording

- **SBOM at packaging:** every release artifact (sidecar binary, shell installer, extras) ships with a generated SPDX SBOM. No hand-maintained licence lists in release notes.
- **Thin clients (TS/C#/Go/Rust):** official MCP SDKs differ per ecosystem and are mid-transition (MIT → Apache-2.0). Each contribution records its SDK's SPDX id **at adoption time**; the Python server's MIT pin does not transfer.
- **PyO3 / maturin** (future Rust accelerator, MIT-or-Apache-2.0): register when/if the ADR-0003 trigger fires; not adopted now.
- **Lockfiles are licence evidence.** `uv.lock` pins resolve to exact artefacts; the SBOM is generated from the lock, not from `pyproject.toml` ranges. Float pins (`transformers>=5.27.1` today) must become exact before release.

## 5. Release gates

1. All **[COUNSEL]** items resolved (PyInstaller terms, any contrib-module question if ever revisited, OpenRAIL user-acceptance wording).
2. Weights digests recorded for GDINO/SAM; SD hash-verification exercised end-to-end in the provider manager.
3. SBOM generated and attached to artifacts; NOTICE updated.
4. No bundled artifact contains OpenRAIL-M or gated weights — checked in packaging CI, not by eyeball.
