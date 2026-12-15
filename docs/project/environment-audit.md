# Stage 0 — Repository and Environment Audit

Access date: 2026-12-15. Verified by direct inspection, not assumed.

## Repository

- Working directory: `/home/cloudy/Documents/sement`
- State at audit: empty directory, not a git repository, no files, no licence, no existing code or conventions to preserve.
- Action taken: `git init -b main` (no commits yet). No existing user work was overwritten.
- Project name: none established. `sement` (directory name) is used as a neutral internal working name only.

## Hardware

| Component | Measured |
|---|---|
| CPU | Intel Core i7-6700 @ 3.40 GHz, 8 threads |
| RAM | 31 GiB total (~23 GiB available at audit) |
| GPU | NVIDIA GeForce RTX 3050, 6144 MiB VRAM, driver 620.85.02 |
| Storage | 105 GiB free on home volume |

Implication: generative/segmentation models must fit 6 GiB VRAM with sequential load/unload and CPU-offload fallbacks. VRAM budget is a hard design constraint, recorded per provider in the capability registry.

## Operating system and toolchain

| Item | Observed |
|---|---|
| OS | Arch Linux, kernel 7.3.7-2-cachyos |
| System Python | 3.14.10 (`/usr/bin/python3`) — too new for current torch wheels; **not used** |
| uv | 0.13.15 installed user-local (`~/.local/bin/uv`) |
| Pinned runtime | Python 3.12 via uv (per architecture review; revisit only when torch publishes 3.14 wheels) |
| Network at build time | Available (PyPI and Hugging Face reachable). Runtime must work fully offline after assets are installed. |

## Risks identified at audit

1. Python 3.14 system has no ML wheel coverage — mitigated by uv-pinned 3.12 venv.
2. 6 GiB VRAM rules out SDXL/FLUX-class inpainting at useful resolutions; candidates must be measured, not assumed.
3. Segmentation quality on anime/creature/pixel-art is unproven — gated by experiment E1 before ML providers are built beyond the manual-provider baseline.
4. No licence has been chosen for project source yet; model/weight licences are assessed separately (code licence ≠ weight licence).

## Execution plan (stages)

0. This audit. 1. Deep research (segmentation, licensing/generative, frameworks — primary sources). 2. Feasibility + architecture (done: see `docs/decisions/` ADRs as written). 3. PoC planning. 4. PoC implementation: deterministic core (schema/store/compositing/colour/warp/classical-fill, manual masks) first; ML providers behind capability registry only when evidence supports them. 5. Testing/benchmarks with legally clean samples. 6. Failure analysis + PoC review. 7. Production rewrite preparation.

Non-negotiable invariants carried into every stage: local/offline-first runtime, original pixels preserved exactly outside a declared affected region (verified by byte comparison), no silent cloud fallback, no fake capability success, no bundled weights or scraped images without licence evidence.
