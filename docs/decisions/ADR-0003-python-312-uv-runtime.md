# ADR-0003: Python 3.12 pinned via uv; Python-first engine, Rust deferred by trigger

- Status: Accepted
- Date: 2026-12-15

## Context

System Python is 3.14.10. Both research lanes verified (PyPI JSON, 2026-12-15) that
cp314 wheels exist for torch 2.15.0 / onnxruntime 1.32.0 / Pillow / numpy, but torchvision
excludes exactly 3.14.1, opencv cp314 relies on abi3 wheels unproven in this stack, and
the diffusers/transformers tested matrix lags. Arch Linux target; RTX 3050 6GB.

## Decision

1. Engine runtime: **Python 3.12.x pinned via uv** (`requires-python = ">=3.12,<3.13"`). Never system 3.14 for the PoC.
2. Python-first, single-process engine. ONNX Runtime for LaMa/SAM-class inference; PyTorch/diffusers for diffusion inpainting.
3. No Rust core in PoC. Rust accelerator crate (PyO3, behind same op functions) only when a trigger fires: pixel ops >30% runtime after numpy optimisation, single-binary distribution required, or large-resolution mask ops bottleneck.
4. Runtime offline: `HF_HUB_OFFLINE=1`, weights pre-fetched with recorded hashes; providers never download.

## Alternatives considered

- Python 3.14 now: installable per wheel tags, but unproven in the full ML stack; risk concentrated exactly where the PoC can least afford it.
- Rust-first core: no mature Rust diffusion/detection stack verified for these models; would force reimplementation.
- Python 3.13: viable fallback if 3.12 wheels regress; 3.12 preferred for ecosystem conservatism.

## Consequences

uv manages a separate 3.12 interpreter; contributors must not use system python3.14.
Revisit 3.14 only with a full GPU smoke test (torch CUDA + torchvision + opencv + diffusers).

## Evidence

PyPI JSON wheel verification 2026-12-15 (both librarian lanes); `docs/project/environment-audit.md`.

## Revisit when

torchvision/diffusers publish tested 3.14 support, or a Rust trigger (above) fires.
