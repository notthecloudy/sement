# Vision

sement edits parts of a character in a still image — recolour a garment, lengthen a limb, erase a region — while guaranteeing every pixel outside the declared affected region stays byte-identical to the input.

## Principles

1. **Preservation invariant over plausibility.** Engine-side compositing copies original pixels outside `affected`; a provider never writes the full image (`src/sement/composite.py:composite`). Verified per op by `outside_diff` hard check in `engine.py:execute_plan`.
2. **Least-destructive method first.** Deterministic Lab recolour → axial warp → classical Telea fill → (planned) LaMa → (planned) diffusion. See `docs/research/image-editing-and-reconstruction.md`.
3. **Offline-first, honest capabilities.** No telemetry, no cloud fallback, no implicit downloads. Unavailable providers report `missing_weights`, never fake success (`src/sement/registry.py`).
4. **Manual baseline always works.** Imported masks + deterministic ops demonstrate the engine with zero ML weights installed.
5. **Provenance on every region/op.** Provider id/version, params hash, seeds, metrics, degraded flag persisted in manifest (`schema.py:OpRecord`, `Provenance`).

## Non-claims

No identity/style similarity score is claimed as valid across photo/anime/creature. No amodal completion, no training, no video, no GUI in PoC. See [goals-and-non-goals.md](goals-and-non-goals.md).
