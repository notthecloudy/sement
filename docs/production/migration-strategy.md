# Migration strategy (E1/E2 measured — see [evaluation/results.md](../evaluation/results.md), [final-report.md](../final-report.md))

Strangler/progressive path; PoC projects remain valid throughout (schema v1, `extra="ignore"`).

1. **Freeze contracts first.** Manifest schema v1, CAS layout, Plan/Result dict shapes, CLI JSON/errors are the compatibility surface. Any change = schema_version bump + migration note here.
2. **Land providers behind registry** (E1 segmentation, E2 fill) without touching lifecycle. Old projects keep working: manual regions remain valid inputs to every op.
3. **Add MCP adapter** over Engine API; CLI unchanged. Then Gradio thin client; Tauri only after Gradio proves the GUI contract.
4. **Optional accelerators** (Rust/PyO3, Pillow-first IO) measured against benchmarks, swapped behind op functions, old path kept until parity proven.
5. **Data migration:** none needed while schema v1 holds. If v2 lands: loader accepts v1 (`model_validate` + defaults), rewrites on next save; blobs untouched (hash-addressed, format-agnostic).
6. **Rollback:** every step is additive (new provider entry, new consumer). Reverting = flip registry status/op default; project dirs written by newer code still load if schema unchanged.

Gate discipline: no step ships on plans — E1 gates ML segmentation claims, E2 gates diffusion, E3 gates warp scope, benchmarks gate production readiness.
