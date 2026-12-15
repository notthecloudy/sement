# Production architecture (target; E1/E2 measured — see [evaluation/results.md](../evaluation/results.md), [final-report.md](../final-report.md))

Target shape, not current state. Current = CLI + engine core (see architecture/).

```
        ┌──────────── consumers (thin, replaceable) ────────────┐
        │  CLI (reference)   MCP server   Gradio → Tauri GUI    │
        └──────────────────────┬─────────────────────────────────┘
                               │ same Python API (Engine/Plan/Result)
        ┌──────────────────────▼──────────────── Python engine ──────────────────────┐
        │ schema/manifest · CAS store · compositing invariant · plan/preview/commit │
        │ providers behind registry: replaceable, sequential-load, honest status     │
        └─────────────────────────────────────────────────────────────────────────────┘
```

- **Python engine retained.** ADR-0003: Rust only as PyO3 accelerator behind same op functions if a trigger fires (pixel ops >30% runtime post-numpy, single-binary requirement, large-res mask bottleneck). No engine rewrite.
- **Providers replaceable.** Registry entries swap freely (detector OWLv2↔GDINO, segmenter SAM↔MobileSAM, fill Telea↔LaMa↔SD) without touching lifecycle/compositing. Availability stays honest (`missing_weights`/`license_blocked`).
- **GUI later, separate consumer.** Gradio thin client first, Tauri shell later; both call Engine API, neither reimplements ops.
- **SDK/MCP same API.** MCP tools and any future Python SDK are adapters over `Engine.build_plan/preview/commit/undo/...`; CLI proves the contract today.
- **Invariants carried over unchanged:** preservation compositing, atomic manifest+CAS, coded errors, offline runtime, per-component licences.
