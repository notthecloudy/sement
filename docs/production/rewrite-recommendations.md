# Rewrite recommendations (E1/E2 measured — see [evaluation/results.md](../evaluation/results.md), [final-report.md](../final-report.md))

Recommendation: **no rewrite**. Evolve the PoC core; replace only what evidence condemns.

## Keep (invariants, do not redesign)

- Manifest + CAS layout and atomic save (`store.py`) — simple, correct, portable.
- Compositing invariant + `outside_diff` hard gate (`composite.py`, `engine.execute_plan`) — the product guarantee lives here.
- Plan/preview/commit lifecycle with head/stale/confidence/provider/area gates (`engine.py`) — race-safe, coded errors.
- Op ladder honesty: `degraded` flags, warp uncertainty masks, Telea never labelled semantic.
- Registry honesty: `missing_weights` over fake success; per-provider licence recorded.
- Linear `head_op` history for PoC→production v1 (branching DAG only if a real need appears).

## Replace freely (behind registry/ops interfaces)

- Segmentation provider: manual → GDINO→SAM2.1 (E1 measured, see [evaluation/results.md](../evaluation/results.md)); OWLv2/MobileSAM fallbacks if measured better.
- Fill provider: Telea → LaMa → SD1.5 (E2 measured PASS, see [evaluation/results.md](../evaluation/results.md)).
- IO codec fallback: Pillow-first only if measured format need (16-bit/EXIF) appears.

## Rust triggers (only justification for native code)

Any of ADR-0003 triggers, measured: pixel ops >30% runtime after numpy optimisation; single-binary distribution required; large-resolution mask ops bottleneck. Then: PyO3 crate behind existing op signatures, same tests/metrics. Absent a trigger, Rust adds risk without evidence (no mature Rust diffusion/detection stack for these models).
