# ADR-0001: Project licence Apache-2.0; weights licensed separately, never bundled by project licence

- Status: Accepted (pending counsel review of flagged items)
- Date: 2026-12-15

## Context

The project must remain genuinely open source and offline-first. Candidate ML components
separate code, weights, and training-data rights; permissive code licences do not cure
restrictive weight licences. Several popular weights are non-commercial or size-infeasible
on target hardware (RTX 3050, 6GB). See `docs/research/licensing-and-provenance.md`.

## Decision

1. Project source code: **Apache-2.0**, with `NOTICE` for upstream attributions.
2. Model weights are never under the project licence. Each provider records its own
   `licence_spdx`, source URL, and SHA-256 in the capability registry.
3. Bundle only Apache-2.0/MIT/BSD weights (SAM 2.1, Grounding DINO, LaMa-ONNX via OpenCV).
4. OpenRAIL weights (SD inpainting) are user-downloaded with explicit licence acceptance,
   checksum-pinned; never silently fetched or bundled.
5. Excluded: FLUX.1 [dev] family (non-commercial), SDXL-inpainting (licence unverified),
   PowerPaint weights (no/unproven licence), community checkpoints without in-repo licence.

## Alternatives considered

- MIT: simpler, but no patent grant or NOTICE convention.
- MPL-2.0: file-level copyleft friction when bundling Python deps / future Rust parts.
- AGPL: network-copyleft deters adoption; pointless for local offline tool.
- Bundle OpenRAIL weights with Apache code: mixed-licence confusion and downstream breach risk.

## Consequences

Users must fetch OpenRAIL fill weights themselves (documented manual fallback for gated repos).
Release wording must keep per-component licences prominent; calling the combined system simply
"open source" while bundling RAIL weights would mislead. **[COUNSEL]** items in the licensing doc
must be resolved before any binary release.

## Evidence

Primary licence files and HF model cards verified 2026-12-15 (URLs in licensing doc).

## Revisit when

Counsel advises a different posture; a licence-clean fill model fits 6GB with better quality
(E2 spike); or distribution model changes (e.g. hosted weights with verified rights).
