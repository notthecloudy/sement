# Production architecture — overview (target)

Status: **target design, supersedes Phase-1 drafts**
[`production-architecture.md`](../production-architecture.md) (20 lines) and
[`implementation-roadmap.md`](../implementation-roadmap.md) (M1–M6 numbering).
Milestone numbering in this document set is **M0–M4** (see Requirements
traceability matrix). Current landed code remains PoC `be2f992` plus
Validation-2 lanes; nothing here claims a feature is built until its
milestone exit criteria pass.

Sibling docs in this set:

| Doc | Owns |
|---|---|
| [requirements.md](requirements.md) | FR/NFR catalogue + traceability matrix |
| [system-boundaries.md](system-boundaries.md) | Process/trust boundaries, what must not cross them |
| [domain-model.md](domain-model.md) | Entities, lifecycles, invariants, identity rules |
| [region-and-structure-model.md](region-and-structure-model.md) | Schema-v2 regions, relations, migration |
| [ADR-0004](../../decisions/ADR-0004-language-runtime-strategy.md) | Python 3.12 retained; Rust shell/accelerator triggers |
| [ADR-0005](../../decisions/ADR-0005-region-model-v2.md) | Region model v2 + proposal lifecycle |

## 1. Purpose

sement is an offline-first, deterministic image-editing engine for
character images: a user (or an agent) selects a part, previews an
operation, and commits it only if the preview is right. The engine — not
any UI, model, or MCP tool — owns edit semantics: plan hashing, affected
area, compositing, and the guarantee that pixels outside the affected
area are byte-identical.

Production scope adds three things the PoC does not have: (1) a proposal
lifecycle so ML output is a draft a human accepts, never a silent
replacement; (2) a desktop shell usable for real manual editing
(16 MP images, pen input); (3) hybrid storage (`project.db` + CAS blobs +
`manifest.json` snapshot) so lock, GC, verify and query needs are met
without giving up a portable, diffable project directory.

## 2. Evidence summary (binding)

Source: [final-report.md](../../final-report.md) (PoC),
[validation-2/report.md](../../validation-2/report.md),
[segmentation-results.md](../../validation-2/segmentation-results.md),
[confidence-calibration.md](../../validation-2/confidence-calibration.md),
[structural-editing-results.md](../../validation-2/structural-editing-results.md).
Status vocabulary: **Demonstrated** = works as claimed in measured scope ·
**Demonstrated with limitations** = works, measured limits apply ·
**Experimental** = mechanism exists, evidence mixed/insufficient ·
**Not demonstrated** = evidence says do not claim it.

| Capability | Status | Binding evidence |
|---|---|---|
| Preservation invariant (outside affected = byte-identical) | Demonstrated | Outside-diff 0 in every measured run: Phase-1 benchmark 12/12, Validation-2 structural all completed cases, segmentation oracle separation |
| Manual selection workflow (import masks, manual-first editing) | Demonstrated | Exact programmatic masks + compositing invariant; reliable path for all parts except single-person photos |
| Automatic part localisation (GDINO prompt → box) | Experimental | 57/143 = 39.9% correct (IoU ≥ 0.5); pixel art 15.6% (5/32, median IoU 0.053); `arm_left` 1/14 — left/right collapse (left prompts return right-limb boxes, e.g. IoU 0.916 vs `leg_right` GT) |
| Segmentation provider architecture (GDINO→SAM2 behind registry) | Demonstrated with limitations | Oracle (GT-box) median IoU 0.936 cleaned vs pipeline 0.287: SAM is fine given a box; GDINO box semantics are the bottleneck. SAM `predicted_iou` ≈ 0.98 even on wrong boxes (box–mask fit, not correctness) |
| Axial warp extend/shorten (in-canvas) | Demonstrated with limitations | Endpoint errors 0.8–5.5 px in-canvas, but **every** completed case is `limited` (structural holes / degraded flag); pixel extend off-canvas is unsupported (S7: 47.3 px error) |
| Structural move | Experimental | One case (S9: rotation+axial-scale about anchor, endpoint err 3.7 px, no bending); vacated fill poor (MAE 27.49, ghost visible) |
| Reconstruction — LaMa (erase/hole) | Demonstrated with limitations | Extend hole MAE 8.30 → 8.46 with LaMa stage-2 (≈ no gain); **vacated fill on shorten made it worse** (MAE 1.50 → 6.80) than warp-only |
| Reconstruction — SD inpaint | Demonstrated with limitations | Phase-1 E2 PASS (19.07 s, 1259.6 MB inference peak vs 60 s kill line) but artifacts; unattended use blocked |
| Confidence / autonomous proceed | **Not demonstrated** | Detection Brier 0.2416 ≥ base-rate 0.2397, AUC 0.635; SAM `pred_iou` Brier 0.5696, AUC 0.545; documented ≥0.75 auto tier would auto-proceed at 40% eval error (n=10) — that tier was never implemented in code (only `CONFIDENCE_GATE = 0.45`, `engine.py:51`) |
| Generative safety behaviour | Demonstrated with limitations | Validation-2: default-on checker + `E_SAFETY_BLOCKED` never commits a black frame, but falsely blocks benign abstract fill (C2). Explicit policy decision still required (final-report F7) |
| Multi-character `analyse` | Not demonstrated | Single-figure assumption (all regions attach to first character, `engine.py:358-359`); F9 |
| Desktop GUI | Not demonstrated | No GUI exists in PoC. Tauri shell is target-only, gated by the spike in ADR-0004 |

Consequence for every doc in this set: **ML output is a proposal**.
Nothing auto-accepted, auto-committed, or score-gated on current evidence.

## 3. System diagram

```mermaid
flowchart LR
    subgraph Desktop["Desktop app (Tauri 2.x shell)"]
        UI["TypeScript frontend<br/>WebGL2 tiled canvas, 512px tiles"]
        SUP["Rust supervisor only<br/>spawn / health / cancel / restart"]
        UI -->|"invoke (typed commands)"| SUP
    end
    subgraph Sidecar["Python sidecar process (PyInstaller)"]
        RPC["stdio newline JSON-RPC<br/>pixels as file / CAS refs, never base64 per stroke"]
    end
    SUP -->|"stdio JSON-RPC"| RPC
    subgraph Core["Engine core (Python 3.12, in-process library)"]
        ENG["Engine: plan → preview → commit<br/>compositing invariant · hash-chain · single-writer lock"]
        REG["Provider registry<br/>capabilities, honest missing_weights"]
        STORE[("Store: project.db (SQLite)<br/>+ SHA-256 CAS blobs + manifest.json snapshot")]
        ENG --> REG
        ENG --> STORE
    end
    RPC --> ENG
    REG -->|"SegmentProvider / InpaintProvider protocols"| PROV["Providers: manual · classical-telea<br/>core-color · core-warp · lama-onnx<br/>grounding-sam · sd-inpaint (optional tier)"]
    CLI["CLI (reference client)"] --> ENG
    SDK["Python SDK"] --> ENG
    MCP["MCP server — separate Python stdio process<br/>mcp==2.3.0, workspace-scoped tools"] -->|"Engine API, same lock"| ENG
    MCP -.->|"never a child of the sidecar"| RPC
```

Reading rules:

- The **only** path from desktop UI to pixels is
  UI → supervisor → sidecar RPC → engine. The frontend renders tiles and
  rasterises mask strokes client-side; it contains no edit mathematics.
- CLI, SDK and MCP are **engine clients**, not alternative engines. MCP
  runs as its own process (launched by the agent host), never spawned by
  Tauri, and contends for the same single-writer lock.
- Providers sit behind the registry (`providers/base.py` protocols:
  `SegmentProvider.segment`, `InpaintProvider.inpaint`). The store is
  reached only through the engine — providers receive arrays/blobs and
  return drafts/candidates, never project paths.

## 4. Component dependency diagram

```mermaid
flowchart TD
    FE["TS frontend<br/>(render, input, tiles)"]
    SHELL["Tauri shell + Rust supervisor<br/>(process lifecycle only)"]
    RPC["Sidecar JSON-RPC adapter<br/>(protocol ∥ Engine API)"]
    ENG["Engine core<br/>(schema, plans, ops, composite)"]
    REG["Provider registry"]
    STORE["Store<br/>(project.db + CAS + snapshot)"]
    PROV["Provider impls<br/>(manual, classical, ML tiers)"]
    CLI["CLI"]
    MCP["MCP adapter<br/>(tools ∥ Engine API)"]
    SDK["Python SDK<br/>(typed Engine facade)"]

    FE --> SHELL
    SHELL --> RPC
    RPC --> ENG
    CLI --> ENG
    MCP --> ENG
    SDK --> ENG
    ENG --> REG
    ENG --> STORE
    REG --> PROV
    PROV -.->|"arrays / mask bytes only;<br/>no store, no project paths"| ENG
```

Dependency law: arrows point toward the engine core; adapters depend on
engine, engine never depends on an adapter. A provider may be swapped
(detector OWLv2↔GDINO, fill Telea↔LaMa↔SD) without touching lifecycle
or compositing — Demonstrated with limitations (registry swap is proven;
each candidate provider's quality is its own evidence row above).

## 5. Design principles

1. **Preservation is engine-enforced, never model-trusted.** Model output
   outside the mask is never trustworthy (Phase-1 E2 raw mean diff
   10.755). Engine compositing guarantees outside-affected pixels are
   byte-identical; a non-zero `outside_diff` fails the op.
2. **Manual-first, ML-as-draft.** Manual masks work with zero weights on
   CPU (Demonstrated). ML `analyse()` appends proposals; only an explicit
   accept (user or agent actor) creates an accepted region.
3. **No silent replacement, no in-place mutation.** Region mask records
   and the source image are immutable. Correction = new record; the old
   record is superseded via a `SUPERSEDES` relation.
4. **Deterministic core, honest providers.** Same plan + seed + provider
   ⇒ same output blob (S10 determinism rerun matched SHA-256 exactly).
   Providers report `available` / `missing_weights` / `license_blocked`;
   unavailable means refused before any write, never a silent fallback.
5. **Offline runtime.** No downloads, telemetry, or shell execution in
   engine/CLI/MCP/sidecar inference paths. Weights are user-supplied,
   hash-pinned, and live outside the project. Optional generative-tier
   download is a user-triggered desktop-layer action only.
6. **Blob before reference.** Write order is always: blob-store fsync →
   DB transaction. A crash leaves an orphan blob (GC-able), never a
   dangling reference.
7. **Pixels are files, not protocol payloads.** RPC/UI/MCP move CAS
   references and file paths; base64-per-stroke and pixel arrays in
   JSON-RPC are forbidden (16 MP frames do not belong in a text pipe).
8. **Evidence-tagged claims.** Every capability statement carries
   Demonstrated / Demonstrated with limitations / Experimental /
   Not demonstrated, per Validation-2. A score is not a probability
   until a stratified calibration at much larger n says so.
9. **Storage: DB authoritative, snapshot for humans.** `project.db`
   (SQLite stdlib, journal `DELETE`, `synchronous=FULL`, `user_version`
   migrations) is authoritative; generated `manifest.json` is the
   diffable/portable snapshot. WAL is rejected: a movable project
   directory must not depend on `-wal`/`-shm` sidecar files travelling
   with a copy.
10. **One writer.** A per-project write lock serialises sidecar, CLI,
    SDK and MCP writers. Second writer fails fast with a coded error;
    there is no silent merge.

Storage dissent, recorded: the oracle review preferred CAS+manifest
only, with SQLite revisited only on triggers (multi-project library,
>10k ops, concurrent editors). This blueprint adopts the hybrid at
**M0-hardening** because lock/GC/verify/query needs land there. If
project scales stay tiny (single project, ≪10k ops, one editor),
simplifying back to manifest-only is the documented fallback — the
`manifest.json` snapshot keeps that door open.

## 6. Worked data-flow: open → analyse → accept → preview → commit → export

Sequence description (actor in brackets):

1. **Open** [user via desktop / agent via MCP / operator via CLI].
   Supervisor spawns the sidecar (or the client imports the engine),
   engine acquires the single-writer lock, loads `project.db`, verifies
   the snapshot hash if present, and returns project + head image
   reference. Frontend builds the tile pyramid (512 px tiles, LRU cache)
   from the head blob; the original source blob is never mutated.
2. **Analyse** [user/agent requests labels]. Engine runs the segment
   provider session (ProviderSessionManager single-flight cache, LRU
   eviction under the 6 GB VRAM envelope — target state; today each
   call reloads: GDINO load probe 3.417 s, SAM2 0.292 s). Each draft becomes a **proposal** region
   record: engine-minted UUID (provider IDs ignored), `status=proposal`,
   provenance `{provider_id, provider_version, prompt, source_head_op,
   source_image_hash}`, `label=None` for new grounding drafts (see
   confidence policy — detection score is never aliased into `label`).
   A detection score < 0.35 attaches a warning string at analyse time
   only; no band is stored. Existing accepted regions are untouched.
3. **Accept / correct** [user; agent may propose, user confirms for
   destructive acceptance]. Accept flips `status` proposal → accepted
   in one transaction. Correcting a mask creates a **new** accepted
   record `derived_from=[old]`, and the old record becomes `superseded`
   via `SUPERSEDES` (old → new direction defined in region model).
   Manual import/creation enters directly as `accepted`. The preview
   overlay the user accepted against is the proposal's own mask blob —
   what you saw is what is accepted.
4. **Plan** [either actor]. `build_plan` resolves the selection
   (region UUID, or character+label unambiguously), rejects
   non-accepted or stale regions with `E_INVALID_REGION` /
   `E_STALE_PLAN`, checks affected area (0 < fraction ≤ 0.95), and
   stamps the plan with `head_op`, input blob, params, provider, seed,
   and `actor` (`user|agent` — new in production, absent in PoC).
5. **Preview** [either actor]. Engine executes the op on a candidate,
   composites engine-side, and verifies `outside_diff == 0` before
   writing preview/candidate/affected/uncertainty blobs to CAS
   (staged sets — hole, vacated, footprint — live in the OpRecord stage
   blobs, never in region records, unless the user accepts a copy as a
   region). Desktop streams tile updates over RPC by CAS ref; commit
   happens only on pointer-up / explicit confirm, never per stroke.
6. **Commit** [user confirm; agent only with confirm flag; degraded
   results additionally require persisted `confirm_degraded=true`].
   One DB
   transaction appends the `OpRecord` (hash-chain:
   `SHA256(prev || type || params || in || out || provider || seed)`,
   `parent_id` = previous head), advances head, marks intersecting
   regions stale (recomputed `geometry_head_op` cache), writes the new
   snapshot. Reject discards the pending result and its unreferenced
   blobs. Undo/redo move the head pointer; commit-after-undo truncates
   the redo tail (current PoC behaviour, retained).
7. **Export** [either actor]. Engine composites/writes the head image
   to a user-chosen path outside the project. Export never writes into
   CAS and never mutates the source blob. SD-inpaint export of a
   safety-blocked candidate is impossible: blocked results are flagged
   `E_SAFETY_BLOCKED` and never become previews (Demonstrated with
   limitations — benign C2 false positive is the known cost).

## 7. Traceability pointer

Requirement → component doc → milestone (M0–M4) → test evidence
(existing/planned, with Validation-2 refs) lives in the traceability
matrix in [requirements.md §4](requirements.md#4-traceability-matrix).
Normative field-level contracts: [domain-model.md](domain-model.md) and
[region-and-structure-model.md](region-and-structure-model.md).
Decisions: ADR-0004 (runtime/shell), ADR-0005 (region model v2).
