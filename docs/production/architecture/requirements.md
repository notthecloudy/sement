# Production architecture — requirements

Status: **target**. Milestones **M0–M4** supersede the Phase-1 draft
M1–M6 numbering in [`implementation-roadmap.md`](../implementation-roadmap.md):

| Milestone | Scope (one line; normative definitions in `implementation-roadmap.md` of this set) |
|---|---|
| **M0 — Harden the engine** | Schema v2 + migration loader, proposals-vs-accepted split + `accept_proposal`, hybrid storage (`project.db`+CAS+snapshot, DB hash-chain), project lock, per-result pending, blob GC, `verify`, ProviderSessionManager (single-flight cache, LRU eviction), confidence fix (remove `CONFIDENCE_GATE` refusal, end `label==detection` aliasing), off-canvas refusal `E_OFF_CANVAS`, degraded-commit block (`confirm_degraded`) |
| **M1 — Manual editor, engine-complete** | In-engine manual mask ops (brush/polygon/lasso/grow/feather/invert/combine), accept/correct flow end-to-end, recolour + classical/LaMa fill preview→commit→undo→export, structural preview behind the degraded gate, `actor` on ops |
| **M2 — Desktop (spike-gated)** | Spike first (16 MP tiled WebGL2 pan/zoom, pen pressure/coalesced on WKWebView/WebKitGTK/WebView2, sidecar round-trip); pass ⇒ Tauri 2.x + Rust supervisor + TS canvas + PyInstaller sidecar, fail ⇒ Electron shell-only. Provider manager (explicit confirm w/ size+SHA-256+licence, cancellable, hash hard-fail). Licensing/SBOM gate before binary release (M2 is first binary candidate) |
| **M3 — Auto-drafts (entry-gated)** | Starts **only if** localisation materially beats the Validation-2 baseline (39.9% correct) on the harness split **and** left/right is fixed per stratum (e.g. `arm_left` ≥70% where measured). Proposals-only, preview-confirm, always explicit accept. No gate pass ⇒ M3 does not start |
| **M4 — Structural (staged pipeline)** | Axial warp unfused → vacated-background reconstruction first (the measured open problem) → destination/hole handling → per-stage validation gates. Bend/pose only after reconstruction passes |

Every capability claim below is tagged per Validation-2:
**Demonstrated** / **Demonstrated with limitations** /
**Experimental** / **Not demonstrated**.

## 1. Functional requirements

### Ingestion (FR-ING)

- **FR-ING-1** Create a project from a local image file (PNG/JPEG/WebP as
  decoded by the existing Pillow/OpenCV path): store source bytes as a
  CAS blob, record `width/height/kind/rights_note`; source blob is
  immutable thereafter. *(Demonstrated — PoC `init_project`.)*
- **FR-ING-2** Image kinds (`photo`, `pixel_art`, illustration, render)
  are recorded at ingest and consulted by ops (pixel-art refusal for
  generative fill; nearest-neighbour modes). *(Demonstrated with
  limitations — kind is a free string today; production enumerates it.)*
- **FR-ING-3** Opening a project verifies blob presence for every DB
  reference before any write path; a missing blob is a coded error
  (`E_BLOB_MISSING`), never a silent skip. *(Planned — M0.)*

### Understanding / analyse (FR-UND)

- **FR-UND-1** `analyse(labels)` runs a segment provider on the **head**
  image and **appends proposal regions only**; it must never replace,
  delete, or re-status accepted regions. (Fixes current
  `engine.py:457` replacement.) *(Mechanism Demonstrated with
  limitations; lifecycle behaviour is M0.)*
- **FR-UND-2** Each proposal carries provenance
  `{provider_id, provider_version, prompt, source_head_op, source_image_hash}`
  plus per-field confidence `{detection, label, mask_iou_pred}` kept
  separate. New grounding drafts write `label=None`; `mask_iou_pred`
  is diagnostic-only and forbidden in any gating path (lint/test guard
  planned). *(M0; evidence: detection Brier 0.2416 ≥ base 0.2397, AUC
  0.635; SAM pred_iou Brier 0.5696, AUC 0.545 — Confidence lane.)*
- **FR-UND-3** Detection score < 0.35 at analyse time produces a warning
  string in the analyse response only. No band is stored. Any future
  band must carry `{stratum, n, precision, coverage, dataset_hash}`
  from a stratified calibration at much larger n (current n=143
  supports no band; the documented ≥0.75 auto tier errs 40% at n=10 and
  was never implemented in code). *(M0 warning; band: Requires
  additional research.)*
- **FR-UND-4** Multi-character images: proposals are per-character where
  the provider supports instances; until then the single-character
  assumption must be an explicit warning on every analyse response, not
  a silent attach to character[0]. *(Not demonstrated today — F9;
  only on M3-grade evidence per roadmap cross-cutting rule.)*
- **FR-UND-5** Landmarks/appearance may be computed for accepted regions
  (advisory only; never gate an op). *(Demonstrated — PoC appearance.)*

### Regions (FR-REG)

- **FR-REG-1** Regions are flat records in `regions[]` with a parallel
  `relations[]` list (`PART_OF`, `OCCLUDES`, `DERIVED_FROM`,
  `SUPERSEDES`). `depth_rank` and `occluded_by` are derived caches, not
  authored fields. Full contract: [region-and-structure-model.md](region-and-structure-model.md). *(M0; schema v1 has only
  `PART_OF`/`OCCLUDES` — `schema.py:174`.)*
- **FR-REG-2** Lifecycle: `proposal → accepted → superseded`, plus
  `rejected` (terminal, retained for audit). Manual import/creation =
  `accepted` directly. Correction = new accepted record + `SUPERSEDES`;
  masks are immutable per record. *(M0.)*
- **FR-REG-3** `scope` is `character` or `scene`. Scene regions
  (background, props) have `character_id=null` — no fake character is
  invented to hold them. *(M0.)*
- **FR-REG-4** Custom labels (outside the seed set) are first-class:
  `custom=true`, label stored verbatim, promptable in analyse.
  *(Demonstrated — PoC `is_custom_label`.)*

### Selection — manual and AI (FR-SEL)

- **FR-SEL-1** Manual selection: import masks (JSON/file), draw/paint
  strokes in the desktop canvas (rasterised client-side, committed on
  pointer-up only), erase/refine strokes, save stroke-derived mask as a
  new accepted region. *(Import Demonstrated; desktop strokes M2.)*
- **FR-SEL-2** AI selection: user picks from proposal list (label,
  character, detection score shown as a raw score, never as a
  probability); accept/reject/correct per proposal. *(M0 lifecycle,
  M2 UX.)*
- **FR-SEL-3** Selection resolution by region UUID, or by
  character+label only when unambiguous (`E_NO_TARGET` /
  `E_AMBIGUOUS` otherwise — existing semantics retained).
  *(Demonstrated.)*
- **FR-SEL-4** Merge / split / combine / invert are operations that
  create derived region records (see region model §5); none mutates a
  mask in place. *(M1 engine ops, M2 gestures.)*

### Editing operations (FR-EDIT)

- **FR-EDIT-1** Colour (recolour): target colour/strength/feather on an
  accepted region; outside-affected output byte-identical.
  *(Demonstrated — synthetic 12/12; real-image quality limited by mask
  quality, see FR-UND evidence.)*
- **FR-EDIT-2** Warp (axial stretch/move): extend/shorten/move within
  the proven envelope (rotation+axial scale about anchor; scale
  ∈ [0.7, 1.6]; no bending — bending is new warp math, not a parameter).
  Off-canvas targets are refused with `E_OFF_CANVAS` — refusal, no
  clamp (S7 evidence: silent clipping produced a 47.3 px endpoint
  error). *(Demonstrated with limitations — every in-canvas case
  limited by holes; move Experimental, n=1. Refusal M0; preview
  behind degraded gate M1; staged form M4.)*
- **FR-EDIT-3** Fill/erase: classical Telea (default), LaMa ONNX
  (erase/hole tier only). *(Demonstrated with limitations.)*
- **FR-EDIT-4** All ops run plan → preview → commit/reject. Preview
  writes candidate/affected/uncertainty (+ stage sets) blobs only;
  commit is the single head-advancing transaction. *(Demonstrated.)*

### Reconstruction (FR-REC)

- **FR-REC-1** Structural ops are staged: target/identity →
  affected-expansion (destination footprint + **hole set** +
  **vacated set** as first-class stage blobs) → reconstruction →
  transform → composite → validate. Hole fill and vacated fill are
  different problems and are validated separately. *(Experimental —
  stages 2–3 fused today; staged form is M4.)*
- **FR-REC-2** LaMa must not be presented as generic stage-2 rescue:
  vacated fill was strictly worse than warp-only (MAE 6.80 vs 1.50 on
  shorten; move ghost MAE 27.49). Vacated-region reconstruction behind
  an occluder needs background/occluder reasoning — *Requires
  additional research*, not a provider swap. *(Not demonstrated; M4
  exists to attack exactly this, vacated-background first.)*
- **FR-REC-3** Generative fill (SD-inpaint) is an **optional-download
  tier**, user-triggered via the M2 provider manager, hash-pinned,
  licence-gated (CreativeML OpenRAIL-M; never bundled). Pixel-art
  sources are refused at plan time. Safety policy is explicit and
  default-on with `E_SAFETY_BLOCKED` (blocked candidate never becomes
  a preview/commit); known cost: benign abstract fills can be falsely
  blocked (C2). *(Demonstrated with limitations; final-report F7
  remains the explicit product/legal sign-off recorded at install.)*
- **FR-REC-4** Degraded results (`degraded=true`, holes, uncertainty
  sets) are surfaced in preview metrics and history, never hidden.
  *(Demonstrated — PoC flags; M1 surfacing parity.)*

### Validation (FR-VAL)

- **FR-VAL-1** Every executed plan computes `outside_diff` over the
  feathered affected area; non-zero fails the op before any blob is
  committed. *(Demonstrated everywhere measured.)*
- **FR-VAL-2** Plan-time gates: target region exists, `accepted`,
  not stale, affected fraction ∈ (0, 0.95], provider available,
  pixel-art refusal where applicable, off-canvas warp targets refused
  (`E_OFF_CANVAS`). Violations raise coded errors
  (`E_INVALID_REGION` for non-accepted, `E_STALE_PLAN`, `E_NO_TARGET`,
  `E_AMBIGUOUS`, `E_PROVIDER_MISSING`). Accepted regions are **not**
  score-gated — proposal status is the gate. *(M0; replaces the PoC
  `CONFIDENCE_GATE=0.45` plan gate, `engine.py:51,551-559`.)*
  Commit-time gate: a `degraded` result commits only with explicit
  persisted `confirm_degraded=true`, else `E_DEGRADED_UNCONFIRMED`
  (reverses PoC silent degraded commit). *(M0.)*
- **FR-VAL-3** Structural previews report endpoint error and stage-set
  sizes (hole/vacated px) where computable, with the Validation-2
  verdict thresholds: ≤15 px pass, 15–40 px degraded, >40 px fail.
  Off-canvas endpoints are refused at plan time (FR-EDIT-2), not
  reported after clipping. *(M1 preview surfacing; M4 per-stage.)*
- **FR-VAL-4** A `verify` command checks: DB↔snapshot consistency,
  hash-chain integrity, every referenced blob present and hash-correct,
  relation targets exist, derived caches match recomputation.
  *(M0.)*

### Storage & history (FR-STO)

- **FR-STO-1** Project dir layout: `project.db` (SQLite stdlib, journal
  `DELETE`, `synchronous=FULL`, `user_version` migrations) + `blobs/`
  SHA-256 CAS (exists today, `store.py:32-55`) + generated
  `manifest.json` snapshot. DB is authoritative; snapshot is
  regenerated in the commit/analyse/accept transaction and is
  diffable/portable. *(M0. Today: manifest-only — transitional fallback
  acceptable in M0 only, documented as such; v1 projects migrate via
  importer, FR-STO-6.)*
- **FR-STO-2** Write order: blob write + file fsync + **directory fsync
  after rename** (new — current `_atomic_write_bytes` fsyncs the file
  only, `store.py:15-29`), then DB transaction. Crash ⇒ orphan blob
  only, never a dangling reference. *(M0.)*
- **FR-STO-3** Op history is an append-only hash-chain: each `OpRecord`
  stores `parent_id` (prior head) and `op_hash =
  SHA256(prev_hash || type || params || input_blob || output_blob ||
  provider_id || seed)`. Undo/redo move the head pointer; branching
  history remains out of scope until triggered. *(M0, in `project.db`;
  today ops are a plain list, `schema.py:196-209`.)*
- **FR-STO-4** Blob GC: delete blobs unreachable from source, regions
  (all statuses), ops (chain + redo tail), stage sets and pending
  results; GC is explicit (`gc` verb / desktop action), dry-run by
  default, and reports candidate count/bytes first. *(M0, with
  `verify`; today reject deletes only the rejected result's
  unreferenced blobs.)*
- **FR-STO-5** Single-writer lock per project (lockfile + DB write
  transaction). Sidecar/CLI/SDK/MCP writers serialise; a second writer
  gets `E_PROJECT_LOCKED`. No WAL (movable-project copy hazard).
  *(M0.)*
- **FR-STO-6** v1 importer: manifest-only project → hybrid project,
  preserving blob hashes and legacy region/character IDs; emits a
  migration report (counts, legacy-accepted model regions flagged).
  Manifest-only remains acceptable only as the M0 transitional fallback
  and as an export format. *(M0.)*
- **FR-STO-7** Simplify-back trigger (oracle dissent, recorded):
  if a shipped version's real projects stay single-editor and ≪10k ops
  with no library feature, manifest-only storage may replace `project.db`
  behind the same store API. Revisit triggers the other way: multi-project
  library, >10k ops, concurrent editors. *(Cross-cutting revisit,
  not a scheduled milestone.)*

### Providers (FR-PRV)

- **FR-PRV-1** Providers implement the existing protocols
  (`SegmentProvider.segment(image, prompt)`,
  `InpaintProvider.inpaint(image, mask, params)`, `base.py:50-60`)
  behind the registry with honest `status/reason`
  (`available|missing_weights|missing|unavailable`), licence SPDX and
  VRAM estimate. *(Demonstrated.)*
- **FR-PRV-2** Provider session management: a single manager owns model
  sessions — single-flight cache (load once, concurrent requests share
  the load), LRU eviction when the resident set would exceed the 6 GB
  VRAM envelope, explicit unload/reset, exception eviction (a throwing
  provider's session is evicted and reported, next request reloads).
  Per-call loads today (GDINO 3.417 s + SAM2 0.292 s probes; median
  per-image segment wall 5.07 s programmatic / 1.79 s COCO, load
  included) are the defect this fixes. Target state is a requirement,
  not a measurement. *(M0; F12.)*
- **FR-PRV-3** Weights are resolved from user-configured local paths
  (env vars today: `SEMENT_GDINO_MODEL`, `SEMENT_SAM2_MODEL`,
  `SEMENT_LAMA_MODEL`, `SEMENT_SD_INPAINT_MODEL`), hash-pinned where
  recorded, never downloaded by engine/CLI/MCP/sidecar, never stored in
  the project. *(Demonstrated. LaMa 92,591,623 bytes, SHA-256 recorded;
  GDINO/SAM2/SD hashes not yet recorded — recording task at the M2 licensing gate.)*
- **FR-PRV-4** Provider result types are typed drafts (mask bytes,
  bbox, per-field confidence, provenance) — never `Region` records with
  engine identity. The engine mints UUIDs and ignores provider IDs.
  *(M0; today `grounding-sam` emits `region-{n}` IDs, `:448`.)*
- **FR-PRV-5** Base bundle = manual / classical-telea / colour / warp /
  LaMa (ONNX, CPU) — **no torch, no GDINO/SAM/SD weights**. Torch stack
  + GDINO/SAM/SD are downloadable extras installed via the M2 provider
  manager (size + SHA-256 + licence shown before bytes move; until
  installed and hash-verified, status stays honest
  `missing_weights`). Bundled-weight rule: LaMa weights may ship only
  as a separate hash-pinned asset with Apache-2.0 notices (ADR-0001),
  never inside a project and never fetched at inference. *(M2
  packaging; wording boundary in ADR-0004.)*

### NL / agent (FR-NL)

- **FR-NL-1** Every plan, preview and op record carries
  `actor: user|agent` (new — absent in PoC `Plan`/`Result`/`OpRecord`).
  Agent-initiated accepts/commits require an explicit confirm; the
  actor is written into the hash-chain input. *(M1.)*
- **FR-NL-2** Natural-language requests resolve to the same typed
  selection+op+params the CLI accepts (label/character disambiguation
  via `E_AMBIGUOUS` + candidate list), never to free-form pixel edits.
  *(Demonstrated via MCP/CLI parity pattern; NL surface M1+.)*
- **FR-NL-3** Agents see proposals with raw scores and provenance; they
  may accept non-destructively but destructive accepts (superseding an
  accepted region, commit) require user confirm unless the session
  policy explicitly delegates. *(M1 policy; workflow Demonstrated with
  limitations via MCP.)*

### CLI / SDK / MCP (FR-API)

- **FR-API-1** CLI remains the reference client: JSON output, coded
  errors on stderr/stdout contract unchanged, verbs cover
  init/inspect/history/capabilities/import-masks/analyse/previews/
  commit/undo/redo/export/gc/verify. *(Demonstrated for current verbs;
  gc/verify M0.)*
- **FR-API-2** Python SDK is a typed facade over the same `Engine`
  methods (`build_plan/preview_or_execute/commit/reject/undo/redo/
  analyse/import_masks/export`); no logic duplicated outside engine.
  *(M1; today library is the de-facto SDK.)*
- **FR-API-3** MCP stays a **separate Python stdio entrypoint**
  (`mcp==2.3.0`, MIT), workspace-confined, 15 tools today mapping 1:1
  to engine calls. Tool descriptions must state the confidence
  aliasing for legacy records and `label=None` for new drafts, so
  clients never double-count detection as label corroboration.
  *(Demonstrated; description updates M0.)*
- **FR-API-4** MCP/SDK/CLI share the project lock and coded-error
  taxonomy; none may bypass plan/preview validation. *(M0–M1.)*

### Desktop (FR-DSK)

- **FR-DSK-1** Tauri 2.x shell (pin latest stable 2.x; **not** 3.0
  alpha) + TypeScript frontend + Rust supervisor (process lifecycle
  only, no edit logic) + PyInstaller Python sidecar speaking stdio
  newline JSON-RPC. *(M2, spike-gated — see ADR-0004.)*
- **FR-DSK-2** Frontend canvas: WebGL2 tiled renderer, 512 px tiles,
  image pyramid + LRU tile cache, mask rasterised client-side,
  stroke commit on pointer-up only. Supports 16 MP pan/zoom and pen
  pressure/coalesced events. *(Not demonstrated — spike gate on
  WKWebView / WebKitGTK / WebView2 before unconditional adoption;
  Electron fallback at shell layer only, frontend/engine unchanged.)*
- **FR-DSK-3** Sidecar RPC moves pixels as files/CAS refs only — never
  base64 per stroke, never full frames per hover. Preview round-trip
  returns tile refs + metrics. *(M2.)*
- **FR-DSK-4** Shell capabilities are allow-listed (spawn sidecar,
  open file dialogs, write user-chosen export path); the webview gets
  no shell, no arbitrary filesystem, no network. *(M2.)*
- **FR-DSK-5** Provider manager (shell layer): downloadable extras are
  installed only after explicit user confirm showing size, SHA-256 and
  licence; install is cancellable; hash mismatch hard-fails and leaves
  `missing_weights`. This is the sole download path in the product and
  it lives outside the engine/sidecar inference path. *(M2.)*

## 2. Non-functional requirements

- **NFR-1 Offline.** Engine, CLI, MCP, sidecar and desktop runtime make
  zero network calls in inference/edit paths. Model acquisition and the
  optional generative-tier download happen outside those paths, triggered
  by the user, hash-verified. No telemetry anywhere. *(Demonstrated in
  PoC code paths; desktop/update channels are M2 constraints.)*
- **NFR-2 Preservation invariant.** Outside the feathered affected area,
  output bytes equal input bytes — hard fail otherwise, in every client.
  *(Demonstrated — acceptance gate for every milestone.)*
- **NFR-3 Reproducibility.** Deterministic ops are bit-reproducible
  (S10 matched SHA-256 across fresh projects). ML ops record
  provider+version+params+seed in the hash chain; identical inputs on
  identical provider builds reproduce identical blobs. GPU
  nondeterminism, where it exists, is recorded (`degraded`/metrics),
  not hidden. *(Demonstrated for warp path; provider-level claim is
  per-provider evidence, gated at M3 entry.)*
- **NFR-4 Security.** (a) MCP/workspace confinement: project paths are
  jailed to the workspace, traversal rejected. (b) No shell execution
  from engine or webview; sidecar spawn uses fixed argv, no injection
  surface. (c) Model files are data: loaded from user paths, hash-pinned,
  never executed as code beyond the pinned loader stack. (d) Licence
  hygiene: SBOM per release, generated and checked at the pre-binary
  licensing gate (M2 is the first binary candidate; [COUNSEL] items
  cleared before any binary release); Apache-2.0 assets carry notices;
  note the MCP ecosystem split — Python `mcp==2.3.0` is MIT, while
  TS/C#/Rust SDKs are MIT→Apache-2.0 transition, so per-contribution
  notices are required if any such SDK is ever vendored (none is
  today). (e) Error messages carry codes, not stack traces with
  absolute paths to non-project files.
  *(Demonstrated for PoC paths; licensing gate M2.)*
- **NFR-5 Performance budgets (measured today vs target).**
  Measured: GDINO load probe 3.417 s, SAM2 load probe 0.292 s (per-call
  loads included in median segment walls 5.07 s programmatic / 1.79 s
  COCO); peak VRAM median ~1079 MB; coarse RSS delta +3099 MB over eval
  run; SD-inpaint inference peak 1259.6 MB (E2). Envelope: 6 GB VRAM
  (RTX 3050 target hardware); session residency is bounded by that
  envelope with explicit LRU eviction (FR-PRV-2), replacing today's
  one-model-at-a-time sequencing as the *ownership* rule.
  Production targets (requirements to verify at M0/M2, **not** measured
  claims): session-cache load counts asserted by test (repeat analyse
  does not reload a resident provider, FR-PRV-2); `analyse` latency
  budget to be fixed from post-cache probes before any M3 entry-gate
  run; desktop 16 MP pan/zoom (60 fps target in the spike) +
  stroke-to-preview round-trip budgets are spike-gate exit criteria
  fixed *before* the M2 spike runs (ADR-0004).
- **NFR-6 Portability.** A project directory copies/moves as a unit
  (no WAL sidecars, no absolute paths in DB/snapshot, `manifest.json`
  snapshot regenerable). *(M0.)*
- **NFR-7 Accessibility / input.** Pen pressure + coalesced events and
  keyboard equivalents for accept/reject/commit are desktop acceptance
  criteria (M2 spike measures them; a mouse-only canvas fails the spike).

## 3. Explicit non-goals

Rust core rewrite (ADR-0004); auto-accept/auto-commit on any score
(Validation-2: Not demonstrated); bundled SD weights; branching undo
history; amodal completion claims; bending warp as a parameter tweak;
anything requiring network at edit time.

## 4. Traceability matrix

| Requirement | Component doc | Milestone | Test evidence — existing / planned |
|---|---|---|---|
| FR-ING-1..3 | domain-model (Project, SourceImage) | M0–M1 | Existing: PoC init tests (83 passed light suite). Planned: missing-blob open test |
| FR-UND-1 | region-model §6 lifecycle; overview §6 | M0 | Existing: analyse smoke (photos). Planned: append-not-replace regression (accepted regions byte-identical after analyse) |
| FR-UND-2, FR-PRV-4 | region-model §2 fields; domain-model (Proposal) | M0 | Existing: `validation/results/confidence.json` (Brier/AUC). Planned: label=None draft test; mask_iou_pred gating lint |
| FR-UND-3 | domain-model (confidence policy) | M0 | Existing: confidence-calibration.md (≥0.75 tier 40% err, n=10 eval) |
| FR-UND-4 | domain-model (Character) | M3-gated (cross-cutting: only on measured triggers) | Existing: segmentation-results multi-person rows (5/5 union wrong). Planned: per-instance eval; single-figure warning retained until then |
| FR-REG-1..4 | region-model (whole) | M0 | Planned: schema-v2 round-trip + relation validation tests |
| FR-SEL-1..3 | system-boundaries (frontend rules); domain-model (Selection) | M1–M2 | Existing: import-masks tests. Planned: stroke rasterisation + commit-on-pointerup (spike) |
| FR-SEL-4 | region-model §5 | M1 | Planned: merge/split/invert lineage tests |
| FR-EDIT-1 | domain-model (Operation) | M1 | Existing: synthetic benchmark 12/12, outside-diff 0 |
| FR-EDIT-2 | domain-model; region-model §7 stale | M0 refusal / M1 preview / M4 staged | Existing: structural.json S1–S10 (endpoints 0.8–5.5 px, holes limited). Planned: `E_OFF_CANVAS` refusal test (S7 case) |
| FR-EDIT-3, FR-REC-2 | domain-model (Operation) | M1 erase / M4 vacated | Existing: LaMa S2/S4/S9 negative results. Planned: vacated-fill presentation guard test |
| FR-EDIT-4, FR-VAL-1..2 | overview §6; domain-model invariants | M0–M1 | Existing: `test_preservation_export`, preview/commit tests. Planned: non-accepted target ⇒ `E_INVALID_REGION`; degraded commit without confirm ⇒ `E_DEGRADED_UNCONFIRMED` |
| FR-REC-1, FR-REC-3 | domain-model (StageSet) | M4 staged / M2 generative download | Existing: structural.json staged conclusion; E2 PASS; generative-safety.md C2. Planned: per-stage plate fixtures (MAE must beat previous stage) |
| FR-REC-4 | domain-model (Operation.degraded) | M0–M1 | Existing: warp degraded flags S1–S9. Planned: degraded surfacing + confirm gate tests |
| FR-VAL-3..4 | requirements §4; domain-model | M0 verify / M1+M4 endpoints | Planned: `verify` corruption fixtures; endpoint metrics (≤15 pass / 15–40 degraded / >40 fail) in preview |
| FR-STO-1..2, FR-STO-5 | domain-model (storage) | M0 | Existing: CAS tests, atomic-write. Planned: crash-order test (orphan-not-dangling), dir-fsync, lock contention |
| FR-STO-3 | domain-model (OpRecord) | M0 | Existing: history/undo tests. Planned: hash-chain tamper detection |
| FR-STO-4, FR-STO-7 | domain-model (storage dissent) | M0 GC / cross-cutting simplify-back | Planned: GC dry-run/reachability tests |
| FR-STO-6 | region-model §9 migration | M0 | Planned: v1 fixture → hybrid migration round-trip report test |
| FR-PRV-1..3, FR-PRV-5 | system-boundaries (providers); ADR-0004 | M0 sessions / M2 extras | Existing: capabilities/`missing_weights` tests; E1/E2 runs. Planned: session load-count test; hash recording for GDINO/SAM2/SD (licensing gate) |
| FR-NL-1..3 | domain-model (actor); system-boundaries (MCP) | M1 | Planned: actor persisted in hash chain; agent-commit confirm gate |
| FR-API-1..4 | system-boundaries (clients) | M0–M1 | Existing: CLI/MCP contract tests (15 tools, stdio smoke). Planned: parity matrix vs SDK |
| FR-DSK-1..5 | system-boundaries (shell/frontend); ADR-0004 spike | M2 | Planned: spike gate (16 MP pan/zoom 60 fps target, pen, 3 webviews, sidecar round-trip) — pass/fail recorded before unconditional adoption; provider-manager hash hard-fail test |
| NFR-1..3 | overview principles 1,4,5 | M0–M4 (cross-cutting) | Existing: offline code audit, S10 determinism. Planned: network-egress test in CI sandbox |
| NFR-4 | system-boundaries (trust) | M2 licensing gate | Existing: workspace confinement tests. Planned: SBOM generation check before binary release |
| NFR-5 | ADR-0004 (budgets) | M0/M2 (M3 entry-gate probes) | Existing: load probes 3.417 s/0.292 s, VRAM peaks (segmentation-results §Timing). Planned: post-cache probes, 16 MP desktop budgets |
| NFR-6..7 | domain-model (storage); FR-DSK-2 | M0/M2 | Planned: copy-project-elsewhere open test; pen/keyboard spike criteria |
