# Implementation roadmap — M0–M4 (production)

Supersedes the Phase-1 M1–M6 draft in [../implementation-roadmap.md](../implementation-roadmap.md). Order: **harden → manual editor → desktop → (gated) auto-drafts → structural**. A milestone ships on evidence (exit criteria), not schedule. Status tags follow the Validation-2 gate: Demonstrated / Limited / Experimental / Not demonstrated.

## M0 — Harden the engine

**Status: COMPLETE (verified 2026-12-15).** Commits 4d00a65, 54574a8, 3f2a943. Suite: 150 passed, 3 env-gated skipped. See docs/production/milestones/M0-report.md. Exit criteria met: migration + preservation + crash-injection suites green; v1 fixtures load/edit in tests; verify clean on fixtures.

**Scope.** Schema v2 + migration loader; proposals-vs-accepted split (R1/R2 foundation + `accept_proposal`); project lock, per-result pending records, blob GC, `verify` verb; ProviderSessionManager (single-flight cache, LRU eviction, unload/reset, exception eviction — ADR-0009); confidence semantics fix (remove `CONFIDENCE_GATE` refusal, label `label == detection`); off-canvas refusal `E_OFF_CANVAS`; degraded-commit block (`confirm_degraded`); Docs-B storage (SQLite `project.db` + CAS + `manifest.json` snapshot, DELETE journal / FULL sync, DB hash-chain).

**Files/components.** `schema.py`, `store.py`, `engine.py` (staged split begins), `registry.py`, providers' session hooks, `cli.py` (+`verify`, `gc`), crash-injection tests.

**Dependencies.** Docs-B storage decision (project.db/CAS/snapshot); ADR-0009 session-manager decision.

**Acceptance / tests.** Migration tests: v1 projects load, rewrite as v2 on save, blobs untouched, legacy label alias reads. Preservation tests green. Crash-injection suite: kill at each write-order step ⇒ old-or-new head, never torn. Session-cache regression: repeat analyse does not reload resident GDINO; SD load-peak no longer inflates inference reporting.

**Perf targets.** No feature perf claims; session-cache load-count assertions only.

**Risks.** Storage rewrite is the widest blast radius in the roadmap — mitigated by blobs-untouched + v1-read path + `verify`. Lock contention semantics under concurrent CLI/MCP/agent writers need explicit tests.

**Exit criteria.** Migration + preservation + crash-injection suites green; v1 demo projects load and edit; `sement verify` clean on all fixture projects.

## M1 — Manual editor, engine-complete (no shell yet)

**Status: COMPLETE (verified 2026-12-15).** Commits 0179501, 2052d2a, eb9ed2f, 64f1113 + docs commit. Suite: 189 passed, 3 env-gated skipped. See docs/production/milestones/M1-report.md. Exit criteria met: mask ops + accept/revalidate + R4 surface landed; per-category manual demo preserves pixels outside affected (outside_diff 0); degraded structural paths remain behind confirm gate.

**Scope.** In-engine manual mask ops (R9: brush/polygon/lasso/grow/feather/invert/combine as engine ops); accept/correct flow end-to-end (R1/R2/R6: `accept_proposal`, `revalidate_region`); recolour + classical/LaMa fill preview→commit→undo→export at full fidelity; structural preview behind the degraded gate (warp previews exist, degraded ones blocked without confirm); affected breakdown on previews (R4) incl. outside-diff-or-explicit-null; actor/plan_hash on ops (R5); pixel-art manual-only path verified (banner is UI, engine side = SD refusal already demonstrated).

**Files/components.** `engine.py` mask-op module, `ops/color.py` (reuse), warp→TransformProvider extraction begins, MCP tools (`accept_proposal`, `revalidate_region`, affected fields), CLI (`accept`, `revalidate`).

**Dependencies.** M0.

**Acceptance / tests.** Engine-level end-to-end manual demo **per category** (photo / anime / render / pixel-art): import or draw mask → correct → recolour → fill → undo/redo → export, preservation diff 0 outside affected in every case. Pixel-art category passes **manual-only** (auto proposals demonstrably not required). Mask-op unit suite (grow/feather/invert/combine algebra on synthetic masks).

**Perf targets.** Mask ops on 16 MP inputs within interactive envelope on reference CPU (measure; publish numbers, no claim pre-measured).

**Risks.** Mask-op algebra edge cases (empty result, full-canvas result) must refuse coded, not clamp. Scope creep toward shell work — M1 is engine+CLI+MCP only.

**Exit criteria.** Manual demo per category green via CLI/MCP; preserved invariant holds; degraded structural previews demonstrably blocked without confirm.

## M2 — Desktop (spike-gated)

**Status.** COMPLETE (Linux) WITH EXCEPTIONS — frontend + Tauri shell + PyInstaller sidecar built and deb-smoked on Linux; Windows/macOS builds, production AppImage bundling, and live Tauri click-through remain outstanding per `../milestones/M2-report.md`. Roadmap exit criteria are not fully met; do not read this status as a full pass.

**Scope.** **Spike gate first** (ADR-0008): tiled 16 MP WebGL2 pan/zoom 60 fps + pen pressure/coalesced events on WKWebView/WebKitGTK/WebView2 + sidecar round-trip. Pass ⇒ Tauri 2.x shell (Rust supervisor) + TS canvas + PyInstaller sidecar (JSON-RPC 2.0, handshake triple), Linux first, then Windows (WebView2 offline-installer decision, ADR-0008). Fail ⇒ Electron shell-only fallback, frontend/sidecar unchanged. Provider manager (R7: explicit confirm w/ size+SHA-256+licence, cancel, hash hard-fail) ships in this milestone. Base bundle: manual/classical/colour/warp/LaMa only; torch/GDINO/SAM/SD as downloadable extras with honest `missing_weights`.

**Files/components.** New: shell crate/app, TS frontend (canvas, tiling LRU, tools, Regions/Properties/Providers tabs, History drawer, preview strip, status bar), sidecar entrypoint + packaging/signing.

**Dependencies.** M0 (schema v2, session manager, install ops), M1 (mask ops — the canvas edits through them).

**Acceptance / tests.** Spike report per webview (frame times, pen latency, round-trip) committed as JSON. Packaging clean-machine smoke per OS: offline install → base-bundle manual flow → provider install (hash-verified, cancellable) → restart recovery. Accessibility pass: keyboard-only correction path, WCAG AA checks.

**Perf targets.** Spike budgets (desktop doc §7); sidecar stroke-commit latency measured.

**Risks.** WebKitGTK pen/tile performance is the known unknown — that is what the gate is for. Signing/notarization lead times; WebView2 offline payload size (~127 MB) vs preinstalled requirement.

**Exit criteria.** Clean-machine offline install works on Linux + Windows; spike gate passed (or Electron fallback invoked and documented); manual editing fully usable in the GUI with zero downloads.

## M3 — Auto-drafts (ONLY if the gate beats the evidence)

**Entry gate (hard).** Localisation improves **materially** over the Validation-2 baseline (39.9% correct overall) on the harness dev/eval split, **and** left/right is fixed per stratum (e.g. `arm_left` ≥ 70% per stratum where measured), **and** the confidence protocol (testing doc §3) produces a passing band or the drafts stay score-labelled-only. No gate pass ⇒ M3 does not start; manual-first product stands without it.

**Scope.** `analyse` as proposal generator with pair/ambiguity diagnostics (R3) and Swap-labels; still **proposals-only, preview-confirm** — acceptance is always explicit. Provider swaps (detector/segmenter challengers) measured against the harness before adoption.

**Acceptance / tests.** Harness re-run on eval split (once), oracle control reported, per-stratum table committed. Regression brass: M0/M1 suites stay green; proposals can never be auto-accepted by any code path (contract test).

**Risks.** Overfitting prompts to the dev split — mitigated by split discipline. Left/right semantics may need a pairing model, not a prompt tweak; budget accordingly or defer.

**Exit criteria.** Gate numbers published from committed JSON; even then, drafts ship behind explicit accept (R1/R2 unchanged).

## M4 — Structural (staged pipeline)

**Scope.** Staged structural editing: axial warp (TransformProvider, holes unfused) → **vacated-background reconstruction first** (the measured open problem: LaMa vacated MAE 1.50→6.80 worse; ghosting on S9 move) → destination/hole handling → validation gates per stage (plate-scored S-cases, outside-diff, endpoint error). Bend/pose providers only **after** reconstruction passes its gate; single-case move evidence (S9, Experimental) does not justify scheduling them earlier.

**Dependencies.** M1 (TransformProvider extraction, affected breakdown), M3 not required.

**Acceptance / tests.** Structural plate suite per stage: extend/shorten/move on plate cases with exact masks; a stage ships only when its plate numbers beat the previous stage's (vacated fill must beat warp-only MAE, not just exist). Pixel extend/shorten off-canvas remains refused (`E_OFF_CANVAS`) until a plate case demonstrates otherwise.

**Risks.** Reconstruction quality on real images (E3 real-image warp study still owed) may cap structural scope to within-silhouette edits — recording that limit honestly is a valid M4 outcome.

**Exit criteria.** Per-stage plate evidence committed; degraded honesty (plain-word reasons, confirm gate) demonstrably intact at every stage.

## Cross-cutting

- **Licensing gate** before any binary release: SBOM generated, weights digests recorded, [COUNSEL] items cleared, no OpenRAIL/gated weights bundled (licensing doc §5). M2 is the first binary-release candidate and therefore carries this gate.
- **Rust/PyO3 accelerator:** only on ADR-0003 measured trigger; never scheduled.
- **Branching history, amodal masks, multi-character analyse:** only on measured triggers / M3-grade evidence; multi-character remains a known limitation (F9) until then, surfaced honestly in UI (`single-figure assumption` warning retained).
