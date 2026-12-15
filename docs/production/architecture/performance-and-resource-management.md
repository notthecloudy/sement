# Performance and resource management — sessions, VRAM, tiling, honesty

Measured anchors (Phase 1 + Validation 2): GDINO stage peak ~1055 MB (~0.33 s/prompt), SAM ~293 MB (~0.09–0.15 s/prompt) on RTX 3050; SD1.5-inpaint inference peak 1260 MB / 19.07 s (E2 PASS vs 60 s kill line), load+inference combined 2156 MB under per-call reload; LaMa ONNX on CPU. Target card envelope: **6 GB VRAM**.

## 1. ProviderSessionManager (Docs-B ADR-0009)

One manager owns every model session in the engine process:

- **Single-flight cache.** A provider loads once; concurrent requests for the same provider share the load (no thundering reload). This deletes the PoC's per-call reload (F12: SD ~2320 ms load per call, LaMa ~1–2 s session overhead, CLI analyse ~12 s incl. loads).
- **LRU eviction under VRAM budget.** Sessions evict least-recently-used first when the budget (§2) would be exceeded. The PoC rule "one GPU model resident at a time" becomes "resident set fits the envelope, eviction is explicit and logged" — detector-unloads-before-segmenter sequencing inside `grounding-sam` is retained as the provider's own behaviour.
- **Unload/reset.** Explicit unload (provider manager UI, `capabilities` refresh) and reset (after config change, after hash-verified reinstall) are manager operations, not process restarts.
- **Exception eviction.** A provider that throws fails its session: evict, report `E_PROVIDER_FAILED`, next request reloads cold. Crash *evidence* (repeated provider-process-level failures) is the trigger to revisit worker-process isolation (security doc §6) — not speculation.

`capabilities()` stays pure: it reads registry + manager state, performs no loads and no I/O beyond stat/hash checks already specified.

## 2. VRAM budget arithmetic

Envelope: **≤ 6144 MB** peak on the 6 GB reference card (leave headroom for display/compositor).

| Resident combination | Sum | Fits? |
|---|---|---|
| GDINO (1055) + SAM (293) | 1348 MB | Yes — analyse chain as designed |
| SD inference (1260) | 1260 MB | Yes alone; exact co-residency with GDINO+SAM must be measured before offered resident |
| SD load+infer under per-call reload (2156) | — | **Anti-pattern removed by session cache**; cold-load peak measured separately and reported as load, not inference |
| LaMa (CPU ONNX) | 0 MB VRAM | Yes — base-bundle fill tier |

Rules: (a) load peaks and inference peaks reported separately, always; (b) a combination is offered resident only after a measured run on the reference card; (c) eviction under pressure is logged in the op record (`providers_used`, eviction note in metrics) so repeatability records explain timing variance.

## 3. CPU fallback honesty

- **SD inpainting today requires CUDA.** On a CPU-only machine the provider reports unavailable with that reason — it does **not** silently fall back to a CPU path, and does not fake a result. (PoC behaviour retained; the UI copy must say "needs a CUDA GPU", plainly.)
- **GDINO/SAM on CPU** (i7-6700 reference): functional but slow per ADR-0002; manual box/mask selection is the documented CPU path and the base bundle's zero-weight flow.
- **LaMa/classical/colour/warp run CPU-only** — this is why they are the base bundle: the manual-first product works end-to-end on a CPU-only, offline machine. That claim is **Demonstrated** (PoC light suite: 83 passed with no weights/GPU).

## 4. Tiling and pyramid memory model (16 MP)

- Source working size: 16 MP ≈ 4096×4096. RGBA raw ≈ 64 MB; a full pyramid adds ~1/3 (≈85 MB total) — feasible on disk/CAS, wasteful as always-resident GPU/CPU buffers.
- **512×512 tiles:** one RGBA tile ≈ 1 MB. Visible viewport at 1:1 needs only the tiles under the viewport (plus margin); the LRU cache bounds resident tiles (target ≤ 256 MB client-side), fetching/evicting from CAS/files as the user pans.
- **Pyramid levels** serve zoom-out without re-reading full-res: level *k* is 1/4 the pixels of level *k−1*; total pyramid storage ≈ 4/3 × base, all file-backed.
- **Masks/previews are tiles too.** Overlay compositing happens in the single WebGL2 shader pass (desktop doc §1); mask edits travel as vector stroke payloads on pointer-up, applied engine-side as ops (R9), never as per-stroke pixel uploads.
- **Never full-image base64.** Any design review finding base64 image payloads on the sidecar/MCP wire rejects the change. Payloads are ids, hashes, paths, rects, scalars.

Frame budget: 60 fps pan/zoom at 16 MP is the **spike-gate target** ([desktop-application.md](desktop-application.md) §7), measured per webview before any claim.

## 5. Load-latency UX and determinism

- **Progress + cancel** for every long op (analyse, SD fill, structural): sidecar/MCP progress notifications by request id; cancel abandons at the provider's next checkpoint and writes nothing (R10).
- **Warm vs cold is user-visible:** capabilities/provider pills distinguish "loading", "resident", "cold". Repeat analyse calls with GDINO resident must not reload it (§1) — a regression test asserts the load count.
- **Determinism records:** every op record stores `plan_hash`, seed, provider ids/versions, params, input/output blob hashes, degraded flag, and metrics. Same `plan_hash` + same provider version ⇒ byte-identical output (PoC benchmark repeat-hash pattern retained as a regression gate). Timing variance from eviction is recorded, not hidden.

## 6. Evidence status

| Item | Status |
|---|---|
| Stage VRAM/time peaks (GDINO/SAM/SD/LaMa) | Demonstrated (E1/E2 + ADR-0002 addendum) |
| Per-call reload cost (F12) | Demonstrated problem; session cache is the fix, to build (M0) |
| ≤6 GB envelope under session cache | Limited — arithmetic from measured peaks; co-residency combos need measurement |
| 16 MP tiling at 60 fps | Not demonstrated — spike gate |
| CPU-only base-bundle flow | Demonstrated |
