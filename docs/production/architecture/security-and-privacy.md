# Security and privacy — offline-first, hostile-input tolerant

Scope: the shipped product (engine, CLI, MCP server, desktop shell + sidecar). Privacy posture: **no telemetry by default, no uploads, offline runtime**. Remote access exists only where the user explicitly configures it (§7). This document states controls, not aspirations; each control names where it lives.

## 1. Malformed images and resource exhaustion

Untrusted image files are the primary attack surface (user downloads an image, opens it in sement).

- **Decode guards.** All decode goes through the engine's image loaders (Pillow-based), never ad-hoc per-tool decode. Pillow's decompression-bomb protection is set explicitly (`Image.MAX_IMAGE_PIXELS`) rather than left at library default beyond the cap below.
- **Dimension / memory caps at import.** A project source is refused (coded error, no partial project) when it exceeds **16,384 px on any side or 64 MP total** — comfortably above the 16 MP working target, low enough to bound decode memory. Masks are capped to the source geometry. Tiles (§3) keep working memory bounded after import regardless of caps.
- **Tile streaming, never whole-image-in-RPC.** The desktop path never materialises a full image as base64 or JSON; the engine/MCP paths return CAS blob ids / workspace files. A response-size bound applies to every MCP/sidecar payload (scalars + ids only).
- **Provider input bounds.** Each provider enforces its own input envelope (e.g. SD inpainting refuses pixel-art sources; fill/warp affected-fraction gate `0 < fraction ≤ 0.95` already in `engine.py`). Provider exceptions become coded errors (`E_PROVIDER_FAILED`), never crashes of the host process where avoidable.

## 2. Untrusted model files

Model weights are code-equivalent: a malicious or corrupted file must not execute arbitrary code or silently alter results.

- **Hash before load.** Every weight file is SHA-256-verified against the registered digest **before** the provider loads it. Mismatch ⇒ provider unavailable (`missing_weights` family with a hash-mismatch reason), file not loaded, not partially trusted. (PoC state: LaMa digest recorded; GDINO/SAM/SD digests "not recorded in measured evidence" — production packaging must record and verify all of them; see [licensing-and-dependencies.md](licensing-and-dependencies.md).)
- **Format policy: safetensors / ONNX only.** No pickle-based weights path. `torch.load` with `weights_only=True` semantics or framework safetensors loaders; loading a `.bin`/pickle checkpoint is refused by policy in provider code. ONNX (LaMa) files are hash-verified the same way.
- **Gated / unverified sources are never fetched.** Runtime downloads happen only through the explicit provider-manager install flow (size + SHA-256 + licence shown, user confirms, cancel supported). SD (OpenRAIL-M) weights are user-downloaded by design (ADR-0001) — the app may guide, never silently fetch.
- **Licence-blocked vs missing is honest.** `capabilities()` distinguishes available / `missing_weights` / licence-blocked states; a blocked provider is never silently substituted with another model.

## 3. Project-file integrity

Storage decision (Docs-B): SQLite `project.db` + CAS blobs + generated `manifest.json` snapshot, WAL journal mode `DELETE`, `synchronous=FULL`.

- **CAS hashes.** Every blob (source, masks, op outputs, affected/uncertainty maps) is content-addressed by SHA-256. A blob whose bytes do not hash to its name is corrupt and must surface as a coded error, not be composited.
- **DB hash-chain.** Each op record chains to its predecessor (hash of prior record + input/output blob hashes), so tampering with history is detectable without trusting the file.
- **Verify verb.** `sement verify` (CLI) / `verify_project` (MCP) recomputes: CAS presence + hash, DB chain continuity, manifest snapshot agreement with DB head. Non-zero exit + structured findings on any mismatch; zero only when all three agree.
- **Write order + lock.** A single project lock serialises writers (CLI, MCP, sidecar, agent). Commits write blobs first, then the DB transaction, then regenerate the snapshot. A crash mid-commit leaves either the old head or the new head visible — never a torn mix (see §6).

## 4. Path traversal and workspace confinement

- **Engine/MCP guard (existing, carried forward):** `_inside()` resolves every user path against the workspace root and rejects escapes (`..`, absolute-outside, symlink hops) with `E_INVALID_PATH`, *before* opening anything. This pattern is the reference implementation.
- **Desktop shell:** the Tauri/Electron shell must apply the **same guard** to any file it serves to the webview (tile files, preview files, export targets). The webview is untrusted frontend code; it requests workspace-relative paths, the Rust supervisor resolves + confines, and only then reads/opens. No shell capability exposes arbitrary filesystem paths to the webview.
- **Export targets** stay workspace-confined in MCP; in the desktop app the user picks an export path via the native save dialog (OS-mediated, outside webview control).

## 5. MCP permissions

- **No shell tool. No generic filesystem tool.** The tool list is the permission boundary; adding a tool is a security review event.
- **Workspace-scoped only.** A server instance serves one `--workspace`; there is no cross-workspace accessor.
- **Destructive actions are explicit** (§7 of [mcp-and-sdk.md](mcp-and-sdk.md)): commit requires a pending preview; commit-after-undo names truncated steps; source overwrite is impossible by construction.
- **Stdio process boundary is the auth model in v1.** Whoever can spawn the server owns the workspace. No HTTP listener exists to attack (HTTP is a recorded non-goal for v1; if ever added: localhost + Origin validation + auth token — see mcp-and-sdk.md §6).

## 6. Crash recovery

- **Lock + write-order** (§3) is the recovery contract: blobs before DB commit before snapshot. On restart, `verify` semantics decide what's visible; a torn write rolls back to the last committed head.
- **Pending previews** survive process death as files (per-result records), loadable after restart — the PoC's single `pending.json` (last-writer-wins, corrupt→`{}`) is **replaced** by per-result files under the project lock (see [migration-from-poc.md](migration-from-poc.md)).
- **Sidecar crash** (§5 of desktop-application.md): shell survives, last committed state shown, relaunch is explicit. No auto-retry loop hammering a crashing provider; the crash reason is surfaced when available.
- **Provider crash isolation (v1): in-process + eviction.** A provider exception evicts that provider's session (see ProviderSessionManager in [performance-and-resource-management.md](performance-and-resource-management.md)) and reports `E_PROVIDER_FAILED`. Moving providers to worker processes is **triggered by crash evidence**, not speculation.

## 7. Privacy and network posture

- **No telemetry by default.** The engine/CLI/MCP have no phone-home path in the PoC and production keeps it that way: no analytics, no crash reporting upload, no update check that pings home without an explicit user setting.
- **No uploads.** Images and projects never leave the machine except through user-initiated export/save.
- **Remote only by explicit user config + consent.** The only network flows are: (a) provider-manager model downloads (user-confirmed per file, hash-verified), (b) optional OS/package-manager updates of the app itself. Anything beyond that requires a new decision record.
- **Offline runtime is a feature claim.** ADR-0003 already pins `HF_HUB_OFFLINE=1`; production keeps providers offline after install.

## 8. Dependency and binary integrity

- **Lockfiles** are authoritative (`uv.lock`); the generative stack (`torch==2.6.0`, `torchvision==0.21.0`, `transformers`, `diffusers`) upgrades as a tested unit, never floating in a release build.
- **SBOM at packaging.** Every shipped binary (sidecar, shell, installers) is accompanied by a generated SBOM (SPDX) enumerating components + licences; see [licensing-and-dependencies.md](licensing-and-dependencies.md).
- **Signed binaries.** Sidecar and shell are signed (Authenticode; macOS notarization). Unsigned/tampered sidecar ⇒ handshake refusal (§3 desktop).
- **WebView2 offline installer** (§6 desktop) avoids a silent network fetch at install time — an integrity and offline-install requirement, not just convenience.

## 9. Evidence status

| Control | Status |
|---|---|
| Workspace confinement guard (`_inside`) | Demonstrated (PoC MCP tests) |
| CAS hash addressing, atomic writes | Demonstrated (PoC store, 12/12 benchmark outside-diff 0) |
| Hash-verify-before-load for all weights | Limited — LaMa recorded + verified path planned; GDINO/SAM/SD digests not yet recorded |
| DB hash-chain + `verify` verb | Not demonstrated — Docs-B storage decision, to build (M0) |
| safetensors/ONNX-only enforcement | Limited — ONNX path demonstrated; explicit pickle refusal to codify |
| No-telemetry / offline runtime | Demonstrated (PoC has no such paths) |
