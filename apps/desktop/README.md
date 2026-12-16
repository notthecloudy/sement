# sement desktop shell (M2 production)

Tauri 2.13.1 shell + production Python stdio sidecar. The Rust supervisor
(`src-tauri/src/main.rs`) contains **no engine logic**: it spawns the
sidecar, forwards whitelisted JSON-RPC (the 24 `WorkspaceTools` methods),
serves workspace files over `workspace://file/<rel>`, and writes uploads
confined to `<workspace>/uploads/`. Engine code stays in `src/sement/`
(`sement.sidecar` is the production entrypoint; `sement.dev_bridge` is the
dev-only HTTP variant).

## Dev run

```fish
# 1. frontend deps + tauri cli (once)
npm --prefix apps/web install
npm --prefix apps/desktop install

# 2. run the shell in dev (vite on :5173 via beforeDevCommand, dev sidecar via env)
set -x SEMENT_DEV_SIDECAR 1
# optional: set -x SEMENT_WORKSPACE ~/my-workspace   (default ~/sement-workspace)
npm --prefix apps/desktop run tauri
```

`SEMENT_DEV_SIDECAR=1` makes the supervisor spawn
`<repo>/.venv/bin/python -m sement.sidecar` with cwd = repo root, so no
PyInstaller build is needed while iterating. Without it the shell expects
the bundled sidecar resource (below) and logs `sidecar spec: NONE` if it is
missing; RPCs then fail with `E_SIDECAR_SPAWN`.

Browser-only dev still works without Tauri: run the dev bridge
(`python -m sement.dev_bridge --workspace <dir>`, :8765) and
`npm --prefix apps/web run dev`; the frontend picks `DevBridgeTransport`
when `window.__TAURI__` is absent.

## Packaging

```fish
# 1. build the frozen sidecar into src-tauri/resources/sidecar/ (onedir)
bash apps/desktop/scripts/build-sidecar.sh

# 2. build the Tauri bundle (frontendDist ../../web/dist, deb + appimage)
npm --prefix apps/web run build   # tauri build also runs this via beforeBuildCommand
cd apps/desktop && ./node_modules/.bin/tauri build
```

Notes:

- Run `build-sidecar.sh` **before** any cargo/tauri build: `tauri-build`
  fails compile if `resources/sidecar` does not exist. The built tree is
  gitignored (`src-tauri/resources/sidecar/`).
- `frontendDist` is `"../../web/dist"` relative to `src-tauri/` (Tauri
  resolves it against the config directory), i.e. `apps/web/dist`.
- Vite `base: "./"` (apps/web) makes bundled assets relative so the
  `tauri://localhost` custom protocol serves them at any mount depth.

### Sidecar packaging decision: onedir RESOURCE dir (measured 2026-12-15)

| Variant | Size | Cold startup-to-handshake |
|---|---|---|
| `--onedir` | 334 MB extracted | ~0.42 s (421–448 ms, 4 runs) |
| `--onefile` | 124 MB single file | ~1.6 s (1572–1646 ms, 3 runs) |

Onedir wins despite the larger footprint: the shell respawns the sidecar on
every workspace change, and onefile pays temp-extraction (`_MEI`) on each
spawn. So the bundle ships the onedir tree as a Tauri **resource** and the
supervisor spawns `<resource_dir>/sidecar/sidecar` (it also probes
`<resource_dir>/resources/sidecar/sidecar` for bundler layout variance).
`externalBin` single-file naming was rejected with onefile.

Build flags (`build-sidecar.sh`): `--onedir --name sidecar --paths src`,
entry `scripts/sidecar_entry.py` (package-context wrapper so
`sement.sidecar`'s relative imports resolve), modules excluded:
`torch`, `torchvision`, `diffusers`, `transformers`, `accelerate`.
Frozen smoke (handshake + capabilities against the built binary):

- available: `manual`, `classical-telea`, `core-color`, `core-warp`
- missing_weights: `lama-onnx`, `sd-inpaint`, `grounding-sam` — honest
  reporting: the base bundle carries no weights and no torch, so the
  generative/grounding providers report unavailable instead of failing.

### Bundle artifacts (measured 2026-12-16)

| Artifact | Size | Status |
|---|---|---|
| `sement_0.1.0_amd64.deb` | 130 MB | built; extracted-tree smoke passes (frozen sidecar child + handshake, no orphans after kill) |
| `sement_0.1.0_amd64.AppImage` | — | **failed**: `failed to bundle project: failed to run linuxdeploy` (verbatim) with the 334 MB resource tree in the AppDir; needs AppImage-specific investigation (deb is the shipped Linux artifact for now) |

## Runtime wiring

- Commands: `engine_rpc(method, params)` (24-method whitelist enforced in
  Rust *and* in the sidecar), `engine_handshake()`, `set_workspace(path)`
  (kill + respawn + handshake), `pick_workspace()` (tauri-plugin-dialog
  folder picker → set_workspace → emits `workspace-changed`),
  `write_workspace_file(rel, data_base64)` (basename-sanitised, 25 MB cap,
  `<workspace>/uploads/` only, returns `uploads/<name>`).
- `workspace://file/<rel>` serves confined bytes with content-type by
  extension (png/jpg/webp/gif/svg/json/txt); traversal and symlink escapes
  get 403 (canonicalised containment check in Rust).
- Startup workspace: `$SEMENT_WORKSPACE` else `~/sement-workspace`
  (created). `ExitRequested` kills the sidecar child; EOF on stdin also
  exits the sidecar cleanly (0).
- Frontend transport selection: `window.__TAURI__` present →
  `TauriTransport` (`@tauri-apps/api/core` invoke, `withGlobalTauri`
  enabled), else `DevBridgeTransport`. Capability file grants
  `core:default` + `dialog:allow-open` to the main window.

## Known limits

- **Linux only, tested here.** Windows (NSIS + WebView2 payload) and
  macOS (signing/notarization) bundles are untested (ADR-0008
  BLOCKED-platform for those webviews; real-pen T2 remains
  BLOCKED-hardware everywhere). `.deb` depends on system
  `webkit2gtk-4.1`; AppImage bundles the WebKitGTK stack.
- Sidecar bundle is x86_64-linux/glibc-specific (PyInstaller onedir from
  this host); rebuild on each target platform.
- No auto-update, no code signing, no crash reporting.
- CSP is `null` (matches the spike); tighten before any remote-content use.
- `pick_workspace` returns `E_CANCELLED` when the picker is dismissed; the
  frontend does not yet call it or listen for `workspace-changed` (shell
  commands are wired and exercised via supervisor logs/smoke only).
