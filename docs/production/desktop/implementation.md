# Desktop implementation (as built, M2)

Status: as-built record for the M2 shell lane (commits `502f683`
spike, `6be1f8e` frontend, `316a7c2` bridge, `545f99e` shell).
Companion docs: `research-and-design.md` (decisions + spike gates),
`spike-results.md` (T1–T8 measurements), `../../milestones/M2-report.md`
(verdict + exceptions). `apps/desktop/README.md` is the operator
README; this file is the architecture record. Where they differ, the
README's measured bundle table wins.

## Process diagram

```mermaid
flowchart LR
    subgraph shell["Tauri shell (Rust supervisor, src-tauri/src/main.rs)"]
        W["WebView<br/>WebKitGTK 4.1 (Linux)"]
        S["Supervisor<br/>spawn / kill / respawn"]
    end
    subgraph py["Python engine (src/sement/)"]
        SC["sement.sidecar<br/>production entrypoint"]
        BR["sement.dev_bridge<br/>dev-only HTTP variant"]
        E["engine.py WorkspaceTools<br/>+ mask_ops etc."]
    end
    MCP["MCP server<br/>(separate surface, unchanged)"]

    W -->|"window.__TAURI__ present:<br/>TauriTransport invoke"| S
    S -->|"stdio JSON-RPC<br/>24-method whitelist + __handshake__"| SC
    SC --> E
    W -.->|"browser-only dev:<br/>DevBridgeTransport HTTP"| BR
    BR --> E
    MCP --> E
```

Dev mode substitutes the bridge for the sidecar: `vite` (:5173) ↔
`sement.dev_bridge` (:8765 default, `--port` overridable) ↔ engine,
with the frontend falling back to `DevBridgeTransport` when
`window.__TAURI__` is absent. Browser-only dev needs no Tauri at all.
MCP is a parallel surface over the same engine — untouched by M2.

## Transport contracts

### RPC envelope (stdio sidecar and dev bridge alike)

- Request: JSON-RPC-ish object `{method, params}` over stdio lines
  (sidecar) or `POST /rpc` (bridge).
- Whitelist: the 24 public `WorkspaceTools` methods only. Enforced in
  **both** the Rust supervisor and the Python sidecar/bridge —
  defence in depth; there is no shell access and no generic
  filesystem method. Unknown methods return `E_UNKNOWN_METHOD`;
  paths outside the workspace return `E_INVALID_PATH`.
- Handshake: `__handshake__` returns the version triple before any
  engine call. `set_workspace` = kill sidecar → respawn → handshake.
- EOF on the sidecar's stdin exits it cleanly (code 0). Tauri
  `ExitRequested` kills the child explicitly. Smokes verify no orphan
  processes after kill.
- Dev bridge extras: `GET /health` (enriched: workspace, methods,
  provider status), `POST /upload`, loopback CORS for the vite origin.

### File serving and uploads (confinement rules)

- `workspace://file/<rel>` (Tauri custom protocol): serves bytes from
  the current workspace only. Canonicalised containment check in
  Rust; traversal (`../`) and symlink escapes get **403**. Content
  type by extension (png/jpg/webp/gif/svg/json/txt).
- Bridge equivalent: `GET /file` with the same confinement (spike
  tests: traversal + absolute paths 403).
- Uploads: `write_workspace_file(rel, data_base64)` — basename
  sanitised, **25 MB cap**, writes only under `<workspace>/uploads/`,
  returns `uploads/<name>`. Bridge: `POST /upload` to the same place.
- Startup workspace: `$SEMENT_WORKSPACE`, else `~/sement-workspace`
  (created if absent).

### Frontend transport selection

`window.__TAURI__` present → `TauriTransport`
(`@tauri-apps/api/core` invoke, `withGlobalTauri` on); absent →
`DevBridgeTransport`. Capability file grants `core:default` +
`dialog:allow-open` to the main window only. CSP is `null` (spike
parity — tighten before any remote-content use).

## Packaging layout

PyInstaller **onedir** (chosen over onefile on measured respawn cost:
onedir 334 MB / handshake 421–448 ms vs onefile 124 MB /
1572–1646 ms — see `apps/desktop/README.md` decision table). The
onedir tree ships as a Tauri **resource**, not `externalBin`
(single-file naming was rejected with onefile).

Deb tree (relevant paths):

```
usr/bin/sement                      # Tauri shell binary
usr/lib/sement/resources/sidecar/   # PyInstaller onedir tree
    sidecar                         # frozen entry binary (spawned here)
    _internal/ ...                  # bundled python + deps
```

The supervisor spawns `<resource_dir>/sidecar/sidecar` and also probes
`<resource_dir>/resources/sidecar/sidecar` for bundler layout
variance. Build flags (`apps/desktop/scripts/build-sidecar.sh`):
`--onedir --name sidecar --paths src`, entry
`scripts/sidecar_entry.py` (package-context wrapper so relative
imports resolve), excludes `torch`, `torchvision`, `diffusers`,
`transformers`, `accelerate` — the base bundle carries no weights, so
generative/grounding providers honestly report `missing_weights`
(`lama-onnx`, `sd-inpaint`, `grounding-sam`); available out of the
box: `manual`, `classical-telea`, `core-color`, `core-warp`.

Artifacts (measured 2026-12-16): `sement_0.1.0_amd64.deb` 130 MB,
built and extracted-tree smoked. AppImage **failed**:
`failed to bundle project: failed to run linuxdeploy` with the
334 MB resource tree in the AppDir. The spike lane's minimal-shell
AppImage (106.93 MiB) succeeded — difference is the sidecar tree;
root cause unisolated. The sidecar bundle is x86_64-linux/glibc from
this host; rebuild per target platform. No code signing, no
auto-update, no crash reporting.

## Dev run commands

```fish
# frontend + tauri cli deps (once)
npm --prefix apps/web install
npm --prefix apps/desktop install

# shell in dev: vite :5173 via beforeDevCommand, dev sidecar via env
set -x SEMENT_DEV_SIDECAR 1
# optional: set -x SEMENT_WORKSPACE ~/my-workspace
npm --prefix apps/desktop run tauri
```

`SEMENT_DEV_SIDECAR=1` spawns `<repo>/.venv/bin/python -m sement.sidecar`
(cwd = repo root) — no PyInstaller build needed while iterating.
Without it the shell expects the bundled resource and logs
`sidecar spec: NONE` if missing; RPCs then fail `E_SIDECAR_SPAWN`.

Browser-only dev (no Tauri):

```fish
python -m sement.dev_bridge --workspace <dir>   # :8765, --port to override
npm --prefix apps/web run dev                    # vite :5173
```

## Build commands

```fish
# 1. frozen sidecar into src-tauri/resources/sidecar/ (onedir, gitignored)
#    MUST run before any cargo/tauri build: tauri-build fails without it
bash apps/desktop/scripts/build-sidecar.sh

# 2. frontend dist (tauri build also runs this via beforeBuildCommand)
npm --prefix apps/web run build

# 3. bundle (deb + appimage targets configured; appimage currently fails, see below)
cd apps/desktop && ./node_modules/.bin/tauri build
```

Notes: `frontendDist` is `"../../web/dist"` relative to `src-tauri/`
(i.e. `apps/web/dist`); vite `base: "./"` keeps bundled assets
relative so the `tauri://localhost` protocol serves them at any
mount depth.

## Known limitations

Mirrors `M2-report.md` exceptions — this is the short list:

- **Linux only, tested here.** Windows (NSIS + WebView2 offline
  payload decision) and macOS (signing/notarization) untested;
  WKWebView/WebView2 WebGL2 + pen unproven. Deb depends on system
  `webkit2gtk-4.1`.
- **AppImage production build fails** at linuxdeploy (verbatim in
  `apps/desktop/README.md`); deb is the shipped Linux artifact.
- **No live Tauri click-through QA.** Smokes prove process +
  handshake + sidecar child. `workspace://` serving and
  `pick_workspace` are wired but not exercised live; the frontend
  does not yet call `pick_workspace` or listen for
  `workspace-changed` (dismissal returns `E_CANCELLED`).
- **Pen/DPR gates open**: T2 blocked-hardware (no tablet; synthetic
  tilt lost in WebKitGTK ctor), T3 DPR 2 untestable on this host,
  T1 30 min soak unrun (25 s × 3 done).
- **R7 provider install flow not in UI** — Providers tab status-only.
- **Frontend mask probing assumes CAS layout** until the bridge
  serves blob ids.
- **Single ~507 kB JS chunk**; CSP `null`; no auto-update/signing.
