# sement desktop editor — M2 dev frontend

Vite + React + TypeScript + HeroUI (shell primitives) over the stdlib dev
bridge to the real Python engine. Custom WebGL2 tiled canvas; the engine
owns all pixels and project logic. No fake data: every control calls the
bridge or is absent/disabled-with-reason.

## Run

From the repo root, start the engine bridge (spike lane):

```fish
.venv/bin/python -m sement.dev_bridge --workspace <DIR>
# serves http://127.0.0.1:8765  (all project paths are relative to <DIR>)
```

Then the frontend:

```fish
cd apps/web
npm install
npm run dev        # http://127.0.0.1:5173
```

The bridge sends no CORS headers, so when the page is served by the Vite
dev/preview server (ports 5173/4173) the client uses the same-origin Vite
proxy `/__bridge` → `http://127.0.0.1:8765` (override the target with
`VITE_BRIDGE_PROXY_TARGET`). Set `VITE_ENGINE_URL` to talk to a bridge
directly (contract default `http://127.0.0.1:8765`); direct mode needs the
bridge to send CORS headers.

Production build / tests:

```fish
npm run build      # tsc --noEmit && vite build
npm test           # vitest run (pure logic: geometry/tiles, tool reducer, RPC envelope)
npm run preview    # serves dist/ on 4173 (proxy included)
```

## Bridge integration notes (verified live against dev_bridge.py)

- `/health` returns `{status:"ok", workspace, methods}` — client normalises
  to the contract `{ok:true,...}` shape.
- `/rpc` errors are JSON-RPC with the string code in `error_code` (int in
  `code`); WorkspaceTools `{error_code,message}` dicts are also handled.
- The current bridge build has **no `/upload` endpoint** (404) and **no
  CORS headers**. Upload-based create/import therefore fails with an
  explicit message; workspace-path alternatives are provided (create from
  workspace image path; import masks from a workspace masks JSON) and work
  today. `POST /upload {name, data_base64} -> {path}` remains the wired
  contract for when the spike lane adds it.
- Mask/affected blobs are CAS ids, not files: `/file?path=<blob>` 404s.
  The canvas probes, in order, the CAS layout path
  `<project>/blobs/<hh>/<rest>` (store.py) then the bare blob id, and
  degrades to labelled bbox outlines when neither is served. A blob-serving
  bridge route would make the first candidate unnecessary.
- Preview `affected` breakdown fields are tolerated when absent; the
  outside-diff line reads "unavailable" rather than being omitted or faked.

## Wired vs omitted

Wired to real RPC: health/capabilities, open/create project (upload or
workspace path), import manual masks (upload or workspace JSON), analyse,
accept/fix proposal, regions CRUD (rename/delete/duplicate/visibility/
revalidate), brush/eraser/polygon/lasso/rectangle/ellipse mask ops
(create_region when no region active, apply_mask_op otherwise; commit on
pointer-up), recolour/warp/fill previews → pending strip (Keep/Discard,
degraded confirmation), undo/redo + history stepping, export, left/right
pair warning + mask-overlap check + label swap, external-change poll.

Omitted or disabled-with-reason (never faked):

- Point/Box prompt tools — absent: engine `analyse` takes labels only.
- Proposal Reject — disabled: no reject-proposal op in the bridge contract.
- Provider download buttons — absent: install flow is M2-later (R7);
  Providers tab shows honest states + env vars + licence only.
- Fill prompt/seed — disabled unless sd-inpaint is selected and available.
- Tauri transport — stub that throws "not wired until spike passes".
- Compare toggle without a pending preview — disabled with reason text.
- Canvas shows only the active region / selected proposal / pending
  affected masks (bounded fetches); other regions are bbox-pickable but
  their masks are not all composited at once.

## Stack pins

- `@heroui/react` **3.2.9 exact** — npm metadata and the tarball `LICENSE`
  file both Apache-2.0 (verified at adoption, per research doc). Core only,
  no Pro components. Tailwind CSS v4 via `@tailwindcss/vite`.
- Icons: `lucide-react` only. React 19.3.1 exact.

Keyboard: H/V/B/E/P/L/R/O tools, Space-hold pan, Ctrl+Z/Y undo/redo,
Ctrl+Enter keep preview, Esc cancel/discard, `[`/`]` brush radius, arrows +
Enter on the focused canvas for keyboard-only mask correction. Shortcuts
never fire while typing in a field.
