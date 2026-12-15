import { useState } from "react";
import { Button } from "@heroui/react";
import { FolderOpen, ImagePlus, RefreshCw } from "lucide-react";

export type BridgeState = "loading" | "online" | "offline";

interface Props {
  bridgeState: BridgeState;
  workspace: string | null;
  bridgeUrl: string;
  busy: boolean;
  onRetry: () => void;
  onOpenProject: (project: string) => void;
  onCreateProject: (project: string, kind: string, file: File) => void;
  onCreateFromPath: (project: string, kind: string, imagePath: string) => void;
}

const inputCls = "h-9 w-full rounded border border-[#2a2f39] bg-[#0e1013] px-2 text-sm text-[#eef0f4]";

export default function Welcome(p: Props) {
  const [openPath, setOpenPath] = useState("");
  const [newPath, setNewPath] = useState("");
  const [kind, setKind] = useState("photo");
  const [file, setFile] = useState<File | null>(null);
  const [wsImagePath, setWsImagePath] = useState("");

  return (
    <div className="flex h-full items-center justify-center overflow-y-auto p-6">
      <div className="w-full max-w-xl rounded-xl border border-[#2a2f39] bg-[#16191f] p-6 shadow-2xl">
        <h1 className="font-display text-2xl font-bold tracking-tight text-[#eef0f4]">
          sement <span className="text-[#ffb224]">editor</span>
        </h1>
        <p className="mt-1 text-sm text-[#9aa3b2]">
          Manual-first region editing. The Python engine owns every pixel; this shell only draws and asks.
        </p>

        <div className="mt-4 rounded-md border border-[#2a2f39] bg-[#0e1013] p-3 font-mono2 text-[11px] leading-relaxed text-[#c3c9d4]" role="status">
          {p.bridgeState === "online" && (
            <>
              <p className="text-[#4cc38a]">● Bridge online — {p.bridgeUrl}</p>
              <p>Workspace: <span className="text-[#eef0f4]">{p.workspace ?? "not reported by /health"}</span></p>
              <p className="text-[#9aa3b2]">Project paths below are relative to that workspace.</p>
            </>
          )}
          {p.bridgeState === "loading" && <p>Connecting to engine bridge at {p.bridgeUrl}…</p>}
          {p.bridgeState === "offline" && (
            <>
              <p className="text-[#ff6369]">● Bridge unreachable — {p.bridgeUrl}</p>
              <p className="text-[#9aa3b2]">Start it with: <span className="text-[#eef0f4]">.venv/bin/python -m sement.dev_bridge --workspace &lt;dir&gt;</span></p>
              <Button size="sm" className="mt-2 h-8 px-3 text-xs" variant="primary" onPress={p.onRetry}>
                <RefreshCw size={13} aria-hidden /> Retry connection
              </Button>
            </>
          )}
        </div>

        <form className="mt-5" onSubmit={(e) => { e.preventDefault(); if (openPath.trim()) p.onOpenProject(openPath.trim()); }}>
          <label htmlFor="open-project" className="text-xs font-semibold text-[#eef0f4]">
            <FolderOpen size={13} className="mr-1 inline" aria-hidden /> Open existing project
          </label>
          <div className="mt-1.5 flex gap-2">
            <input id="open-project" value={openPath} onChange={(e) => setOpenPath(e.target.value)}
              placeholder="projects/my-character"
              className={`${inputCls} min-w-0 flex-1 font-mono2`} />
            <Button type="submit" size="sm" className="h-9 shrink-0 px-3 text-xs" variant="primary"
              isDisabled={p.busy || p.bridgeState !== "online" || !openPath.trim()}>
              Open
            </Button>
          </div>
        </form>

        <form className="mt-5 border-t border-[#2a2f39] pt-5" onSubmit={(e) => {
          e.preventDefault();
          if (newPath.trim() && file) p.onCreateProject(newPath.trim(), kind, file);
        }}>
          <p className="text-xs font-semibold text-[#eef0f4]">
            <ImagePlus size={13} className="mr-1 inline" aria-hidden /> Create project from an image
          </p>
          <label htmlFor="new-project" className="mt-2 block text-[11px] text-[#9aa3b2]">New project path (workspace-relative)</label>
          <input id="new-project" value={newPath} onChange={(e) => setNewPath(e.target.value)}
            placeholder="projects/new-sprite"
            className={`${inputCls} mt-1 font-mono2`} />
          <div className="mt-2 grid grid-cols-2 gap-2">
            <label className="text-[11px] text-[#9aa3b2]">
              Image kind
              <select value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Image kind"
                className={`${inputCls} mt-1`}>
                <option value="photo">photo</option>
                <option value="pixel_art">pixel_art</option>
                <option value="illustration">illustration</option>
                <option value="other">other</option>
              </select>
            </label>
            <label className="text-[11px] text-[#9aa3b2]">
              Source image
              <input type="file" accept="image/png,image/jpeg,image/webp" aria-label="Source image file"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                className="mt-2 block w-full font-mono2 text-[11px] text-[#c3c9d4]" />
            </label>
          </div>
          {kind === "pixel_art" && (
            <p className="mt-2 text-[11px] text-[#ffb224]" role="note">
              Pixel art: automatic proposals measured ~1-in-6 correct here. Manual selection is the supported path.
            </p>
          )}
          <Button type="submit" size="sm" className="mt-3 h-9 px-3 text-xs" variant="primary"
            isDisabled={p.busy || p.bridgeState !== "online" || !newPath.trim() || !file}>
            Upload + create + open
          </Button>
          <p className="mt-1 text-[10px] text-[#9aa3b2]">Uploads go to the bridge workspace (dev-only), then the engine creates the project from that copy — no bytes are faked.</p>
        </form>

        <form className="mt-5 border-t border-[#2a2f39] pt-5" onSubmit={(e) => {
          e.preventDefault();
          if (newPath.trim() && wsImagePath.trim()) p.onCreateFromPath(newPath.trim(), kind, wsImagePath.trim());
        }}>
          <p className="text-xs font-semibold text-[#eef0f4]">…or create from an image already in the workspace</p>
          <label htmlFor="ws-image" className="mt-2 block text-[11px] text-[#9aa3b2]">Workspace-relative image path</label>
          <div className="mt-1 flex gap-2">
            <input id="ws-image" value={wsImagePath} onChange={(e) => setWsImagePath(e.target.value)}
              placeholder="inputs/sprite.png"
              className={`${inputCls} min-w-0 flex-1 font-mono2`} />
            <Button type="submit" size="sm" className="h-9 shrink-0 px-3 text-xs" variant="secondary"
              isDisabled={p.busy || p.bridgeState !== "online" || !newPath.trim() || !wsImagePath.trim()}>
              Create + open
            </Button>
          </div>
          <p className="mt-1 text-[10px] text-[#9aa3b2]">Uses the project path + kind above. This path works even on bridge builds without /upload.</p>
        </form>
      </div>
    </div>
  );
}
