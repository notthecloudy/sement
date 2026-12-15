import { useState } from "react";
import { Button } from "@heroui/react";
import { Play } from "lucide-react";
import type { ProviderCapability, Region } from "../api/engine";
import { isValidHex, normalizeHex } from "../lib/geometry";
import { ScoreBlock } from "./RegionsTab";

const inputCls = "h-8 w-full rounded border border-[#2a2f39] bg-[#0e1013] px-2 text-xs text-[#eef0f4]";
const numCls = "h-8 w-full rounded border border-[#2a2f39] bg-[#0e1013] px-2 font-mono2 text-xs text-[#eef0f4]";
const labelCls = "block text-[11px] font-medium text-[#c3c9d4]";

/** CIE Lab (D65, L 0..100) -> sRGB hex, for appearance swatches only. */
export function labToHex(lab: number[]): string | null {
  if (!Array.isArray(lab) || lab.length < 3) return null;
  const [L, a, b] = lab;
  const fy = (L + 16) / 116;
  const fx = fy + a / 500;
  const fz = fy - b / 200;
  const f = (t: number) => (t ** 3 > 0.008856 ? t ** 3 : (t - 16 / 116) / 7.787);
  const Xn = 0.95047, Yn = 1.0, Zn = 1.08883;
  let r = f(fx) * Xn;
  let g = f(fy) * Yn;
  let bl = f(fz) * Zn;
  // XYZ -> linear sRGB
  const lin = [
    3.2406 * r - 1.5372 * g - 0.4986 * bl,
    -0.9689 * r + 1.8758 * g + 0.0415 * bl,
    0.0557 * r - 0.2040 * g + 1.0570 * bl,
  ];
  const gamma = (v: number) => {
    const c = Math.min(1, Math.max(0, v));
    return Math.round((c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055) * 255);
  };
  const [R, G, B] = lin.map(gamma);
  const hex = (v: number) => v.toString(16).padStart(2, "0");
  return `#${hex(R)}${hex(G)}${hex(B)}`;
}

export interface RecolourForm { hex: string; strength: number }
export interface WarpForm { anchorX: string; anchorY: string; tipX: string; tipY: string; targetX: string; targetY: string }
export interface FillForm { provider: string; prompt: string; negativePrompt: string; seed: string; steps: string; guidance: string }

interface Props {
  activeRegion: Region | null;
  selectedProposal: Region | null; // proposal-shaped (id/label/confidence/bbox only)
  capabilities: ProviderCapability[];
  lastPreviewMaskPixels: number | null;
  hasPending: boolean;
  busy: boolean;
  onRunRecolour: (f: RecolourForm) => void;
  onRunWarp: (f: WarpForm) => void;
  onRunFill: (f: FillForm) => void;
  exportPath: string;
  onExportPath: (v: string) => void;
  onExport: () => void;
}

const FILL_PROVIDERS = ["classical-telea", "lama-onnx", "sd-inpaint"] as const;

function numField(label: string, value: string, set: (v: string) => void, id: string) {
  return (
    <label key={id} className={labelCls}>
      {label}
      <input id={id} type="number" inputMode="decimal" value={value} onChange={(e) => set(e.target.value)} className={`${numCls} mt-0.5`} />
    </label>
  );
}

export default function PropertiesTab(props: Props) {
  const [hex, setHex] = useState("#b03a5b");
  const [strength, setStrength] = useState(1);
  const [warp, setWarp] = useState<WarpForm>({ anchorX: "", anchorY: "", tipX: "", tipY: "", targetX: "", targetY: "" });
  const [fill, setFill] = useState<FillForm>({ provider: "classical-telea", prompt: "", negativePrompt: "", seed: "0", steps: "", guidance: "" });

  const region = props.activeRegion;
  const noTargetReason = !region
    ? "Select an accepted region first (Regions tab or pick tool)."
    : region.stale
      ? "Region is stale — revalidate or re-select its mask before editing."
      : props.hasPending
        ? "A preview is pending — keep or discard it in the strip below first."
        : null;

  const warpComplete = [warp.anchorX, warp.anchorY, warp.tipX, warp.tipY, warp.targetX, warp.targetY].every((v) => v.trim() !== "" && Number.isFinite(Number(v)));
  const capById = new Map(props.capabilities.map((c) => [c.id, c]));
  const sdCap = capById.get("sd-inpaint");
  const sdAvailable = sdCap?.status === "available";
  const sdReason = !sdCap ? "sd-inpaint not reported by bridge" : sdCap.status !== "available" ? `${sdCap.status}: ${sdCap.reason ?? "unavailable"}` : null;
  const fillCap = capById.get(fill.provider);
  const fillUnavailable = fill.provider !== "classical-telea" && fillCap?.status !== "available";

  const swatches = (() => {
    const dom = region?.appearance?.dominant_lab ?? [];
    return dom.map((d) => ({ hex: labToHex(d.lab), weight: d.weight })).filter((s) => s.hex);
  })();

  return (
    <div className="flex flex-col gap-4 p-3">
      <section aria-label="Active region">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">Active region</h3>
        {region ? (
          <div className="mt-2 rounded-md border border-[#2a2f39] bg-[#1c2027] p-2">
            <p className="text-xs font-medium text-[#eef0f4]">{region.display_label ?? region.label ?? "(unlabelled)"}
              {region.stale && <span className="ml-2 rounded border border-dashed border-[#ff6369] px-1 font-mono2 text-[10px] uppercase text-[#ff6369]">Stale</span>}
            </p>
            <dl className="mt-1 space-y-0.5 text-[11px] text-[#9aa3b2]">
              <div className="flex justify-between gap-2"><dt>Status</dt><dd className="font-mono2 text-[#c3c9d4]">{region.status}</dd></div>
              <div className="flex justify-between gap-2"><dt>bbox [x0,y0,x1,y1]</dt><dd className="font-mono2 text-[#c3c9d4]">[{region.bbox.join(", ")}]</dd></div>
              <div className="flex justify-between gap-2"><dt>Mask pixels</dt><dd className="font-mono2 text-[#c3c9d4]">{props.lastPreviewMaskPixels !== null ? props.lastPreviewMaskPixels.toLocaleString() : "—"}</dd></div>
              {region.appearance?.lum_mean !== undefined && region.appearance?.lum_mean !== null && (
                <div className="flex justify-between gap-2"><dt>Luminance mean</dt><dd className="font-mono2 text-[#c3c9d4]">{region.appearance.lum_mean.toFixed(1)}</dd></div>
              )}
            </dl>
            <ScoreBlock confidence={region.confidence} />
            {swatches.length > 0 && (
              <div className="mt-2 flex items-center gap-1.5" aria-label="Dominant appearance colours">
                {swatches.map((s, i) => (
                  <span key={i} title={`${s.hex} · weight ${s.weight.toFixed(2)}`}
                    className="h-5 w-5 rounded border border-[#2a2f39]" style={{ backgroundColor: s.hex ?? "#888" }} />
                ))}
                <span className="text-[10px] text-[#9aa3b2]">dominant appearance</span>
              </div>
            )}
          </div>
        ) : (
          <p className="mt-2 text-xs text-[#9aa3b2]">No accepted region selected.</p>
        )}
        {props.selectedProposal && (
          <div className="mt-2 rounded-md border border-dashed border-[#6cb2f5] bg-[#1c2027] p-2">
            <p className="text-xs font-medium text-[#eef0f4]">Selected proposal: {props.selectedProposal.label ?? "(unlabelled)"} <span className="font-mono2 text-[10px] text-[#9aa3b2]">(dashed — not an edit target until accepted)</span></p>
            <ScoreBlock confidence={props.selectedProposal.confidence} />
          </div>
        )}
      </section>

      <section aria-label="Pending edit — run a preview" className="space-y-4">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">Edit preview (single commit point below)</h3>
        {noTargetReason && <p className="text-[11px] text-[#ffb224]" role="note">{noTargetReason}</p>}

        <form onSubmit={(e) => { e.preventDefault(); if (!noTargetReason && isValidHex(hex)) props.onRunRecolour({ hex: normalizeHex(hex), strength }); }}>
          <p className="text-xs font-semibold text-[#eef0f4]">Recolour</p>
          <div className="mt-1.5 flex items-center gap-2">
            <input type="color" value={isValidHex(hex) ? normalizeHex(hex) : "#9775fa"} aria-label="Recolour target colour"
              onChange={(e) => setHex(e.target.value)} className="h-8 w-10 shrink-0 cursor-pointer rounded border border-[#2a2f39] bg-transparent" />
            <input value={hex} onChange={(e) => setHex(e.target.value)} aria-label="Recolour target hex"
              className={`${numCls} min-w-0 flex-1`} />
          </div>
          {!isValidHex(hex) && <p className="mt-1 text-[11px] text-[#ffb224]">Enter a 6-digit hex colour like #b03a5b.</p>}
          <label className={`${labelCls} mt-2`}>
            Strength <span className="font-mono2 text-[#eef0f4]">{strength.toFixed(2)}</span>
            <input type="range" min={0} max={2} step={0.05} value={strength} aria-label="Recolour strength"
              onChange={(e) => setStrength(Number(e.target.value))} className="mt-1 w-full" />
          </label>
          <Button type="submit" size="sm" className="mt-2 h-8 px-3 text-xs" variant="primary"
            isDisabled={!!noTargetReason || props.busy || !isValidHex(hex)}>
            <Play size={12} aria-hidden /> Run recolour preview
          </Button>
        </form>

        <form onSubmit={(e) => { e.preventDefault(); if (!noTargetReason && warpComplete) props.onRunWarp(warp); }}>
          <p className="text-xs font-semibold text-[#eef0f4]">Warp (axial stretch)</p>
          <p className="mt-0.5 text-[11px] text-[#9aa3b2]">Image-pixel coordinates. Off-canvas points are refused by the engine, never clamped silently.</p>
          <div className="mt-1.5 grid grid-cols-2 gap-2">
            {numField("Anchor x", warp.anchorX, (v) => setWarp({ ...warp, anchorX: v }), "warp-anchor-x")}
            {numField("Anchor y", warp.anchorY, (v) => setWarp({ ...warp, anchorY: v }), "warp-anchor-y")}
            {numField("Tip x", warp.tipX, (v) => setWarp({ ...warp, tipX: v }), "warp-tip-x")}
            {numField("Tip y", warp.tipY, (v) => setWarp({ ...warp, tipY: v }), "warp-tip-y")}
            {numField("Target tip x", warp.targetX, (v) => setWarp({ ...warp, targetX: v }), "warp-target-x")}
            {numField("Target tip y", warp.targetY, (v) => setWarp({ ...warp, targetY: v }), "warp-target-y")}
          </div>
          <Button type="submit" size="sm" className="mt-2 h-8 px-3 text-xs" variant="primary"
            isDisabled={!!noTargetReason || props.busy || !warpComplete}>
            <Play size={12} aria-hidden /> Run warp preview
          </Button>
          {!warpComplete && <p className="mt-1 text-[10px] text-[#9aa3b2]">Fill all six coordinates to enable.</p>}
        </form>

        <form onSubmit={(e) => { e.preventDefault(); if (!noTargetReason && !fillUnavailable) props.onRunFill(fill); }}>
          <p className="text-xs font-semibold text-[#eef0f4]">Fill (vacated / erased area)</p>
          <label className={`${labelCls} mt-1.5`}>
            Provider
            <select value={fill.provider} onChange={(e) => setFill({ ...fill, provider: e.target.value })}
              aria-label="Fill provider" className={`${inputCls} font-mono2 mt-0.5`}>
              {FILL_PROVIDERS.map((id) => {
                const cap = capById.get(id);
                const unavailable = id !== "classical-telea" && cap?.status !== "available";
                return <option key={id} value={id} disabled={unavailable}>{id}{unavailable ? ` — ${cap?.status ?? "not reported"}` : ""}</option>;
              })}
            </select>
          </label>
          {fillUnavailable && (
            <p className="mt-1 text-[11px] text-[#ffb224]">{fill.provider} unavailable: {fillCap?.reason ?? "not reported by bridge"}</p>
          )}
          <div className={`mt-2 space-y-2 ${fill.provider === "sd-inpaint" ? "" : "opacity-60"}`}>
            <label className={labelCls}>
              Prompt {fill.provider !== "sd-inpaint" && <span className="text-[#9aa3b2]">(sd-inpaint only)</span>}
              <input value={fill.prompt} disabled={fill.provider !== "sd-inpaint"} onChange={(e) => setFill({ ...fill, prompt: e.target.value })}
                aria-label="Fill prompt" className={`${inputCls} mt-0.5`} placeholder="sd-inpaint prompt" />
            </label>
            <label className={labelCls}>
              Seed {fill.provider !== "sd-inpaint" && <span className="text-[#9aa3b2]">(sd-inpaint only)</span>}
              <input type="number" value={fill.seed} disabled={fill.provider !== "sd-inpaint"} onChange={(e) => setFill({ ...fill, seed: e.target.value })}
                aria-label="Fill seed" className={`${numCls} mt-0.5`} />
            </label>
            {fill.provider === "sd-inpaint" && sdReason && (
              <p className="text-[11px] text-[#ffb224]">sd-inpaint unusable: {sdReason}</p>
            )}
          </div>
          <Button type="submit" size="sm" className="mt-2 h-8 px-3 text-xs" variant="primary"
            isDisabled={!!noTargetReason || props.busy || fillUnavailable}>
            <Play size={12} aria-hidden /> Run fill preview
          </Button>
        </form>
      </section>

      <section aria-label="Export">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">Export current image</h3>
        <div className="mt-1.5 flex gap-1">
          <input value={props.exportPath} onChange={(e) => props.onExportPath(e.target.value)} aria-label="Export path inside workspace"
            className={`${numCls} min-w-0 flex-1`} />
          <Button size="sm" className="h-8 shrink-0 px-2 text-xs" variant="secondary" isDisabled={props.busy || !props.exportPath.trim()} onPress={props.onExport}>
            Export
          </Button>
        </div>
        <p className="mt-1 text-[10px] text-[#9aa3b2]">Workspace-relative path; written by the engine, then shown in the result line.</p>
      </section>
    </div>
  );
}
