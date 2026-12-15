import { useState } from "react";
import { Button } from "@heroui/react";
import { Check, Copy, Eye, EyeOff, Pencil, RefreshCw, Trash2, Wrench, X } from "lucide-react";
import type { Proposal, ProviderCapability, Region } from "../api/engine";
import type { LeftRightPair } from "../lib/geometry";
import { swapSideLabel } from "../lib/geometry";

const btn = "h-7 px-2 text-xs";
const smallBtn = "h-6 px-1.5 text-[11px]";

export function fmtScore(v: number | null | undefined): string {
  return v === null || v === undefined ? "not reported" : v.toFixed(3);
}

/** des-1 rule: scores labelled separately, never merged/coloured/sorted. */
export function ScoreBlock({ confidence }: { confidence: Region["confidence"] }) {
  const { detection, label, mask_iou_pred } = confidence;
  const labelEqDetection =
    detection !== null && label !== null && Math.abs(detection - label) < 1e-9;
  return (
    <dl className="mt-1 space-y-0.5 font-mono2 text-[11px] leading-snug text-[#c3c9d4]">
      <div className="flex justify-between gap-2">
        <dt>Detector match score</dt><dd className="text-[#eef0f4]">{fmtScore(detection)}</dd>
      </div>
      <div className="flex justify-between gap-2">
        <dt>Mask-fit score (model-predicted IoU)</dt><dd className="text-[#eef0f4]">{fmtScore(mask_iou_pred)}</dd>
      </div>
      <div className="flex justify-between gap-2">
        <dt>Label confidence</dt>
        <dd className="text-[#eef0f4]">
          {label === null || label === undefined ? "not reported" : fmtScore(label)}
          {labelEqDetection && <span className="text-[#ffb224]"> — label == detection (same number by construction, not independent evidence)</span>}
        </dd>
      </div>
    </dl>
  );
}

interface Props {
  regions: Region[];
  proposals: Proposal[];
  activeRegionId: string | null;
  selectedProposalId: string | null;
  onSelectRegion: (id: string) => void;
  onSelectProposal: (id: string) => void;
  onToggleVisible: (r: Region, visible: boolean) => void;
  onRename: (r: Region, label: string) => void;
  onDelete: (r: Region) => void;
  onDuplicate: (r: Region) => void;
  onRevalidate: (r: Region) => void;
  onAcceptProposal: (p: Proposal) => void;
  onFixProposal: (p: Proposal) => void;
  fixProposalId: string | null;
  onCancelFix: () => void;
  onRejectProposal: () => void;
  pairs: LeftRightPair[];
  pairMaskInfo: Record<string, string>;
  onCheckPairMasks: (pair: LeftRightPair) => void;
  onSwapPair: (left: Region, right: Region) => void;
  segmentAvailable: boolean;
  segmentReason: string | null;
  analyseLabels: string;
  onAnalyseLabels: (v: string) => void;
  onRunAnalyse: () => void;
  onImportMask: (label: string, file: File) => void;
  onImportMaskPath: (masksJsonPath: string) => void;
  failedOverlayIds: Set<string>;
  busy: boolean;
}

export default function RegionsTab(props: Props) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const [maskLabel, setMaskLabel] = useState("");
  const [maskFile, setMaskFile] = useState<File | null>(null);
  const [masksPath, setMasksPath] = useState("");

  const accepted = props.regions.filter((r) => r.status === "accepted");
  const regionById = new Map(props.regions.map((r) => [r.id, r]));
  const liveProposals = props.proposals.filter((p) => p.status === "proposal");

  const startRename = (r: Region) => {
    setEditingId(r.id);
    setEditValue(r.label ?? "");
  };
  const commitRename = (r: Region) => {
    const v = editValue.trim();
    if (v && v !== r.label) props.onRename(r, v);
    setEditingId(null);
  };

  return (
    <div className="flex flex-col gap-4 p-3">
      {/* Left/right pair warnings */}
      {props.pairs.length > 0 && (
        <section aria-label="Left and right pair warnings">
          <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#ffb224]">
            Left / right pair check
          </h3>
          {props.pairs.map((pair) => {
            const bothAccepted =
              regionById.get(pair.left.id)?.status === "accepted" &&
              regionById.get(pair.right.id)?.status === "accepted";
            const maskInfo = props.pairMaskInfo[pair.base];
            return (
              <div key={pair.base} className="mt-2 rounded-md border border-[#ffb224]/60 bg-[#ffb224]/10 p-2">
                <p className="text-xs font-semibold text-[#eef0f4]">
                  Possible swap: “{pair.left.label}” and “{pair.right.label}” share base “{pair.base}”.
                </p>
                <p className="mt-1 text-[11px] text-[#c3c9d4]">
                  Box overlap: {pair.bboxOverlap.toLocaleString()} px (IoU {pair.bboxIou.toFixed(3)}).
                  Left labels are a measured weak spot — check the masks before using either side.
                </p>
                {maskInfo && <p className="mt-1 font-mono2 text-[11px] text-[#eef0f4]">{maskInfo}</p>}
                <div className="mt-2 flex flex-wrap gap-1.5">
                  <Button size="sm" className={smallBtn} variant="secondary"
                    isDisabled={props.busy}
                    onPress={() => props.onCheckPairMasks(pair)}>
                    Check mask overlap
                  </Button>
                  {bothAccepted ? (
                    <Button size="sm" className={smallBtn} variant="primary" isDisabled={props.busy}
                      onPress={() => props.onSwapPair(regionById.get(pair.left.id)!, regionById.get(pair.right.id)!)}>
                      Swap labels (“{swapSideLabel(pair.left.label ?? "")}” ↔ “{swapSideLabel(pair.right.label ?? "")}”)
                    </Button>
                  ) : (
                    <p className="text-[11px] text-[#9aa3b2]">
                      Swap needs both sides accepted first (a proposal is not an accepted region).
                    </p>
                  )}
                </div>
              </div>
            );
          })}
        </section>
      )}

      {/* Accepted regions */}
      <section aria-label="Accepted regions">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">
          Accepted regions ({accepted.length})
        </h3>
        {accepted.length === 0 && (
          <p className="mt-2 text-xs text-[#9aa3b2]">
            None yet. Draw a mask with Brush/Polygon/etc., or import a manual mask below — manual selection is the demonstrated path.
          </p>
        )}
        <ul className="mt-2 space-y-1.5">
          {accepted.map((r) => {
            const active = r.id === props.activeRegionId;
            const label = r.display_label ?? r.label ?? "(unlabelled)";
            return (
              <li key={r.id}
                className={`rounded-md border p-2 ${active ? "border-[#ffb224] bg-[#ffb224]/10" : "border-[#2a2f39] bg-[#1c2027]"}`}>
                <div className="flex items-center gap-1.5">
                  <button type="button" className="min-w-0 flex-1 text-left" onClick={() => props.onSelectRegion(r.id)}
                    aria-pressed={active} aria-label={`Select region ${label}`}>
                    <span className="block truncate text-xs font-medium text-[#eef0f4]">{label}</span>
                    <span className="block font-mono2 text-[10px] text-[#9aa3b2]">
                      bbox [{r.bbox.join(", ")}]
                      {props.failedOverlayIds.has(r.id) && " · mask overlay unavailable (bbox shown)"}
                    </span>
                  </button>
                  {r.stale && (
                    <span className="rounded border border-dashed border-[#ff6369] px-1 py-0.5 font-mono2 text-[10px] font-semibold uppercase text-[#ff6369]">
                      Stale
                    </span>
                  )}
                </div>
                {r.stale && (
                  <p className="mt-1 text-[11px] text-[#c3c9d4]">
                    Geometry no longer matches the current image. Recover by revalidating, re-selecting with a tool, or importing a fresh mask.
                  </p>
                )}
                {editingId === r.id ? (
                  <form className="mt-1.5 flex gap-1" onSubmit={(e) => { e.preventDefault(); commitRename(r); }}>
                    <input autoFocus value={editValue} onChange={(e) => setEditValue(e.target.value)}
                      className="h-7 min-w-0 flex-1 rounded border border-[#2a2f39] bg-[#0e1013] px-2 text-xs text-[#eef0f4]"
                      aria-label={`New label for ${label}`} />
                    <Button size="sm" className={btn} variant="primary" type="submit" isDisabled={props.busy || !editValue.trim()}>Save</Button>
                    <Button size="sm" className={btn} variant="secondary" onPress={() => setEditingId(null)}>Cancel</Button>
                  </form>
                ) : (
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    <Button size="sm" className={smallBtn} variant="secondary" isDisabled={props.busy}
                      onPress={() => props.onToggleVisible(r, !(r.visible ?? true))}
                      aria-label={r.visible === false ? `Show ${label}` : `Hide ${label}`}>
                      {r.visible === false ? <EyeOff size={12} aria-hidden /> : <Eye size={12} aria-hidden />}
                      {r.visible === false ? "Show" : "Hide"}
                    </Button>
                    <Button size="sm" className={smallBtn} variant="secondary" isDisabled={props.busy} onPress={() => startRename(r)}>
                      <Pencil size={12} aria-hidden /> Rename
                    </Button>
                    <Button size="sm" className={smallBtn} variant="secondary" isDisabled={props.busy} onPress={() => props.onDuplicate(r)}>
                      <Copy size={12} aria-hidden /> Duplicate
                    </Button>
                    {r.stale && (
                      <Button size="sm" className={smallBtn} variant="secondary" isDisabled={props.busy} onPress={() => props.onRevalidate(r)}>
                        <RefreshCw size={12} aria-hidden /> Revalidate
                      </Button>
                    )}
                    <Button size="sm" className={smallBtn} variant="danger" isDisabled={props.busy} onPress={() => props.onDelete(r)}>
                      <Trash2 size={12} aria-hidden /> Delete
                    </Button>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      </section>

      {/* Suggested parts (proposals) */}
      <section aria-label="Suggested parts from analyse">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">
          Suggested parts ({liveProposals.length}) — dashed, unreviewed
        </h3>
        <p className="mt-1 text-[11px] text-[#9aa3b2]">
          Proposals affect nothing until accepted. Automatic localisation is experimental; check every mask.
        </p>
        {props.fixProposalId && (
          <div className="mt-2 rounded-md border border-[#6cb2f5] bg-[#6cb2f5]/10 p-2 text-xs text-[#eef0f4]">
            Fixing a proposal mask: draw your correction on the canvas now. On release the proposal is
            accepted, your correction applied, and the uncorrected copy deleted.
            <Button size="sm" className={`${smallBtn} ml-2`} variant="secondary" onPress={props.onCancelFix}>
              <X size={12} aria-hidden /> Cancel fix
            </Button>
          </div>
        )}
        <ul className="mt-2 space-y-1.5">
          {liveProposals.map((p) => {
            const label = p.display_label ?? p.prompt ?? "(unlabelled)";
            const selected = p.id === props.selectedProposalId;
            return (
              <li key={p.id}
                className={`rounded-md border border-dashed border-[#6cb2f5] bg-[#1c2027] p-2 ${selected ? "outline outline-1 outline-[#6cb2f5]" : ""}`}>
                <button type="button" className="w-full text-left" onClick={() => props.onSelectProposal(p.id)} aria-pressed={selected}>
                  <span className="text-xs font-medium text-[#eef0f4]">{label}</span>
                  <span className="ml-1 font-mono2 text-[10px] text-[#9aa3b2]">proposal · bbox [{p.bbox.join(", ")}]</span>
                </button>
                <ScoreBlock confidence={p.confidence} />
                <div className="mt-2 flex flex-wrap gap-1">
                  <Button size="sm" className={smallBtn} variant="primary" isDisabled={props.busy} onPress={() => props.onAcceptProposal(p)}>
                    <Check size={12} aria-hidden /> Use as-is
                  </Button>
                  <Button size="sm" className={smallBtn} variant="secondary" isDisabled={props.busy} onPress={() => props.onFixProposal(p)}>
                    <Wrench size={12} aria-hidden /> Fix mask
                  </Button>
                  <span className="inline-flex items-center" title="The engine bridge has no proposal-reject op in the M2 contract">
                    <Button size="sm" className={smallBtn} variant="secondary" isDisabled>
                      Reject
                    </Button>
                    <span className="ml-1 text-[10px] text-[#9aa3b2]">no reject op in bridge contract</span>
                  </span>
                </div>
              </li>
            );
          })}
        </ul>
        {!props.segmentAvailable && (
          <p className="mt-2 text-[11px] text-[#ffb224]" role="note">
            Segmentation unavailable — {props.segmentReason ?? "provider not available"}. Analyse below cannot run until it is; manual masks still work.
          </p>
        )}
        <form className="mt-3" onSubmit={(e) => { e.preventDefault(); props.onRunAnalyse(); }}>
          <label htmlFor="analyse-labels" className="text-[11px] font-medium text-[#c3c9d4]">Analyse labels (comma-separated)</label>
          <div className="mt-1 flex gap-1">
            <input id="analyse-labels" value={props.analyseLabels} onChange={(e) => props.onAnalyseLabels(e.target.value)}
              placeholder="arm_left, arm_right, head"
              className="h-8 min-w-0 flex-1 rounded border border-[#2a2f39] bg-[#0e1013] px-2 font-mono2 text-xs text-[#eef0f4]" />
            <Button size="sm" className="h-8 px-2" variant="primary" type="submit"
              isDisabled={props.busy || !props.segmentAvailable || !props.analyseLabels.trim()}>
              Run analyse
            </Button>
          </div>
          {!props.segmentAvailable && (
            <p className="mt-1 text-[10px] text-[#9aa3b2]">Run disabled: grounding-sam is not available (see Providers tab).</p>
          )}
        </form>
      </section>

      {/* Manual mask import */}
      <section aria-label="Import manual mask">
        <h3 className="font-display text-xs font-semibold uppercase tracking-wide text-[#9aa3b2]">Import manual mask</h3>
        <form className="mt-2 space-y-1.5" onSubmit={(e) => {
          e.preventDefault();
          if (maskLabel.trim() && maskFile) props.onImportMask(maskLabel.trim(), maskFile);
        }}>
          <input value={maskLabel} onChange={(e) => setMaskLabel(e.target.value)} placeholder="Label (e.g. arm_left)"
            aria-label="Manual mask label"
            className="h-8 w-full rounded border border-[#2a2f39] bg-[#0e1013] px-2 text-xs text-[#eef0f4]" />
          <input type="file" accept="image/png,image/webp,image/jpeg" aria-label="Mask image file"
            onChange={(e) => setMaskFile(e.target.files?.[0] ?? null)}
            className="block w-full font-mono2 text-[11px] text-[#c3c9d4]" />
          <Button size="sm" className={btn} variant="secondary" type="submit" isDisabled={props.busy || !maskLabel.trim() || !maskFile}>
            Upload + import mask
          </Button>
        </form>
        <form className="mt-2" onSubmit={(e) => { e.preventDefault(); if (masksPath.trim()) props.onImportMaskPath(masksPath.trim()); }}>
          <label htmlFor="masks-json-path" className="text-[11px] text-[#9aa3b2]">…or import from a workspace masks JSON ([{"{label, mask}"}] entries)</label>
          <div className="mt-1 flex gap-1">
            <input id="masks-json-path" value={masksPath} onChange={(e) => setMasksPath(e.target.value)} placeholder="masks.json"
              className="h-8 min-w-0 flex-1 rounded border border-[#2a2f39] bg-[#0e1013] px-2 font-mono2 text-xs text-[#eef0f4]" />
            <Button size="sm" className="h-8 shrink-0 px-2 text-xs" variant="secondary" type="submit" isDisabled={props.busy || !masksPath.trim()}>
              Import
            </Button>
          </div>
        </form>
      </section>
    </div>
  );
}
