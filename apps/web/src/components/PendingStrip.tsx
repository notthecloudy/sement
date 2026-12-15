import { Button } from "@heroui/react";
import { Bot, Check, X } from "lucide-react";
import { outsideDiffLine, type PreviewResult } from "../api/engine";

interface Props {
  preview: PreviewResult;
  beforeUrl: string | null;
  afterUrl: string | null;
  confirmDegraded: boolean;
  onConfirmChange: (v: boolean) => void;
  onKeep: () => void;
  onDiscard: () => void;
  busy: boolean;
}

function fmtN(v: number | null | undefined): string {
  return v === null || v === undefined ? "unavailable" : v.toLocaleString();
}

export default function PendingStrip(p: Props) {
  const { preview } = p;
  const isAgent = !!preview.actor && preview.actor !== "user";
  const keepDisabled = p.busy || (preview.degraded && !p.confirmDegraded);
  return (
    <div className="border-t-2 border-[#ffb224] bg-[#16191f] px-3 py-2" role="region" aria-label="Pending preview — single commit point">
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-[220px] flex-1">
          <p className="font-display text-xs font-semibold uppercase tracking-wide text-[#ffb224]">
            Pending preview — {preview.op_type} {isAgent && (
              <span className="ml-1 inline-flex items-center gap-1 normal-case text-[#6cb2f5]">
                <Bot size={12} aria-hidden /> agent ({preview.actor}) — never auto-committed
              </span>
            )}
          </p>
          <dl className="mt-1 space-y-0.5 font-mono2 text-[11px] text-[#c3c9d4]">
            <div className="flex gap-2"><dt className="w-44 shrink-0 text-[#9aa3b2]">Requested region pixels</dt><dd>{fmtN(preview.affected.mask_pixels)}</dd></div>
            <div className="flex gap-2"><dt className="w-44 shrink-0 text-[#9aa3b2]">Affected pixels (expanded)</dt><dd>{fmtN(preview.affected.affected_pixels)}</dd></div>
            {preview.affected.holes_count !== null && preview.affected.holes_count !== undefined && (
              <div className="flex gap-2"><dt className="w-44 shrink-0 text-[#9aa3b2]">Hole pixels</dt><dd>{fmtN(preview.affected.holes_count)}</dd></div>
            )}
            {preview.affected.vacated_count !== null && preview.affected.vacated_count !== undefined && (
              <div className="flex gap-2"><dt className="w-44 shrink-0 text-[#9aa3b2]">Vacated pixels</dt><dd>{fmtN(preview.affected.vacated_count)}</dd></div>
            )}
            <div className="flex gap-2"><dt className="w-44 shrink-0 text-[#9aa3b2]">Outside-diff</dt><dd className="text-[#eef0f4]">{outsideDiffLine(preview.affected.outside_diff)}</dd></div>
          </dl>
          {preview.degraded && (
            <div className="mt-1.5 rounded border border-dashed border-[#ffb224] bg-[#ffb224]/10 p-2" role="alert">
              <p className="text-[11px] font-semibold text-[#ffb224]">Degraded preview — engine could not fully honour this edit:</p>
              {preview.degraded_reasons.length > 0 ? (
                <ul className="mt-0.5 list-disc pl-4 text-[11px] text-[#eef0f4]">
                  {preview.degraded_reasons.map((r, i) => <li key={i}>{r}</li>)}
                </ul>
              ) : (
                <p className="mt-0.5 text-[11px] text-[#eef0f4]">
                  The engine flagged this preview degraded but gave no reason text. Check the hole/affected counts above before keeping.
                </p>
              )}
              <label className="mt-1.5 flex cursor-pointer items-center gap-2 text-[11px] text-[#eef0f4]">
                <input type="checkbox" checked={p.confirmDegraded} onChange={(e) => p.onConfirmChange(e.target.checked)}
                  className="h-4 w-4 accent-[#ffb224]" aria-label="Confirm degraded preview" />
                I understand this preview is degraded — keep it anyway
              </label>
            </div>
          )}
          <div className="mt-2 flex items-center gap-2">
            <Button size="sm" className="h-8 px-3 text-xs" variant="primary" isDisabled={keepDisabled} onPress={p.onKeep}>
              <Check size={13} aria-hidden /> Keep (Ctrl+Enter)
            </Button>
            <Button size="sm" className="h-8 px-3 text-xs" variant="danger" isDisabled={p.busy} onPress={p.onDiscard}>
              <X size={13} aria-hidden /> Discard (Esc)
            </Button>
            {preview.degraded && !p.confirmDegraded && (
              <span className="text-[11px] text-[#9aa3b2]">Keep is disabled until the degraded confirmation above is ticked.</span>
            )}
          </div>
        </div>
        <div className="flex gap-2" aria-label="Before and after thumbnails">
          <figure className="text-center">
            {p.beforeUrl ? <img src={p.beforeUrl} alt="Before preview thumbnail" className="h-20 w-28 rounded border border-[#2a2f39] object-contain bg-[#0e1013]" /> : <div className="h-20 w-28 rounded border border-dashed border-[#2a2f39]" />}
            <figcaption className="mt-0.5 font-mono2 text-[10px] text-[#9aa3b2]">before (committed)</figcaption>
          </figure>
          <figure className="text-center">
            {p.afterUrl ? <img src={p.afterUrl} alt="After preview thumbnail" className="h-20 w-28 rounded border border-[#ffb224] object-contain bg-[#0e1013]" /> : <div className="h-20 w-28 rounded border border-dashed border-[#2a2f39]" />}
            <figcaption className="mt-0.5 font-mono2 text-[10px] text-[#ffb224]">after (pending)</figcaption>
          </figure>
        </div>
      </div>
    </div>
  );
}
