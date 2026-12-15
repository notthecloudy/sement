import { Bot, User } from "lucide-react";
import type { OpRecord } from "../api/engine";

interface Props {
  ops: OpRecord[];
  headOp: number;
  busy: boolean;
  onStepTo: (index: number) => void;
}

export default function HistoryDrawer({ ops, headOp, busy, onStepTo }: Props) {
  if (ops.length === 0) {
    return <p className="px-3 py-2 text-xs text-[#9aa3b2]">No committed ops yet. History appears here after the first edit.</p>;
  }
  return (
    <ol className="flex max-h-44 flex-col gap-0.5 overflow-y-auto px-2 py-1.5" aria-label="Committed operation history">
      {ops.map((op) => {
        const isHead = op.index === headOp;
        const inRedoTail = op.index > headOp;
        const actor = op.actor ?? "user";
        const isAgent = actor !== "user";
        return (
          <li key={`${op.index}-${op.op_id ?? ""}`}>
            <button type="button" disabled={busy || isHead} onClick={() => onStepTo(op.index)}
              aria-current={isHead ? "true" : undefined}
              aria-label={`Step history to op ${op.index} ${op.type}${isHead ? " (current head)" : ""}`}
              className={`flex w-full items-center gap-2 rounded px-2 py-1 text-left font-mono2 text-[11px] ${
                isHead ? "bg-[#ffb224]/15 text-[#eef0f4] outline outline-1 outline-[#ffb224]/60" : "text-[#c3c9d4] hover:bg-[#1c2027]"
              } ${inRedoTail ? "opacity-45" : ""} disabled:cursor-default disabled:hover:bg-transparent`}>
              <span className="w-8 shrink-0 text-[#9aa3b2]">#{op.index}</span>
              <span className="min-w-0 flex-1 truncate">{op.type}</span>
              {op.degraded && <span className="rounded border border-dashed border-[#ffb224] px-1 text-[9px] uppercase text-[#ffb224]">degraded</span>}
              {inRedoTail && <span className="text-[9px] uppercase text-[#9aa3b2]">redo tail</span>}
              <span className={`inline-flex shrink-0 items-center gap-1 ${isAgent ? "text-[#6cb2f5]" : "text-[#9aa3b2]"}`}>
                {isAgent ? <Bot size={11} aria-hidden /> : <User size={11} aria-hidden />}
                {actor}
              </span>
              {isHead && <span className="shrink-0 text-[9px] uppercase text-[#ffb224]">head</span>}
            </button>
          </li>
        );
      })}
    </ol>
  );
}
