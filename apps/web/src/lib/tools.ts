// Tool definitions + pure tool/gesture state reducer + keyboard mapping.
// Point/Box prompt tools are intentionally absent: the engine `analyse` op
// takes labels only (no point/box params), so those tools would be fake.

import type { Pt } from "./geometry";
import { roundPt } from "./geometry";

export type ToolId =
  | "hand"
  | "pick"
  | "brush"
  | "eraser"
  | "polygon"
  | "lasso"
  | "rectangle"
  | "ellipse";

export interface ToolDef {
  id: ToolId;
  label: string;
  shortcut: string;
  hint: string;
}

export const TOOLS: ToolDef[] = [
  { id: "hand", label: "Hand", shortcut: "H", hint: "Drag to pan. Hold Space with any tool." },
  { id: "pick", label: "Region pick", shortcut: "V", hint: "Click a region bbox to select it." },
  { id: "brush", label: "Brush", shortcut: "B", hint: "Paint mask. Commits on release. [ ] resize." },
  { id: "eraser", label: "Eraser", shortcut: "E", hint: "Erase mask. Commits on release. [ ] resize." },
  { id: "polygon", label: "Polygon", shortcut: "P", hint: "Click corners, Enter finishes, Backspace undoes a corner, Esc cancels." },
  { id: "lasso", label: "Lasso", shortcut: "L", hint: "Draw a freehand outline; commits on release." },
  { id: "rectangle", label: "Rectangle", shortcut: "R", hint: "Drag a rectangle; commits on release." },
  { id: "ellipse", label: "Ellipse", shortcut: "O", hint: "Drag an ellipse; commits on release." },
];

export function toolDef(id: ToolId): ToolDef {
  return TOOLS.find((t) => t.id === id) ?? TOOLS[0];
}

export const MIN_BRUSH_RADIUS = 1;
export const MAX_BRUSH_RADIUS = 250;

export function clampBrushRadius(r: number): number {
  if (!Number.isFinite(r)) return 8;
  return Math.round(Math.min(MAX_BRUSH_RADIUS, Math.max(MIN_BRUSH_RADIUS, r)));
}

export interface GestureState {
  /** in-progress points for brush/lasso/polygon (image coords) */
  points: Pt[];
  /** drag start for rectangle/ellipse */
  start: Pt | null;
  /** current drag point */
  current: Pt | null;
  /** keyboard cursor (image coords) or null when unused */
  kbCursor: Pt | null;
}

export const EMPTY_GESTURE: GestureState = { points: [], start: null, current: null, kbCursor: null };

export type GestureAction =
  | { type: "beginFreehand"; point: Pt }
  | { type: "extendFreehand"; point: Pt }
  | { type: "addVertex"; point: Pt }
  | { type: "popVertex" }
  | { type: "counterBegin"; point: Pt }
  | { type: "counterMove"; point: Pt }
  | { type: "kbMove"; dx: number; dy: number; origin: Pt }
  | { type: "kbPlace" }
  | { type: "reset" };

export function gestureReducer(state: GestureState, action: GestureAction): GestureState {
  switch (action.type) {
    case "beginFreehand":
      return { ...state, points: [action.point], start: action.point, current: action.point };
    case "extendFreehand": {
      const last = state.points[state.points.length - 1];
      if (last && last[0] === action.point[0] && last[1] === action.point[1]) return state;
      return { ...state, points: [...state.points, action.point], current: action.point };
    }
    case "addVertex":
      return { ...state, points: [...state.points, action.point], current: action.point };
    case "popVertex":
      return state.points.length ? { ...state, points: state.points.slice(0, -1) } : state;
    case "counterBegin":
      return { ...state, start: action.point, current: action.point, points: [] };
    case "counterMove":
      return state.start ? { ...state, current: action.point } : state;
    case "kbMove": {
      const base = state.kbCursor ?? action.origin;
      return { ...state, kbCursor: [base[0] + action.dx, base[1] + action.dy] };
    }
    case "kbPlace":
      return state.kbCursor
        ? { ...state, points: [...state.points, state.kbCursor], current: state.kbCursor }
        : state;
    case "reset":
      return EMPTY_GESTURE;
  }
}

/** Payload sent to engine mask ops. Param names mirror mask_ops.py exactly. */
export interface MaskGestureCommit {
  op: "brush" | "polygon" | "lasso" | "rectangle" | "ellipse";
  params: Record<string, unknown>;
}

export function brushCommit(points: Pt[], radius: number, erase: boolean): MaskGestureCommit {
  return { op: "brush", params: { points: points.map(roundPt), radius: clampBrushRadius(radius), erase } };
}

export function polygonCommit(points: Pt[], op: "polygon" | "lasso"): MaskGestureCommit | null {
  if (points.length < 3) return null;
  return { op, params: { points: points.map(roundPt) } };
}

export function rectangleCommit(p1: Pt, p2: Pt): MaskGestureCommit {
  return { op: "rectangle", params: { p1: roundPt(p1), p2: roundPt(p2) } };
}

export function ellipseCommit(p1: Pt, p2: Pt): MaskGestureCommit {
  const a = roundPt(p1);
  const b = roundPt(p2);
  const center: Pt = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const axes: Pt = [Math.abs(b[0] - a[0]) / 2, Math.abs(b[1] - a[1]) / 2];
  // engine ellipse: center=[x,y], axes=[rx,ry]
  return { op: "ellipse", params: { center: [Math.round(center[0]), Math.round(center[1])], axes: [Math.round(axes[0]), Math.round(axes[1])] } };
}

/** True when an event target is an editable field (shortcuts must not fire). */
export function isTypingTarget(target: unknown): boolean {
  if (!target || typeof target !== "object") return false;
  const t = target as { tagName?: string; isContentEditable?: boolean; getAttribute?: (n: string) => string | null };
  const tag = (t.tagName ?? "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (t.isContentEditable) return true;
  if (typeof t.getAttribute === "function" && t.getAttribute("role") === "textbox") return true;
  return false;
}

export interface KeyChord {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
}

export type ShortcutAction =
  | { type: "tool"; tool: ToolId }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "keepPreview" }
  | { type: "discardPreview" }
  | { type: "radius"; delta: number }
  | { type: "tempHand" }
  | { type: "none" };

/**
 * Map a key chord to an app shortcut. Returns {type:'none'} for anything
 * unmapped. Caller is responsible for the typing-target guard.
 */
export function shortcutFor(chord: KeyChord): ShortcutAction {
  const key = chord.key;
  const mod = chord.ctrlKey || chord.metaKey;
  if (mod && !chord.altKey) {
    const k = key.toLowerCase();
    if (k === "z") return chord.shiftKey ? { type: "redo" } : { type: "undo" };
    if (k === "y") return { type: "redo" };
    if (k === "enter") return { type: "keepPreview" };
    return { type: "none" };
  }
  if (chord.altKey) return { type: "none" };
  if (key === " ") return { type: "tempHand" };
  if (key === "[") return { type: "radius", delta: -2 };
  if (key === "]") return { type: "radius", delta: 2 };
  switch (key.toLowerCase()) {
    case "h": return { type: "tool", tool: "hand" };
    case "v": return { type: "tool", tool: "pick" };
    case "b": return { type: "tool", tool: "brush" };
    case "e": return { type: "tool", tool: "eraser" };
    case "p": return { type: "tool", tool: "polygon" };
    case "l": return { type: "tool", tool: "lasso" };
    case "r": return { type: "tool", tool: "rectangle" };
    case "o": return { type: "tool", tool: "ellipse" };
    default: return { type: "none" };
  }
}

export const SHORTCUT_HELP: [string, string][] = [
  ["H / V / B / E / P / L / R / O", "Hand, pick, brush, eraser, polygon, lasso, rectangle, ellipse"],
  ["Space (hold)", "Temporary hand / pan"],
  ["Ctrl+Z · Ctrl+Y / Ctrl+Shift+Z", "Undo · redo"],
  ["Ctrl+Enter", "Keep pending preview"],
  ["Esc", "Cancel gesture, or discard pending preview"],
  ["[ ]", "Brush radius − / +"],
  ["Arrows (canvas focused)", "Move keyboard cursor (±10 px with Shift)"],
  ["Enter (canvas focused)", "Polygon: add vertex / finish · Brush: stamp one dab"],
  ["Backspace (canvas focused)", "Polygon: remove last corner"],
];
