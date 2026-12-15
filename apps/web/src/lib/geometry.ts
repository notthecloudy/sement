// Pure geometry / tile math for the tiled canvas. No DOM, fully unit-testable.

export type Pt = [number, number];
export type BBox = [number, number, number, number]; // x0,y0,x1,y1 (x1/y1 exclusive)

export interface View {
  /** screen px = image px * zoom + offset */
  offsetX: number;
  offsetY: number;
  zoom: number;
}

export const MIN_ZOOM = 0.02;
export const MAX_ZOOM = 32;

export function clampZoom(z: number): number {
  if (!Number.isFinite(z) || z <= 0) return MIN_ZOOM;
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z));
}

export function screenToImage(x: number, y: number, v: View): Pt {
  return [(x - v.offsetX) / v.zoom, (y - v.offsetY) / v.zoom];
}

export function imageToScreen(x: number, y: number, v: View): Pt {
  return [x * v.zoom + v.offsetX, y * v.zoom + v.offsetY];
}

/** Zoom keeping the image point under the cursor fixed on screen. */
export function zoomAtCursor(v: View, cursorX: number, cursorY: number, factor: number): View {
  const zoom = clampZoom(v.zoom * factor);
  if (zoom === v.zoom) return v;
  const [ix, iy] = screenToImage(cursorX, cursorY, v);
  return { zoom, offsetX: cursorX - ix * zoom, offsetY: cursorY - iy * zoom };
}

export function fitView(imgW: number, imgH: number, vpW: number, vpH: number, pad = 24): View {
  if (imgW <= 0 || imgH <= 0 || vpW <= 0 || vpH <= 0) return { offsetX: 0, offsetY: 0, zoom: 1 };
  const zoom = clampZoom(Math.min((vpW - pad * 2) / imgW, (vpH - pad * 2) / imgH));
  return {
    zoom,
    offsetX: (vpW - imgW * zoom) / 2,
    offsetY: (vpH - imgH * zoom) / 2,
  };
}

/** Visible image-space rect for a CSS-pixel viewport. */
export function visibleImageRect(v: View, vpW: number, vpH: number): { x0: number; y0: number; x1: number; y1: number } {
  const [x0, y0] = screenToImage(0, 0, v);
  const [x1, y1] = screenToImage(vpW, vpH, v);
  return { x0, y0, x1, y1 };
}

/* ------------------------------------------------------------ pyramid/tile */

export interface PyramidLevel {
  level: number;
  width: number;
  height: number;
  /** level px per image px (1, 1/2, 1/4, ...) */
  scale: number;
}

export function pyramidLevels(imgW: number, imgH: number): PyramidLevel[] {
  const levels: PyramidLevel[] = [];
  let w = Math.max(1, Math.round(imgW));
  let h = Math.max(1, Math.round(imgH));
  let level = 0;
  for (;;) {
    levels.push({ level, width: w, height: h, scale: 1 / 2 ** level });
    if (w <= 1 && h <= 1) break;
    w = Math.max(1, Math.floor(w / 2));
    h = Math.max(1, Math.floor(h / 2));
    level += 1;
    if (level > 24) break;
  }
  return levels;
}

/** Deepest level whose resolution is still >= the display zoom (capped). */
export function levelForZoom(zoom: number, maxLevel: number): number {
  if (zoom >= 1) return 0;
  const lvl = Math.floor(-Math.log2(zoom));
  return Math.max(0, Math.min(maxLevel, lvl));
}

export interface TileRef {
  tx: number;
  ty: number;
  /** level-pixel rect */
  x: number;
  y: number;
  w: number;
  h: number;
  key: string;
}

export function tileCount(levelW: number, levelH: number, tile = 512): { cols: number; rows: number } {
  return { cols: Math.ceil(levelW / tile), rows: Math.ceil(levelH / tile) };
}

export function tileKey(level: number, tx: number, ty: number): string {
  return `${level}:${tx}:${ty}`;
}

/** Tiles of `level` intersecting the visible image rect (image coords). */
export function visibleTiles(
  level: PyramidLevel,
  view: View,
  vpW: number,
  vpH: number,
  tile = 512,
): TileRef[] {
  const vis = visibleImageRect(view, vpW, vpH);
  // image coords -> level coords
  const lx0 = vis.x0 * level.scale;
  const ly0 = vis.y0 * level.scale;
  const lx1 = vis.x1 * level.scale;
  const ly1 = vis.y1 * level.scale;
  const { cols, rows } = tileCount(level.width, level.height, tile);
  const tx0 = Math.max(0, Math.floor(lx0 / tile));
  const ty0 = Math.max(0, Math.floor(ly0 / tile));
  const tx1 = Math.min(cols - 1, Math.floor((lx1 - 1) / tile));
  const ty1 = Math.min(rows - 1, Math.floor((ly1 - 1) / tile));
  const out: TileRef[] = [];
  for (let ty = ty0; ty <= ty1; ty++) {
    for (let tx = tx0; tx <= tx1; tx++) {
      const x = tx * tile;
      const y = ty * tile;
      out.push({
        tx, ty, x, y,
        w: Math.min(tile, level.width - x),
        h: Math.min(tile, level.height - y),
        key: tileKey(level.level, tx, ty),
      });
    }
  }
  return out;
}

/** Small LRU cache (tile textures). `get` promotes; `set` evicts oldest. */
export class LruCache<V> {
  private map = new Map<string, V>();
  constructor(private capacity: number) {}
  get size(): number { return this.map.size; }
  has(key: string): boolean { return this.map.has(key); }
  get(key: string): V | undefined {
    const v = this.map.get(key);
    if (v !== undefined) {
      this.map.delete(key);
      this.map.set(key, v);
    }
    return v;
  }
  set(key: string, value: V): string[] {
    const evicted: string[] = [];
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    while (this.map.size > this.capacity) {
      const oldest = this.map.keys().next().value as string;
      this.map.delete(oldest);
      evicted.push(oldest);
    }
    return evicted;
  }
  delete(key: string): V | undefined {
    const v = this.map.get(key);
    this.map.delete(key);
    return v;
  }
  clear(): void { this.map.clear(); }
}

/* ------------------------------------------------------------------ boxes */

export function bboxArea(b: number[]): number {
  if (b.length !== 4) return 0;
  return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
}

export function bboxIntersection(a: number[], b: number[]): number {
  if (a.length !== 4 || b.length !== 4) return 0;
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  return w > 0 && h > 0 ? w * h : 0;
}

export function bboxIou(a: number[], b: number[]): number {
  const inter = bboxIntersection(a, b);
  const union = bboxArea(a) + bboxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

export function bboxContains(b: number[], x: number, y: number): boolean {
  return b.length === 4 && x >= b[0] && x < b[2] && y >= b[1] && y < b[3];
}

/** Pixel overlap between two same-shape grayscale masks (values >127 = fg). */
export function maskOverlapPixels(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return -1;
  let n = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] > 127 && b[i] > 127) n++;
  }
  return n;
}

/* ------------------------------------------------------------- left/right */

export type Side = "left" | "right";

export function labelSide(label: string | null | undefined): Side | null {
  if (!label) return null;
  const l = label.toLowerCase();
  const hasL = /(^|[\s_\-])left([\s_\-]|$)/.test(l);
  const hasR = /(^|[\s_\-])right([\s_\-]|$)/.test(l);
  if (hasL && !hasR) return "left";
  if (hasR && !hasL) return "right";
  return null;
}

export function labelBase(label: string): string {
  return label
    .toLowerCase()
    .replace(/(^|[\s_\-])left([\s_\-]|$)/, "$1$2")
    .replace(/(^|[\s_\-])right([\s_\-]|$)/, "$1$2")
    .replace(/[\s_\-]+/g, " ")
    .trim();
}

export function swapSideLabel(label: string): string {
  const side = labelSide(label);
  if (!side) return label;
  const other = side === "left" ? "right" : "left";
  // underscore/hyphen are word chars, so \b does not bound arm_right; match
  // the side token between start/separators instead.
  const re = new RegExp(`(^|[\\s_\\-])${side}([\\s_\\-]|$)`, "i");
  return label.replace(re, (_m, pre: string, post: string, offset: number, full: string) => {
    const matched = full.slice(offset + pre.length, offset + pre.length + side.length);
    const swapped = matched[0] === matched[0].toUpperCase() ? other[0].toUpperCase() + other.slice(1) : other;
    return `${pre}${swapped}${post}`;
  });
}

export interface LabelledItem {
  id: string;
  label: string | null;
  bbox: number[];
}

export interface LeftRightPair {
  base: string;
  left: LabelledItem;
  right: LabelledItem;
  bboxIou: number;
  bboxOverlap: number;
}

/** Pairs of left/right labelled items sharing a base label. */
export function findLeftRightPairs(items: LabelledItem[]): LeftRightPair[] {
  const byBase = new Map<string, { left?: LabelledItem; right?: LabelledItem }>();
  for (const it of items) {
    const side = labelSide(it.label);
    if (!side || !it.label) continue;
    const base = labelBase(it.label);
    const slot = byBase.get(base) ?? {};
    if (!slot[side]) slot[side] = it;
    byBase.set(base, slot);
  }
  const pairs: LeftRightPair[] = [];
  for (const [base, slot] of byBase) {
    if (slot.left && slot.right) {
      pairs.push({
        base,
        left: slot.left,
        right: slot.right,
        bboxIou: bboxIou(slot.left.bbox, slot.right.bbox),
        bboxOverlap: bboxIntersection(slot.left.bbox, slot.right.bbox),
      });
    }
  }
  return pairs;
}

/* -------------------------------------------------------------------- misc */

export function isValidHex(hex: string): boolean {
  return /^#?[0-9a-fA-F]{6}$/.test(hex.trim());
}

export function normalizeHex(hex: string): string {
  const h = hex.trim().replace(/^#/, "").toLowerCase();
  return `#${h}`;
}

export function hexToRgb(hex: string): [number, number, number] | null {
  if (!isValidHex(hex)) return null;
  const h = normalizeHex(hex).slice(1);
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** Round a point to integer image pixels (engine mask ops round too). */
export function roundPt(p: Pt): Pt {
  return [Math.round(p[0]), Math.round(p[1])];
}

export function dedupePoints(pts: Pt[]): Pt[] {
  const out: Pt[] = [];
  for (const p of pts) {
    const last = out[out.length - 1];
    if (!last || last[0] !== p[0] || last[1] !== p[1]) out.push(p);
  }
  return out;
}
