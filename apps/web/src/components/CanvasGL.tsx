// WebGL2 tiled canvas: 512px tiles, client-side pyramid (levels generated
// from the full image via canvas downscales), tile-texture LRU, DPR-aware,
// pan/zoom-to-cursor, mask overlays (solid accepted / dashed proposal /
// expanded affected / uncertainty) composited in one shader pass, optional
// pixel-art grid. If WebGL2 is unavailable this renders an explicit error
// state — there is intentionally no Canvas2D fallback claiming equivalence.

import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import {
  LruCache,
  clampZoom,
  dedupePoints,
  fitView,
  imageToScreen,
  levelForZoom,
  pyramidLevels,
  screenToImage,
  tileKey,
  visibleTiles,
  zoomAtCursor,
  type Pt,
  type View,
} from "../lib/geometry";
import {
  brushCommit,
  ellipseCommit,
  gestureReducer,
  polygonCommit,
  rectangleCommit,
  EMPTY_GESTURE,
  type GestureState,
  type MaskGestureCommit,
  type ToolId,
} from "../lib/tools";

export type OverlayKind = "accepted" | "proposal" | "affected" | "uncertainty";

export interface CanvasOverlay {
  id: string;
  url: string;
  kind: OverlayKind;
}

export interface BBoxOutline {
  bbox: number[];
  kind: OverlayKind;
  label: string;
}

export interface CanvasHandle {
  fit: () => void;
  cancelGesture: () => void;
}

interface Props {
  imageUrl: string | null;
  compareImageUrl: string | null;
  compareOn: boolean;
  imageWidth: number;
  imageHeight: number;
  kind: string;
  tool: ToolId;
  tempHand: boolean;
  brushRadius: number;
  overlays: CanvasOverlay[];
  bboxOutlines: BBoxOutline[];
  onGestureCommit: (c: MaskGestureCommit) => void;
  onPick: (pt: Pt) => void;
  onCursor: (pt: Pt | null) => void;
  onZoom: (zoom: number) => void;
  onGestureActive: (active: boolean) => void;
  onOverlayFail: (id: string) => void;
}

const TILE = 512;
const TILE_CACHE_CAP = 48;
const VERT = `#version 300 es
layout(location=0) in vec2 aCorner;
uniform vec2 uClipOrigin;
uniform vec2 uClipSize;
uniform vec2 uTileImgOrigin;
uniform vec2 uTileImgSize;
out vec2 vLocal;
out vec2 vImg;
void main(){
  vLocal = aCorner;
  vImg = uTileImgOrigin + aCorner * uTileImgSize;
  gl_Position = vec4(uClipOrigin + aCorner * uClipSize, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vLocal;
in vec2 vImg;
out vec4 fragColor;
uniform sampler2D uTile;
uniform vec2 uTilePx;
uniform vec2 uImageSize;
uniform float uGrid;
uniform sampler2D uMask0; uniform int uHas0; uniform vec3 uTint0; uniform float uFillA0; uniform int uDash0; uniform vec2 uMaskSize0;
uniform sampler2D uMask1; uniform int uHas1; uniform vec3 uTint1; uniform float uFillA1; uniform int uDash1; uniform vec2 uMaskSize1;
uniform sampler2D uMask2; uniform int uHas2; uniform vec3 uTint2; uniform float uFillA2; uniform int uDash2; uniform vec2 uMaskSize2;
uniform sampler2D uMask3; uniform int uHas3; uniform vec3 uTint3; uniform float uFillA3; uniform int uDash3; uniform vec2 uMaskSize3;

float maskEdge(sampler2D tex, vec2 uv, vec2 texel){
  float c = texture(tex, uv).r;
  float e = 0.0;
  e = max(e, abs(c - texture(tex, uv + vec2(texel.x, 0.0)).r));
  e = max(e, abs(c - texture(tex, uv - vec2(texel.x, 0.0)).r));
  e = max(e, abs(c - texture(tex, uv + vec2(0.0, texel.y)).r));
  e = max(e, abs(c - texture(tex, uv - vec2(0.0, texel.y)).r));
  return e;
}

vec3 applyMask(vec3 col, sampler2D tex, int has, vec3 tint, float fillA, int dash, vec2 msize){
  if (has == 0) return col;
  // vImg.y grows downward from image top; texture v=0 is the uploaded
  // image's first row, so flip Y when sampling full-image mask textures.
  vec2 uv = vec2(vImg.x / uImageSize.x, 1.0 - vImg.y / uImageSize.y);
  float m = texture(tex, uv).r;
  if (m > 0.5 && fillA > 0.001) col = mix(col, tint, fillA);
  float e = maskEdge(tex, uv, 1.0 / msize);
  if (e > 0.25) {
    float on = 1.0;
    if (dash == 1) on = step(fract((gl_FragCoord.x + gl_FragCoord.y) / 16.0), 0.62);
    col = mix(col, tint, on * 0.95);
  }
  return col;
}

void main(){
  // vLocal spans the (possibly partial) tile with y=0 at its top (image
  // coords grow downward); texture v=0 is the first uploaded row, so flip.
  vec3 col = texture(uTile, vec2(vLocal.x, 1.0 - vLocal.y)).rgb;
  col = applyMask(col, uMask0, uHas0, uTint0, uFillA0, uDash0, uMaskSize0);
  col = applyMask(col, uMask1, uHas1, uTint1, uFillA1, uDash1, uMaskSize1);
  col = applyMask(col, uMask2, uHas2, uTint2, uFillA2, uDash2, uMaskSize2);
  col = applyMask(col, uMask3, uHas3, uTint3, uFillA3, uDash3, uMaskSize3);
  if (uGrid > 0.5) {
    vec2 g = abs(fract(vImg) - 0.5);
    vec2 fw = fwidth(vImg);
    vec2 line = smoothstep(vec2(0.5) - fw * 1.5, vec2(0.5), g);
    float l = max(line.x, line.y);
    col = mix(col, vec3(0.05), l * 0.35);
  }
  fragColor = vec4(col, 1.0);
}`;

const SLOT_TINT: Record<OverlayKind, { tint: [number, number, number]; fillA: number; dash: number }> = {
  accepted: { tint: [0.3, 0.76, 0.54], fillA: 0.32, dash: 0 },
  proposal: { tint: [0.42, 0.7, 0.96], fillA: 0.16, dash: 1 },
  affected: { tint: [1.0, 0.7, 0.14], fillA: 0.3, dash: 0 },
  uncertainty: { tint: [1.0, 0.45, 0.82], fillA: 0.0, dash: 0 },
};
const SLOT_OF: Record<OverlayKind, number> = { accepted: 0, proposal: 1, affected: 2, uncertainty: 3 };

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`failed to load image ${url}`));
    img.src = url;
  });
}

async function loadBitmap(url: string): Promise<ImageBitmap> {
  const img = await loadImage(url);
  return createImageBitmap(img);
}

interface LevelSource { width: number; height: number; src: CanvasImageSource }

const CanvasGL = forwardRef<CanvasHandle, Props>(function CanvasGL(props, ref) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const [glError, setGlError] = useState<string | null>(null);

  const propsRef = useRef(props);
  propsRef.current = props;

  const glRef = useRef<WebGL2RenderingContext | null>(null);
  const progRef = useRef<WebGLProgram | null>(null);
  const viewRef = useRef<View>({ offsetX: 0, offsetY: 0, zoom: 1 });
  const gestureRef = useRef<GestureState>(EMPTY_GESTURE);
  const panningRef = useRef<{ sx: number; sy: number; view: View } | null>(null);
  const hoverRef = useRef<Pt | null>(null); // image coords
  const rafRef = useRef<number>(0);
  const tileCache = useRef(new LruCache<WebGLTexture>(TILE_CACHE_CAP));
  const tileTexKeys = useRef(new Map<WebGLTexture, string>());
  // url -> {bitmap, levels}
  const bitmapsRef = useRef(new Map<string, { bitmap: ImageBitmap; levels: Map<number, LevelSource> }>());
  const maskTexRef = useRef(new Map<string, { tex: WebGLTexture; w: number; h: number }>());
  const failedRef = useRef(new Set<string>());
  const fittedRef = useRef<string | null>(null);

  const activeUrl = props.compareOn && props.compareImageUrl ? props.compareImageUrl : props.imageUrl;

  /* ---------------------------------------------------------- GL setup */
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: false, antialias: false });
    if (!gl) {
      setGlError("WebGL2 is unavailable in this browser/webview. The tiled canvas cannot run here — there is no equivalent Canvas2D fallback, so editing is disabled rather than silently degraded.");
      return;
    }
    glRef.current = gl;
    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error(`shader compile failed: ${gl.getShaderInfoLog(sh)}`);
      }
      return sh;
    };
    try {
      const prog = gl.createProgram()!;
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error(`program link failed: ${gl.getProgramInfoLog(prog)}`);
      }
      progRef.current = prog;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      // unit quad: two triangles as triangle fan via TRIANGLE_STRIP corners
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    } catch (err) {
      setGlError(`WebGL2 setup failed: ${String(err)}`);
      return;
    }
    scheduleRender();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ------------------------------------------------------- render loop */
  const scheduleRender = () => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      render();
    });
  };

  const ensureLevel = (url: string, bitmap: ImageBitmap, level: number, imgW: number, imgH: number): LevelSource | null => {
    let entry = bitmapsRef.current.get(url);
    if (!entry) {
      entry = { bitmap, levels: new Map() };
      bitmapsRef.current.set(url, entry);
    }
    const hit = entry.levels.get(level);
    if (hit) return hit;
    const lv = pyramidLevels(imgW, imgH).find((l) => l.level === level);
    if (!lv) return null;
    let src: CanvasImageSource;
    if (level === 0) {
      src = bitmap;
    } else {
      const c = document.createElement("canvas");
      c.width = lv.width;
      c.height = lv.height;
      const ctx = c.getContext("2d")!;
      // shortcut: successive halving keeps quality sane and is cheap
      ctx.imageSmoothingEnabled = propsRef.current.kind !== "pixel_art";
      ctx.drawImage(bitmap, 0, 0, lv.width, lv.height);
      src = c;
    }
    const ls: LevelSource = { width: lv.width, height: lv.height, src };
    entry.levels.set(level, ls);
    return ls;
  };

  const ensureTileTexture = (gl: WebGL2RenderingContext, url: string, level: number, tx: number, ty: number, ls: LevelSource): WebGLTexture | null => {
    const key = `${url}|${tileKey(level, tx, ty)}`;
    const hit = tileCache.current.get(key);
    if (hit) return hit;
    const x = tx * TILE;
    const y = ty * TILE;
    const w = Math.min(TILE, ls.width - x);
    const h = Math.min(TILE, ls.height - y);
    if (w <= 0 || h <= 0) return null;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(ls.src, x, y, w, h, 0, 0, w, h);
    const tex = gl.createTexture();
    if (!tex) return null;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const pixelArt = propsRef.current.kind === "pixel_art";
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, pixelArt ? gl.NEAREST : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, pixelArt ? gl.NEAREST : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    tileTexKeys.current.set(tex, key);
    const evicted = tileCache.current.set(key, tex);
    for (const k of evicted) {
      for (const [t, kk] of tileTexKeys.current) {
        if (kk === k) { gl.deleteTexture(t); tileTexKeys.current.delete(t); }
      }
    }
    return tex;
  };

  const render = () => {
    const gl = glRef.current;
    const prog = progRef.current;
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!gl || !prog || !canvas || !wrap) return;
    const p = propsRef.current;
    const cssW = wrap.clientWidth;
    const cssH = wrap.clientHeight;
    if (cssW === 0 || cssH === 0) return;
    const dpr = Math.min(4, window.devicePixelRatio || 1);
    const bw = Math.round(cssW * dpr);
    const bh = Math.round(cssH * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    const ov = overlayRef.current;
    if (ov && (ov.width !== bw || ov.height !== bh)) {
      ov.width = bw;
      ov.height = bh;
    }
    gl.viewport(0, 0, bw, bh);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const url = p.compareOn && p.compareImageUrl ? p.compareImageUrl : p.imageUrl;
    const entry = url ? bitmapsRef.current.get(url) : undefined;
    if (!url || !entry || p.imageWidth <= 0) {
      drawOverlay();
      return;
    }
    const view = viewRef.current;
    const levels = pyramidLevels(p.imageWidth, p.imageHeight);
    const level = levelForZoom(view.zoom, levels.length - 1);
    const ls = ensureLevel(url, entry.bitmap, level, p.imageWidth, p.imageHeight);
    if (!ls) return;
    const tiles = visibleTiles(levels[level], view, cssW, cssH, TILE);

    gl.useProgram(prog);
    const U = (n: string) => gl.getUniformLocation(prog, n);
    gl.uniform2f(U("uImageSize"), p.imageWidth, p.imageHeight);
    gl.uniform2f(U("uTilePx"), TILE, TILE);
    gl.uniform1f(U("uGrid"), p.kind === "pixel_art" && view.zoom >= 2 ? 1 : 0);
    gl.uniform1i(U("uTile"), 0);
    // mask slots
    for (let s = 0; s < 4; s++) {
      gl.uniform1i(U(`uHas${s}`), 0);
      gl.uniform1i(U(`uMask${s}`), 1 + s);
      gl.uniform2f(U(`uMaskSize${s}`), 1, 1);
      gl.uniform3f(U(`uTint${s}`), 1, 1, 1);
      gl.uniform1f(U(`uFillA${s}`), 0);
      gl.uniform1i(U(`uDash${s}`), 0);
    }
    for (const ovItem of p.overlays) {
      const slot = SLOT_OF[ovItem.kind];
      const mt = maskTexRef.current.get(ovItem.id);
      if (!mt) continue;
      gl.activeTexture(gl.TEXTURE0 + 1 + slot);
      gl.bindTexture(gl.TEXTURE_2D, mt.tex);
      gl.uniform1i(U(`uHas${slot}`), 1);
      gl.uniform2f(U(`uMaskSize${slot}`), mt.w, mt.h);
      const t = SLOT_TINT[ovItem.kind];
      gl.uniform3f(U(`uTint${slot}`), t.tint[0], t.tint[1], t.tint[2]);
      gl.uniform1f(U(`uFillA${slot}`), t.fillA);
      gl.uniform1i(U(`uDash${slot}`), t.dash);
    }
    gl.activeTexture(gl.TEXTURE0);

    for (const tile of tiles) {
      const tex = ensureTileTexture(gl, url, level, tile.tx, tile.ty, ls);
      if (!tex) continue;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      const scale = levels[level].scale;
      const imgX0 = tile.x / scale;
      const imgY0 = tile.y / scale;
      const imgX1 = (tile.x + tile.w) / scale;
      const imgY1 = (tile.y + tile.h) / scale;
      const [sx0, sy0] = imageToScreen(imgX0, imgY0, view);
      const [sx1, sy1] = imageToScreen(imgX1, imgY1, view);
      const clipX0 = (sx0 / cssW) * 2 - 1;
      const clipY0 = 1 - (sy0 / cssH) * 2;
      const clipX1 = (sx1 / cssW) * 2 - 1;
      const clipY1 = 1 - (sy1 / cssH) * 2;
      gl.uniform2f(U("uClipOrigin"), clipX0, clipY1);
      gl.uniform2f(U("uClipSize"), clipX1 - clipX0, clipY0 - clipY1);
      gl.uniform2f(U("uTileImgOrigin"), imgX0, imgY0);
      gl.uniform2f(U("uTileImgSize"), imgX1 - imgX0, imgY1 - imgY0);
      gl.uniform2f(U("uTilePx"), tile.w, tile.h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    drawOverlay();
  };

  /* --------------------------------------------------------- 2D overlay */
  const drawOverlay = () => {
    const ov = overlayRef.current;
    const wrap = wrapRef.current;
    if (!ov || !wrap) return;
    const ctx = ov.getContext("2d");
    if (!ctx) return;
    const p = propsRef.current;
    const dpr = Math.min(4, window.devicePixelRatio || 1);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, wrap.clientWidth, wrap.clientHeight);
    const view = viewRef.current;
    const toScreen = (x: number, y: number): Pt => imageToScreen(x, y, view);

    // bbox outlines (fallback when a mask texture is unavailable)
    for (const b of p.bboxOutlines) {
      if (b.bbox.length !== 4) continue;
      const [x0, y0] = toScreen(b.bbox[0], b.bbox[1]);
      const [x1, y1] = toScreen(b.bbox[2], b.bbox[3]);
      ctx.save();
      ctx.strokeStyle = b.kind === "proposal" ? "#6cb2f5" : b.kind === "affected" ? "#ffb224" : b.kind === "uncertainty" ? "#ff71ce" : "#4cc38a";
      ctx.lineWidth = 2;
      if (b.kind === "proposal") ctx.setLineDash([8, 6]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();
      ctx.fillStyle = "#eef0f4";
      ctx.font = "11px IBM Plex Mono, monospace";
      ctx.fillText(`${b.label} bbox (mask unavailable)`, x0 + 4, Math.max(12, y0 - 4));
    }

    const g = gestureRef.current;
    const inImg = (x: number, y: number) => x >= 0 && y >= 0 && x < p.imageWidth && y < p.imageHeight;
    ctx.save();
    if (p.tool === "brush" || p.tool === "eraser" || p.tool === "lasso") {
      ctx.strokeStyle = p.tool === "eraser" ? "#ff6369" : "#ffb224";
      ctx.fillStyle = p.tool === "eraser" ? "rgba(255,99,105,.5)" : "rgba(255,178,36,.55)";
      ctx.lineWidth = Math.max(1, p.brushRadius * 2 * view.zoom);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      if (g.points.length > 1) {
        ctx.beginPath();
        g.points.forEach((pt, i) => {
          const [sx, sy] = toScreen(pt[0], pt[1]);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }
      for (const pt of g.points) {
        const [sx, sy] = toScreen(pt[0], pt[1]);
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(0.5, p.brushRadius * view.zoom), 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (p.tool === "polygon" && g.points.length) {
      ctx.strokeStyle = "#ffb224";
      ctx.fillStyle = "rgba(255,178,36,.25)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      g.points.forEach((pt, i) => {
        const [sx, sy] = toScreen(pt[0], pt[1]);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      if (g.current) {
        const [sx, sy] = toScreen(g.current[0], g.current[1]);
        ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.fillStyle = "#ffb224";
      for (const pt of g.points) {
        const [sx, sy] = toScreen(pt[0], pt[1]);
        ctx.fillRect(sx - 3, sy - 3, 6, 6);
      }
    } else if ((p.tool === "rectangle" || p.tool === "ellipse") && g.start && g.current) {
      const [x0, y0] = toScreen(Math.min(g.start[0], g.current[0]), Math.min(g.start[1], g.current[1]));
      const [x1, y1] = toScreen(Math.max(g.start[0], g.current[0]), Math.max(g.start[1], g.current[1]));
      ctx.strokeStyle = "#ffb224";
      ctx.fillStyle = "rgba(255,178,36,.25)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (p.tool === "rectangle") ctx.rect(x0, y0, x1 - x0, y1 - y0);
      else ctx.ellipse((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0) / 2, Math.abs(y1 - y0) / 2, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    // brush cursor at hover
    if ((p.tool === "brush" || p.tool === "eraser") && hoverRef.current && inImg(hoverRef.current[0], hoverRef.current[1])) {
      const [sx, sy] = toScreen(hoverRef.current[0], hoverRef.current[1]);
      ctx.strokeStyle = "#eef0f4";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(1, p.brushRadius * view.zoom), 0, Math.PI * 2);
      ctx.stroke();
    }
    // keyboard cursor
    if (g.kbCursor) {
      const [sx, sy] = toScreen(g.kbCursor[0], g.kbCursor[1]);
      ctx.strokeStyle = "#6cb2f5";
      ctx.lineWidth = 1.5;
      const r = 7;
      ctx.beginPath();
      ctx.moveTo(sx - r, sy); ctx.lineTo(sx + r, sy);
      ctx.moveTo(sx, sy - r); ctx.lineTo(sx, sy + r);
      ctx.stroke();
      ctx.fillStyle = "#6cb2f5";
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }
    ctx.restore();
  };

  /* ----------------------------------------------------------- loading */
  useEffect(() => {
    if (!activeUrl) return;
    let cancelled = false;
    (async () => {
      try {
        if (!bitmapsRef.current.has(activeUrl)) {
          const bm = await loadBitmap(activeUrl);
          if (cancelled) { bm.close?.(); return; }
          bitmapsRef.current.set(activeUrl, { bitmap: bm, levels: new Map() });
        }
        if (cancelled) return;
        const p0 = propsRef.current;
        // Fit once per distinct image file (ignore cache-bust query), so
        // post-commit refreshes do not reset pan/zoom.
        const fitKey = (p0.imageUrl ?? activeUrl).split("?")[0];
        if (fittedRef.current !== fitKey) {
          const wrap = wrapRef.current;
          const p = propsRef.current;
          if (wrap && p.imageWidth > 0 && p.imageHeight > 0) {
            fittedRef.current = fitKey;
            viewRef.current = fitView(p.imageWidth, p.imageHeight, wrap.clientWidth, wrap.clientHeight);
            p.onZoom(viewRef.current.zoom);
          }
        }
        scheduleRender();
      } catch {
        if (!cancelled) setGlError(`Failed to load canvas image from ${activeUrl}. Check the bridge /file route and retry.`);
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeUrl, props.imageWidth, props.imageHeight]);

  // mask textures
  useEffect(() => {
    const gl = glRef.current;
    const wanted = new Map(props.overlays.map((o) => [o.id, o]));
    for (const [id, mt] of [...maskTexRef.current]) {
      if (!wanted.has(id)) {
        gl?.deleteTexture(mt.tex);
        maskTexRef.current.delete(id);
      }
    }
    let cancelled = false;
    for (const o of props.overlays) {
      if (maskTexRef.current.has(o.id) || failedRef.current.has(o.id)) continue;
      (async () => {
        try {
          const img = await loadImage(o.url);
          if (cancelled || !gl) return;
          if (img.naturalWidth === 0 || img.naturalWidth > 8192 || img.naturalHeight > 8192) {
            failedRef.current.add(o.id);
            propsRef.current.onOverlayFail(o.id);
            return;
          }
          const tex = gl.createTexture();
          if (!tex) return;
          gl.bindTexture(gl.TEXTURE_2D, tex);
          const pixelArt = propsRef.current.kind === "pixel_art";
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, pixelArt ? gl.NEAREST : gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, pixelArt ? gl.NEAREST : gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
          maskTexRef.current.set(o.id, { tex, w: img.naturalWidth, h: img.naturalHeight });
          scheduleRender();
        } catch {
          if (cancelled) return;
          failedRef.current.add(o.id);
          propsRef.current.onOverlayFail(o.id);
          scheduleRender();
        }
      })();
    }
    scheduleRender();
    drawOverlay();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.overlays]);

  // redraw on tool/radius/bbox changes; refit guard reset on image change
  useEffect(() => { scheduleRender(); }, [props.tool, props.brushRadius, props.bboxOutlines, props.compareOn, props.kind]);

  useImperativeHandle(ref, () => ({
    fit() {
      const wrap = wrapRef.current;
      const p = propsRef.current;
      if (!wrap || p.imageWidth <= 0) return;
      viewRef.current = fitView(p.imageWidth, p.imageHeight, wrap.clientWidth, wrap.clientHeight);
      p.onZoom(viewRef.current.zoom);
      scheduleRender();
    },
    cancelGesture() {
      gestureRef.current = EMPTY_GESTURE;
      propsRef.current.onGestureActive(false);
      scheduleRender();
    },
  }));

  /* ------------------------------------------------------------ events */
  const localPt = (e: React.PointerEvent | PointerEvent): Pt => {
    const rect = wrapRef.current!.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };
  const toImage = (e: React.PointerEvent | PointerEvent): Pt => {
    const [sx, sy] = localPt(e);
    return screenToImage(sx, sy, viewRef.current);
  };

  const setGesture = (g: GestureState) => {
    gestureRef.current = g;
    scheduleRender();
  };

  const onPointerDown = (e: React.PointerEvent) => {
    const p = propsRef.current;
    if (!p.imageUrl) return;
    wrapRef.current?.focus();
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    const pt = toImage(e);
    hoverRef.current = pt;
    if (p.tempHand || p.tool === "hand" || e.button === 1) {
      panningRef.current = { sx: e.clientX, sy: e.clientY, view: { ...viewRef.current } };
      return;
    }
    if (e.button !== 0) return;
    switch (p.tool) {
      case "pick":
        p.onPick(pt);
        break;
      case "brush":
      case "eraser":
      case "lasso":
        setGesture(gestureReducer(gestureRef.current, { type: "beginFreehand", point: pt }));
        p.onGestureActive(true);
        break;
      case "polygon":
        setGesture(gestureReducer(gestureRef.current, { type: "addVertex", point: pt }));
        p.onGestureActive(true);
        break;
      case "rectangle":
      case "ellipse":
        setGesture(gestureReducer(gestureRef.current, { type: "counterBegin", point: pt }));
        p.onGestureActive(true);
        break;
    }
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const p = propsRef.current;
    const pt = toImage(e);
    hoverRef.current = pt;
    if (p.imageUrl) p.onCursor([Math.floor(pt[0]), Math.floor(pt[1])]);
    if (panningRef.current) {
      const dx = e.clientX - panningRef.current.sx;
      const dy = e.clientY - panningRef.current.sy;
      viewRef.current = {
        ...panningRef.current.view,
        offsetX: panningRef.current.view.offsetX + dx,
        offsetY: panningRef.current.view.offsetY + dy,
      };
      scheduleRender();
      return;
    }
    const g = gestureRef.current;
    if (g.points.length || g.start) {
      if (p.tool === "brush" || p.tool === "eraser" || p.tool === "lasso") {
        setGesture(gestureReducer(g, { type: "extendFreehand", point: pt }));
      } else if (p.tool === "polygon") {
        gestureRef.current = { ...g, current: pt };
        scheduleRender();
      } else if (p.tool === "rectangle" || p.tool === "ellipse") {
        setGesture(gestureReducer(g, { type: "counterMove", point: pt }));
      }
    } else {
      scheduleRender();
    }
  };

  const onPointerUp = (e: React.PointerEvent) => {
    const p = propsRef.current;
    panningRef.current = null;
    if (e.button !== 0) return;
    const g = gestureRef.current;
    const finish = () => {
      gestureRef.current = EMPTY_GESTURE;
      p.onGestureActive(false);
      scheduleRender();
    };
    if (p.tool === "brush" || p.tool === "eraser") {
      const pts = dedupePoints(g.points);
      if (pts.length >= 1) p.onGestureCommit(brushCommit(pts, p.brushRadius, p.tool === "eraser"));
      finish();
    } else if (p.tool === "lasso") {
      const c = polygonCommit(dedupePoints(g.points), "lasso");
      if (c) p.onGestureCommit(c);
      finish();
    } else if (p.tool === "rectangle" && g.start && g.current) {
      if (Math.abs(g.current[0] - g.start[0]) >= 1 && Math.abs(g.current[1] - g.start[1]) >= 1) {
        p.onGestureCommit(rectangleCommit(g.start, g.current));
      }
      finish();
    } else if (p.tool === "ellipse" && g.start && g.current) {
      if (Math.abs(g.current[0] - g.start[0]) >= 1 && Math.abs(g.current[1] - g.start[1]) >= 1) {
        p.onGestureCommit(ellipseCommit(g.start, g.current));
      }
      finish();
    }
  };

  const finishPolygon = () => {
    const p = propsRef.current;
    const c = polygonCommit(dedupePoints(gestureRef.current.points), "polygon");
    gestureRef.current = EMPTY_GESTURE;
    p.onGestureActive(false);
    if (c) p.onGestureCommit(c);
    scheduleRender();
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    const p = propsRef.current;
    const g = gestureRef.current;
    const step = e.shiftKey ? 10 : 1;
    const arrows: Record<string, Pt> = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    };
    if (arrows[e.key]) {
      e.preventDefault();
      e.stopPropagation();
      const origin: Pt = g.kbCursor ?? hoverRef.current ?? [p.imageWidth / 2, p.imageHeight / 2];
      const next = gestureReducer(g, { type: "kbMove", dx: arrows[e.key][0], dy: arrows[e.key][1], origin });
      gestureRef.current = next;
      if (next.kbCursor) p.onCursor([Math.round(next.kbCursor[0]), Math.round(next.kbCursor[1])]);
      p.onGestureActive(true);
      scheduleRender();
      return;
    }
    if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      e.stopPropagation();
      if (p.tool === "polygon") {
        const cur = g.kbCursor;
        const last = g.points[g.points.length - 1];
        const sameAsLast = cur && last && Math.round(cur[0]) === Math.round(last[0]) && Math.round(cur[1]) === Math.round(last[1]);
        if (sameAsLast && g.points.length >= 3) {
          finishPolygon();
        } else if (cur) {
          gestureRef.current = gestureReducer(g, { type: "kbPlace" });
          p.onGestureActive(true);
          scheduleRender();
        }
      } else if ((p.tool === "brush" || p.tool === "eraser") && g.kbCursor) {
        p.onGestureCommit(brushCommit([g.kbCursor], p.brushRadius, p.tool === "eraser"));
      }
      return;
    }
    if (e.key === "Backspace" && p.tool === "polygon") {
      e.preventDefault();
      e.stopPropagation();
      gestureRef.current = gestureReducer(g, { type: "popVertex" });
      if (!gestureRef.current.points.length) p.onGestureActive(false);
      scheduleRender();
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      gestureRef.current = EMPTY_GESTURE;
      p.onGestureActive(false);
      scheduleRender();
    }
  };

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const onWheel = (e: WheelEvent) => {
      const p = propsRef.current;
      if (!p.imageUrl) return;
      e.preventDefault();
      const rect = wrap.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const factor = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
      viewRef.current = zoomAtCursor(viewRef.current, cx, cy, factor);
      p.onZoom(viewRef.current.zoom);
      scheduleRender();
    };
    wrap.addEventListener("wheel", onWheel, { passive: false });
    const ro = new ResizeObserver(() => scheduleRender());
    ro.observe(wrap);
    return () => {
      wrap.removeEventListener("wheel", onWheel);
      ro.disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const cursor = props.tempHand || props.tool === "hand" ? "grab" : props.tool === "pick" ? "pointer" : "crosshair";
  const checker = {
    backgroundImage:
      "repeating-conic-gradient(#23262d 0% 25%, #17191e 0% 50%)",
    backgroundSize: "24px 24px",
  } as const;

  if (glError) {
    return (
      <div className="flex h-full items-center justify-center p-6" style={checker} role="alert">
        <div className="max-w-md rounded-lg border border-[#ff6369] bg-[#16191f] p-5">
          <p className="font-display text-base font-semibold text-[#ff6369]">Canvas unavailable — WebGL2 required</p>
          <p className="mt-2 text-sm leading-relaxed text-[#c3c9d4]">{glError}</p>
        </div>
      </div>
    );
  }

  return (
    <div
      ref={wrapRef}
      tabIndex={0}
      role="application"
      aria-label={`Image canvas. Tool ${props.tool}. Arrow keys move the keyboard cursor when focused.`}
      className="relative h-full w-full overflow-hidden focus:outline-none"
      style={{ ...checker, cursor }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerLeave={() => { hoverRef.current = null; props.onCursor(null); scheduleRender(); }}
      onKeyDown={onKeyDown}
      onDoubleClick={() => { if (propsRef.current.tool === "polygon") finishPolygon(); }}
    >
      <canvas ref={canvasRef} className="gl-surface absolute inset-0 h-full w-full" />
      <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />
      {!props.imageUrl && (
        <div className="absolute inset-0 flex items-center justify-center">
          <p className="rounded-md bg-[#16191f]/90 px-4 py-2 text-sm text-[#c3c9d4]">No image loaded</p>
        </div>
      )}
      {props.kind === "pixel_art" && props.imageUrl && (
        <p className="absolute left-3 top-3 rounded border border-[#2a2f39] bg-[#16191f]/95 px-2 py-1 font-mono2 text-[11px] uppercase tracking-wide text-[#ffb224]">
          Pixel-art mode · nearest-neighbour{/* grid note rendered when zoom >= 2 in status bar */}
        </p>
      )}
    </div>
  );
});

export default CanvasGL;
export { clampZoom };
