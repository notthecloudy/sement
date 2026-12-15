import { describe, expect, it } from "vitest";
import {
  LruCache,
  bboxIou,
  clampZoom,
  dedupePoints,
  findLeftRightPairs,
  fitView as fit,
  levelForZoom,
  maskOverlapPixels,
  pyramidLevels,
  screenToImage,
  swapSideLabel,
  tileCount,
  visibleTiles,
  zoomAtCursor,
} from "./geometry";

describe("view transforms", () => {
  it("round-trips screen<->image", () => {
    const v = { offsetX: 10, offsetY: -5, zoom: 2.5 };
    const [ix, iy] = screenToImage(110, 45, v);
    expect(ix).toBeCloseTo(40);
    expect(iy).toBeCloseTo(20);
  });
  it("zoomAtCursor keeps cursor image point fixed", () => {
    const v = { offsetX: 0, offsetY: 0, zoom: 1 };
    const z = zoomAtCursor(v, 100, 50, 2);
    expect(z.zoom).toBe(2);
    const [ix, iy] = screenToImage(100, 50, z);
    expect(ix).toBeCloseTo(100);
    expect(iy).toBeCloseTo(50);
  });
  it("clampZoom bounds", () => {
    expect(clampZoom(0)).toBe(0.02);
    expect(clampZoom(1e9)).toBe(32);
    expect(clampZoom(Number.NaN)).toBe(0.02);
  });
  it("fitView centres a wide image", () => {
    const v = fit(400, 100, 440, 140, 20);
    expect(v.zoom).toBeCloseTo(1);
    expect(v.offsetX).toBeCloseTo(20);
    expect(v.offsetY).toBeCloseTo(20);
  });
});

describe("pyramid + tiles", () => {
  it("pyramid halves until 1x1", () => {
    const lv = pyramidLevels(513, 257);
    expect(lv[0]).toMatchObject({ width: 513, height: 257, scale: 1 });
    expect(lv[lv.length - 1]).toMatchObject({ width: 1, height: 1 });
    expect(lv[1].scale).toBe(0.5);
  });
  it("levelForZoom picks deepest sufficient level", () => {
    expect(levelForZoom(4, 5)).toBe(0);
    expect(levelForZoom(0.5, 5)).toBe(1);
    expect(levelForZoom(0.1, 5)).toBe(3);
    expect(levelForZoom(0.0001, 2)).toBe(2);
  });
  it("tileCount ceils", () => {
    expect(tileCount(1025, 512)).toEqual({ cols: 3, rows: 1 });
  });
  it("visibleTiles covers viewport at level 0", () => {
    const lv = pyramidLevels(2048, 1024)[0];
    const v = { offsetX: 0, offsetY: 0, zoom: 1 };
    const tiles = visibleTiles(lv, v, 600, 300);
    expect(tiles.map((t) => t.key)).toEqual(["0:0:0", "0:1:0"]);
    expect(tiles[1]).toMatchObject({ x: 512, w: 512 });
  });
  it("visibleTiles at zoomed-out level maps through level scale", () => {
    const lv = pyramidLevels(2048, 2048)[2]; // 512x512, scale .25
    expect(lv.width).toBe(512);
    const v = { offsetX: 0, offsetY: 0, zoom: 0.25 };
    const tiles = visibleTiles(lv, v, 128, 128);
    expect(tiles.map((t) => t.key)).toEqual(["2:0:0"]);
  });
});

describe("LRU", () => {
  it("evicts oldest, promotes on get", () => {
    const c = new LruCache<number>(2);
    c.set("a", 1);
    c.set("b", 2);
    expect(c.get("a")).toBe(1);
    const evicted = c.set("c", 3);
    expect(evicted).toEqual(["b"]);
    expect(c.has("b")).toBe(false);
    expect(c.size).toBe(2);
  });
});

describe("bboxes + pairs", () => {
  it("iou", () => {
    expect(bboxIou([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(50 / 150);
    expect(bboxIou([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
  });
  it("pairs left/right by base label", () => {
    const pairs = findLeftRightPairs([
      { id: "1", label: "arm_left", bbox: [0, 0, 10, 10] },
      { id: "2", label: "arm_right", bbox: [5, 0, 15, 10] },
      { id: "3", label: "head", bbox: [0, 0, 5, 5] },
    ]);
    expect(pairs).toHaveLength(1);
    expect(pairs[0].base).toBe("arm");
    expect(pairs[0].bboxIou).toBeGreaterThan(0);
  });
  it("swapSideLabel swaps token case-insensitively", () => {
    expect(swapSideLabel("Left Arm")).toBe("Right Arm");
    expect(swapSideLabel("arm_right")).toBe("arm_left");
    expect(swapSideLabel("head")).toBe("head");
  });
});

describe("masks", () => {
  it("overlaps fg pixels only, -1 on shape mismatch", () => {
    expect(maskOverlapPixels([255, 0, 200], [255, 255, 0])).toBe(1);
    expect(maskOverlapPixels([255], [255, 0])).toBe(-1);
  });
  it("dedupePoints drops consecutive dupes", () => {
    expect(dedupePoints([[1, 1], [1, 1], [2, 2]])).toEqual([[1, 1], [2, 2]]);
  });
});
