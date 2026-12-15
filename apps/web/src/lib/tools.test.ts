import { describe, expect, it } from "vitest";
import {
  brushCommit,
  ellipseCommit,
  gestureReducer,
  isTypingTarget,
  polygonCommit,
  rectangleCommit,
  shortcutFor,
} from "./tools";

describe("mask commit param shapes (mirror mask_ops.py)", () => {
  it("brush: points + radius + erase", () => {
    const c = brushCommit([[1.4, 2.6], [3, 4]], 9.6, true);
    expect(c.op).toBe("brush");
    expect(c.params).toEqual({ points: [[1, 3], [3, 4]], radius: 10, erase: true });
  });
  it("polygon needs >=3 points", () => {
    expect(polygonCommit([[0, 0], [1, 1]], "polygon")).toBeNull();
    expect(polygonCommit([[0, 0], [2, 0], [1, 2]], "lasso")?.params).toEqual({
      points: [[0, 0], [2, 0], [1, 2]],
    });
  });
  it("rectangle: p1/p2", () => {
    expect(rectangleCommit([1, 2], [5, 6]).params).toEqual({ p1: [1, 2], p2: [5, 6] });
  });
  it("ellipse: center/axes", () => {
    expect(ellipseCommit([0, 0], [10, 6]).params).toEqual({ center: [5, 3], axes: [5, 3] });
  });
});

describe("gesture reducer", () => {
  it("freehand accumulates, dedupes consecutive", () => {
    let s = gestureReducer({ points: [], start: null, current: null, kbCursor: null }, { type: "beginFreehand", point: [1, 1] });
    s = gestureReducer(s, { type: "extendFreehand", point: [1, 1] });
    s = gestureReducer(s, { type: "extendFreehand", point: [2, 2] });
    expect(s.points).toEqual([[1, 1], [2, 2]]);
  });
  it("popVertex removes last corner", () => {
    let s = gestureReducer({ points: [[0, 0], [1, 0]], start: null, current: null, kbCursor: null }, { type: "popVertex" });
    expect(s.points).toEqual([[0, 0]]);
  });
  it("kbMove from origin then accumulates", () => {
    let s = gestureReducer({ points: [], start: null, current: null, kbCursor: null }, { type: "kbMove", dx: 10, dy: 0, origin: [5, 5] });
    expect(s.kbCursor).toEqual([15, 5]);
    s = gestureReducer(s, { type: "kbMove", dx: 0, dy: -10, origin: [5, 5] });
    expect(s.kbCursor).toEqual([15, -5]);
    s = gestureReducer(s, { type: "kbPlace" });
    expect(s.points).toEqual([[15, -5]]);
  });
});

describe("shortcuts", () => {
  it("tool letters", () => {
    expect(shortcutFor({ key: "b" })).toEqual({ type: "tool", tool: "brush" });
    expect(shortcutFor({ key: "P" })).toEqual({ type: "tool", tool: "polygon" });
  });
  it("undo/redo with modifiers", () => {
    expect(shortcutFor({ key: "z", ctrlKey: true })).toEqual({ type: "undo" });
    expect(shortcutFor({ key: "Z", ctrlKey: true, shiftKey: true })).toEqual({ type: "redo" });
    expect(shortcutFor({ key: "y", ctrlKey: true })).toEqual({ type: "redo" });
    expect(shortcutFor({ key: "Enter", ctrlKey: true })).toEqual({ type: "keepPreview" });
  });
  it("radius + space + none", () => {
    expect(shortcutFor({ key: "[" })).toEqual({ type: "radius", delta: -2 });
    expect(shortcutFor({ key: " " })).toEqual({ type: "tempHand" });
    expect(shortcutFor({ key: "q" })).toEqual({ type: "none" });
    expect(shortcutFor({ key: "b", altKey: true })).toEqual({ type: "none" });
  });
});

describe("isTypingTarget", () => {
  it("blocks inputs/textareas/contenteditable", () => {
    expect(isTypingTarget({ tagName: "INPUT" })).toBe(true);
    expect(isTypingTarget({ tagName: "textarea" })).toBe(true);
    expect(isTypingTarget({ tagName: "DIV", isContentEditable: true })).toBe(true);
    expect(isTypingTarget({ tagName: "DIV" })).toBe(false);
    expect(isTypingTarget(null)).toBe(false);
  });
});
