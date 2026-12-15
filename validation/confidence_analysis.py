#!/usr/bin/env python3
"""Phase C confidence calibration for Validation 2 (analysis only).

Reads validation/results/segmentation.json and writes
validation/results/confidence.json. No engine/src changes.

Three quantities are kept separate and never merged:
  (a) detection score   -- GroundingDINO score, segmentation field
                           ``detection_score`` (copied from
                           ``Confidence.detection`` by the eval script).
  (b) SAM mask_iou_pred -- SAM predicted mask IoU, segmentation field
                           ``sam_mask_iou_pred`` (copied from
                           ``Confidence.mask_iou_pred``). Measures box-mask
                           fit, not part correctness.
  (c) label confidence  -- ``Confidence.label``. The provider constructs it
                           as ``label=score`` with the same variable used
                           for detection (grounding_sam.py), so (a) == (c)
                           by construction. It is NOT present as a separate
                           field in segmentation.json and is not analysed
                           as independent evidence.

Correctness: ``correct = IoU >= 0.5``, derived from each row's ``iou``.
This is cross-checked against the row ``status`` field
(``status == "correct"`` iff IoU >= 0.5; values seen: correct/wrong_box).

Dev/eval split (predeclared, deterministic): an entry (image) goes to dev
iff ``md5(entry_id).digest()[0] % 2 == 0``, else eval. All label rows of an
entry share its side. Thresholds are selected on DEV ONLY and applied on
EVAL ONLY.

Determinism: no timestamp in the JSON output; keys sorted; floats rounded
to 6 decimals. Running twice on the same input yields identical bytes
(assuming git HEAD is unchanged between the runs).
"""

import hashlib
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "validation" / "results" / "segmentation.json"
OUTPUT_PATH = ROOT / "validation" / "results" / "confidence.json"
GROUNDING_SAM_PATH = ROOT / "src" / "sement" / "providers" / "grounding_sam.py"
ENGINE_PATH = ROOT / "src" / "sement" / "engine.py"

RELIABILITY_EDGES = [0.0, 0.25, 0.45, 0.6, 0.75, 0.9, 1.0]
ECE_EDGES = [i / 10.0 for i in range(11)]
GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30..0.95
LEFT_RIGHT_EXPLICIT = {"arm_left", "arm_right", "leg_left", "leg_right"}
STRATA_ORDER = ["coco_gt", "illustration_flat", "pixel_art", "render3d"]


def r6(x):
    return None if x is None else round(float(x), 6)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = list(xs)
    return float(statistics.median(xs)) if xs else None


def ranks(xs):
    """1-based ranks with tie averaging."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg_rank
        i = j + 1
    return out


def pearson(xs, ys):
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else None


def spearman(xs, ys):
    if len(xs) < 2:
        return None
    return pearson(ranks(xs), ranks(ys))


def auc_mann_whitney(scores, correct):
    """AUC for score -> correct via Mann-Whitney U on tie-averaged ranks.

    Returns (auc_or_None, status). Rules: status 'insufficient' (auc None)
    when either class has < 3 rows.
    """
    n_pos = sum(1 for c in correct if c)
    n_neg = len(correct) - n_pos
    if n_pos < 3 or n_neg < 3:
        return None, "insufficient"
    r = ranks(scores)
    rank_sum_pos = sum(ri for ri, c in zip(r, correct) if c)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg), "ok"


def in_bin(v, lo, hi, last):
    if v is None:
        return False
    return lo <= v <= hi if last else lo <= v < hi


def reliability_bins(rows, key, edges=RELIABILITY_EDGES):
    bins = []
    for idx in range(len(edges) - 1):
        lo, hi = edges[idx], edges[idx + 1]
        last = idx == len(edges) - 2
        sel = [r for r in rows if in_bin(r.get(key), lo, hi, last)]
        label = f"[{lo:g},{hi:g}{']' if last else ')'}"
        bins.append({
            "bin": label,
            "bin_lo": r6(lo),
            "bin_hi": r6(hi),
            f"mean_{key}": r6(mean(r[key] for r in sel)),
            "n": len(sel),
            "n_correct": sum(1 for r in sel if r["_correct"]),
            "accuracy": r6(mean(1.0 if r["_correct"] else 0.0 for r in sel)),
            "mean_iou": r6(mean(r["iou"] for r in sel if r.get("iou") is not None)),
            "median_iou": r6(median(r["iou"] for r in sel if r.get("iou") is not None)),
        })
    return bins


def ece_table(rows, key, edges=ECE_EDGES):
    n_total = len(rows)
    bins = []
    ece = 0.0
    for idx in range(len(edges) - 1):
        lo, hi = edges[idx], edges[idx + 1]
        last = idx == len(edges) - 2
        sel = [r for r in rows if in_bin(r.get(key), lo, hi, last)]
        mean_v = mean(r[key] for r in sel)
        acc = mean(1.0 if r["_correct"] else 0.0 for r in sel)
        weight = len(sel) / n_total if n_total else 0.0
        gap = abs(mean_v - acc) if (mean_v is not None and acc is not None) else None
        if gap is not None:
            ece += weight * gap
        bins.append({
            "bin": f"[{lo:g},{hi:g}{']' if last else ')'}",
            "bin_lo": r6(lo),
            "bin_hi": r6(hi),
            "n": len(sel),
            "coverage": r6(weight),
            f"mean_{key}": r6(mean_v),
            "accuracy": r6(acc),
            "gap": r6(gap),
        })
    return {"ece": r6(ece if n_total else None), "bins_10_equal_width": bins}


def auc_per_stratum(rows, key):
    out = []
    present = sorted({r.get("stratum_key") for r in rows if r.get("stratum_key")})
    ordered = [s for s in STRATA_ORDER if s in present] + [s for s in present if s not in STRATA_ORDER]
    for stratum in ordered:
        sel = [r for r in rows if r.get("stratum_key") == stratum]
        auc, status = auc_mann_whitney(
            [r[key] for r in sel], [r["_correct"] for r in sel])
        out.append({
            "stratum": stratum,
            "auc": r6(auc),
            "status": status,
            "n": len(sel),
            "n_correct": sum(1 for r in sel if r["_correct"]),
            "n_wrong": sum(1 for r in sel if not r["_correct"]),
        })
    return out


def analyse_quantity(rows_all, used_rows, key):
    scores = [r[key] for r in used_rows]
    correct = [r["_correct"] for r in used_rows]
    ious = [r["iou"] for r in used_rows]
    auc, auc_status = auc_mann_whitney(scores, correct)
    ece = ece_table(used_rows, key)
    return {
        "quantity": key,
        "n_used": len(used_rows),
        "n_excluded_null": len(rows_all) - len(used_rows),
        "reliability_bins": reliability_bins(used_rows, key),
        "brier_score": r6(mean((s - (1.0 if c else 0.0)) ** 2
                                for s, c in zip(scores, correct))),
        "brier_baseline_constant_base_rate": r6(mean(
            (mean(1.0 if c else 0.0 for c in correct) - (1.0 if c else 0.0)) ** 2
            for c in correct)),
        "ece": ece["ece"],
        "ece_bins_10_equal_width": ece["bins_10_equal_width"],
        "spearman_vs_iou": r6(spearman(scores, ious)),
        "spearman_vs_correct": r6(spearman(scores, [1.0 if c else 0.0 for c in correct])),
        "auc_overall": {
            "auc": r6(auc),
            "status": auc_status,
            "n": len(used_rows),
            "n_correct": sum(1 for c in correct if c),
            "n_wrong": sum(1 for c in correct if not c),
        },
        "auc_per_stratum": auc_per_stratum(used_rows, key),
        f"median_{key}_correct": r6(median(s for s, c in zip(scores, correct) if c)),
        f"median_{key}_wrong": r6(median(s for s, c in zip(scores, correct) if not c)),
        "base_rate_accuracy": r6(mean(1.0 if c else 0.0 for c in correct)),
    }


def subset_stats(rows):
    corr = [r for r in rows if r["_correct"]]
    wrong = [r for r in rows if not r["_correct"]]
    return {
        "n": len(rows),
        "n_correct": len(corr),
        "n_wrong": len(wrong),
        "accuracy": r6(len(corr) / len(rows)) if rows else None,
        "mean_iou": r6(mean(r["iou"] for r in rows if r.get("iou") is not None)),
        "median_iou": r6(median(r["iou"] for r in rows if r.get("iou") is not None)),
        "median_detection_score": r6(median(r["detection_score"] for r in rows
                                            if r.get("detection_score") is not None)),
        "median_detection_score_correct": r6(median(
            r["detection_score"] for r in corr if r.get("detection_score") is not None)),
        "median_detection_score_wrong": r6(median(
            r["detection_score"] for r in wrong if r.get("detection_score") is not None)),
        "mean_detection_score_correct": r6(mean(
            r["detection_score"] for r in corr if r.get("detection_score") is not None)),
        "mean_detection_score_wrong": r6(mean(
            r["detection_score"] for r in wrong if r.get("detection_score") is not None)),
    }


def fix_accuracy(d):
    # subset_stats accuracy computed directly for clarity/safety.
    d["accuracy"] = r6(d["n_correct"] / d["n"]) if d["n"] else None
    return d


def band_stats(band, rule, sel, total_n):
    n_correct = sum(1 for r in sel if r["_correct"])
    acc = n_correct / len(sel) if sel else None
    return {
        "band": band,
        "rule": rule,
        "n": len(sel),
        "coverage": r6(len(sel) / total_n) if total_n else None,
        "n_correct": n_correct,
        "n_wrong": len(sel) - n_correct,
        "accuracy": r6(acc),
        "precision": r6(acc),
        "error_rate": r6(1.0 - acc) if acc is not None else None,
        "mean_detection_score": r6(mean(r["detection_score"] for r in sel)),
        "median_detection_score": r6(median(r["detection_score"] for r in sel)),
        "mean_iou": r6(mean(r["iou"] for r in sel if r.get("iou") is not None)),
    }


def make_policy(name, description, band_defs, eval_rows):
    bands = []
    for band, rule, predicate in band_defs:
        sel = [r for r in eval_rows if predicate(r["detection_score"])]
        bands.append(band_stats(band, rule, sel, len(eval_rows)))
    auto = next((b for b in bands if b["band"] == "high_auto"), None)
    summary = {
        "auto_band": "high_auto",
        "n_auto": auto["n"] if auto else 0,
        "coverage_auto": auto["coverage"] if auto else None,
        "fraction_auto": auto["coverage"] if auto else None,
        "n_correct_auto": auto["n_correct"] if auto else 0,
        "accuracy_auto": auto["accuracy"] if auto else None,
        "precision_auto": auto["precision"] if auto else None,
        "error_rate_auto": auto["error_rate"] if auto else None,
    }
    return {"name": name, "description": description, "bands": bands,
            "auto_proceed_summary": summary}


def find_evidence(path, pattern):
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if re.search(pattern, line):
            return {"path": str(path.relative_to(ROOT)), "line": lineno,
                    "text": line.strip()}
    return {"path": str(path.relative_to(ROOT)), "line": None, "text": None}


def git_head():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def fmt(x, nd=4):
    return "-" if x is None else f"{float(x):.{nd}f}"


def print_reliability(title, q):
    print(f"\n== {title}: n_used={q['n_used']} excluded_null={q['n_excluded_null']} "
          f"base_rate={fmt(q['base_rate_accuracy'])}")
    print(" reliability bins [lo,hi):     n  mean_val  accuracy  mean_iou")
    for b in q["reliability_bins"]:
        mean_key = next(k for k in b if k.startswith("mean_") and k != "mean_iou")
        print(f"  {b['bin']:>12} {b['n']:>4}  {fmt(b[mean_key]):>8}  "
              f"{fmt(b['accuracy']):>8}  {fmt(b['mean_iou']):>8}")
    print(f" Brier={fmt(q['brier_score'])} (constant-base-rate baseline "
          f"{fmt(q['brier_baseline_constant_base_rate'])}) ECE(10eq)={fmt(q['ece'])} "
          f"Spearman_vs_IoU={fmt(q['spearman_vs_iou'])} "
          f"Spearman_vs_correct={fmt(q['spearman_vs_correct'])}")
    print(f" AUC_overall={fmt(q['auc_overall']['auc'])} ({q['auc_overall']['status']}) "
          f"per-stratum: " + ", ".join(
              f"{a['stratum']}={fmt(a['auc']) if a['auc'] is not None else a['status']}"
              f" (n={a['n']},corr={a['n_correct']},wrong={a['n_wrong']})"
              for a in q["auc_per_stratum"]))
    print(" ECE 10-bin table:")
    for b in q["ece_bins_10_equal_width"]:
        mean_key = next(k for k in b if k.startswith("mean_"))
        print(f"  {b['bin']:>10} n={b['n']:>3} mean={fmt(b[mean_key]):>7} "
              f"acc={fmt(b['accuracy']):>7} gap={fmt(b['gap']):>7} w={fmt(b['coverage']):>6}")


def main():
    raw_bytes = INPUT_PATH.read_bytes()
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))

    rows = []
    for per_image in data["per_image"]:
        for row in per_image["rows"]:
            r = dict(row)
            r["_correct"] = (r.get("iou") is not None and r["iou"] >= 0.5)
            first_byte = hashlib.md5(str(r["entry_id"]).encode("utf-8")).digest()[0]
            r["_is_dev"] = (first_byte % 2 == 0)
            rows.append(r)

    # --- status semantics verification -------------------------------------
    status_counts = Counter(r.get("status") for r in rows)
    mismatches = sum(1 for r in rows if (r.get("status") == "correct") != r["_correct"])
    row_keys = sorted({k for r in rows for k in r if not k.startswith("_")})
    per_image_keys = sorted({k for pi in data["per_image"] for k in pi})

    # --- three-quantities verification -------------------------------------
    grounding_evidence = find_evidence(
        GROUNDING_SAM_PATH, r"Confidence\(detection=score,\s*label=score")
    label_identical = grounding_evidence["text"] is not None
    engine_evidence = find_evidence(ENGINE_PATH, r"CONFIDENCE_GATE\s*=")
    gate_value = None
    if engine_evidence["text"]:
        m = re.search(r"CONFIDENCE_GATE\s*=\s*([0-9.]+)", engine_evidence["text"])
        gate_value = float(m.group(1)) if m else None

    # --- spot-check (independent brute force, before building results) -----
    brute_correct = 0
    brute_total = 0
    for r in rows:
        brute_total += 1
        if r["iou"] is not None and r["iou"] >= 0.5:
            brute_correct += 1
    brute_overall_acc = brute_correct / brute_total if brute_total else None
    bin_lo, bin_hi = 0.45, 0.6
    brute_bin_n = brute_bin_correct = 0
    for r in rows:
        s = r.get("detection_score")
        if s is not None and bin_lo <= s < bin_hi:
            brute_bin_n += 1
            if r["iou"] is not None and r["iou"] >= 0.5:
                brute_bin_correct += 1
    brute_bin_acc = brute_bin_correct / brute_bin_n if brute_bin_n else None

    det_rows = [r for r in rows if r.get("detection_score") is not None]
    sam_rows = [r for r in rows if r.get("sam_mask_iou_pred") is not None]
    det_q = analyse_quantity(rows, det_rows, "detection_score")
    sam_q = analyse_quantity(rows, sam_rows, "sam_mask_iou_pred")

    # Assertions: brute force vs computed tables.
    assert mismatches == 0, f"status/IoU>=0.5 mismatches: {mismatches}"
    assert abs(brute_overall_acc - (sum(1 for r in rows if r["_correct"]) / len(rows))) < 1e-12
    det_bin = next(b for b in det_q["reliability_bins"]
                   if b["bin_lo"] == bin_lo and b["bin_hi"] == bin_hi)
    assert det_bin["n"] == brute_bin_n
    assert det_bin["n_correct"] == brute_bin_correct
    assert abs(det_bin["accuracy"] - brute_bin_acc) < 1e-6  # table values rounded to 6dp
    spot_check = {
        "status_correct_matches_iou_ge_0p5_mismatches": mismatches,
        "overall_accuracy_brute_force": r6(brute_overall_acc),
        "overall_n_brute_force": brute_total,
        "overall_n_correct_brute_force": brute_correct,
        "bin_checked": "[0.45,0.6) detection_score",
        "bin_n_brute_force": brute_bin_n,
        "bin_n_correct_brute_force": brute_bin_correct,
        "bin_accuracy_brute_force": r6(brute_bin_acc),
        "bin_accuracy_in_reliability_table": det_bin["accuracy"],
        "matches": True,
    }

    # --- SAM high-pred_iou hypothesis ---------------------------------------
    hyp_thresholds = []
    for th in (0.90, 0.95, 0.98, 0.99):
        sel = [r for r in sam_rows if r["sam_mask_iou_pred"] >= th]
        nc = sum(1 for r in sel if r["_correct"])
        hyp_thresholds.append({
            "threshold": th,
            "n": len(sel),
            "coverage_of_sam_used": r6(len(sel) / len(sam_rows)) if sam_rows else None,
            "n_correct": nc,
            "n_wrong": len(sel) - nc,
            "accuracy": r6(nc / len(sel)) if sel else None,
        })
    at95 = next(h for h in hyp_thresholds if h["threshold"] == 0.95)
    if at95["n"] >= 10 and at95["accuracy"] is not None and at95["accuracy"] < 0.75:
        hyp_verdict = (
            f"REJECTED: pred_iou>=0.95 has accuracy {at95['accuracy']:.3f} "
            f"on n={at95['n']} (median pred_iou correct "
            f"{sam_q['median_sam_mask_iou_pred_correct']} vs wrong "
            f"{sam_q['median_sam_mask_iou_pred_wrong']}); high pred_iou does "
            f"not imply the correct part. This matches E1 (pred_iou~0.95+ "
            f"even on wrong boxes); pred_iou measures box-mask fit.")
    else:
        hyp_verdict = (
            f"NOT REJECTED by the >=0.95 rule (n={at95['n']}, "
            f"accuracy={at95['accuracy']}); see threshold table.")
    sam_q["high_pred_iou_hypothesis_test"] = {
        "hypothesis": "high pred_iou => correct part",
        "thresholds": hyp_thresholds,
        "median_pred_iou_correct": sam_q["median_sam_mask_iou_pred_correct"],
        "median_pred_iou_wrong": sam_q["median_sam_mask_iou_pred_wrong"],
        "verdict": hyp_verdict,
    }

    # --- dev/eval split ------------------------------------------------------
    dev_rows = [r for r in rows if r["_is_dev"]]
    eval_rows = [r for r in rows if not r["_is_dev"]]
    split = {
        "rule": "md5(entry_id.encode('utf-8')).digest()[0] % 2 == 0 -> dev, odd -> eval "
                "(per entry_id/image; all rows of an entry share its side)",
        "dev_rows": len(dev_rows),
        "eval_rows": len(eval_rows),
        "dev_entries": sorted({r["entry_id"] for r in dev_rows}),
        "eval_entries": sorted({r["entry_id"] for r in eval_rows}),
        "dev_n_entries": len({r["entry_id"] for r in dev_rows}),
        "eval_n_entries": len({r["entry_id"] for r in eval_rows}),
        "dev": fix_accuracy(subset_stats(dev_rows)),
        "eval": fix_accuracy(subset_stats(eval_rows)),
    }

    # --- dev-only threshold selection ---------------------------------------
    grid = []
    for t in GRID:
        hi = [r for r in dev_rows if r["detection_score"] >= t]
        lo = [r for r in dev_rows if r["detection_score"] < t]
        hi_c = sum(1 for r in hi if r["_correct"])
        lo_c = sum(1 for r in lo if r["_correct"])
        grid.append({
            "threshold": t,
            "n_ge": len(hi),
            "n_correct_ge": hi_c,
            "precision_ge": r6(hi_c / len(hi)) if hi else None,
            "coverage_ge": r6(len(hi) / len(dev_rows)) if dev_rows else None,
            "n_lt": len(lo),
            "n_correct_lt": lo_c,
            "accuracy_lt": r6(lo_c / len(lo)) if lo else None,
            "frac_below": r6(len(lo) / len(dev_rows)) if dev_rows else None,
        })
    chosen_high = None
    for g in grid:  # smallest t first (grid ascending)
        if (g["precision_ge"] is not None and g["precision_ge"] >= 0.90
                and g["coverage_ge"] is not None and g["coverage_ge"] >= 0.10):
            chosen_high = g["threshold"]
            break

    def best_entry(candidates):
        if not candidates:
            return None
        # max precision; tie-break smallest threshold.
        return min(candidates, key=lambda g: (-g["precision_ge"], g["threshold"]))

    cand_all = [g for g in grid if g["precision_ge"] is not None]
    cand_cov = [g for g in cand_all if g["coverage_ge"] is not None and g["coverage_ge"] >= 0.10]
    best_overall = best_entry(cand_all)
    best_cov10 = best_entry(cand_cov)

    def public_best(g):
        if g is None:
            return None
        return {"threshold": g["threshold"], "precision": g["precision_ge"],
                "coverage": g["coverage_ge"], "n_ge": g["n_ge"],
                "n_correct_ge": g["n_correct_ge"]}

    low_cap = chosen_high if chosen_high is not None else 0.75
    chosen_low = None
    for g in grid:
        if g["threshold"] > low_cap:
            continue
        if (g["accuracy_lt"] is not None and g["accuracy_lt"] <= 0.20
                and g["frac_below"] is not None and g["frac_below"] >= 0.10):
            chosen_low = g["threshold"]  # ascending scan keeps the largest qualifier last
    low_row = next((g for g in grid if g["threshold"] == chosen_low), None)

    dev_selection = {
        "selected_on": "dev rows only",
        "grid": grid,
        "chosen_high_criterion": "smallest t in 0.30..0.95 step 0.05 with "
                                 "dev precision(score>=t)>=0.90 AND coverage(score>=t)>=0.10",
        "chosen_high": chosen_high,
        "best_achievable_precision_coverage_pair": (
            public_best(best_cov10) if chosen_high is None else public_best(best_cov10)),
        "best_achievable_note": (
            "best_precision_with_coverage>=0.10 is the coverage-constrained pair; "
            "best_precision_unconstrained is the max precision over the grid "
            "regardless of coverage (may rest on very small n)."),
        "best_precision_with_coverage_ge_0p10": public_best(best_cov10),
        "best_precision_unconstrained": public_best(best_overall),
        "chosen_low_criterion": "largest t (same grid) with t<=chosen_high "
                                "(or t<=0.75 if chosen_high is null) such that "
                                "dev accuracy(score<t)<=0.20 AND frac_below>=0.10",
        "chosen_low_cap": low_cap,
        "chosen_low": chosen_low,
        "chosen_low_grid_row": low_row,
    }

    # --- eval policies (EVAL rows only) --------------------------------------
    gate = gate_value if gate_value is not None else 0.45
    current_policy = make_policy(
        "current_documented_0p45_gate_0p75_tier",
        "Documented three-band behaviour: <0.45 refuse/manual (code "
        "CONFIDENCE_GATE, verified in engine.py), 0.45-0.75 preview-confirm, "
        ">=0.75 auto (tier documented in docs/research/character-understanding.md; "
        "NOT implemented as a separate code gate -- engine.py has only the "
        "0.45 gate, per docs/architecture/editing-pipeline.md). Evaluated here "
        "as the documented policy per task spec.",
        [
            ("low_manual_refuse", f"detection_score < {gate:g}",
             lambda s: s < gate),
            ("mid_preview_confirm", f"{gate:g} <= detection_score < 0.75",
             lambda s: gate <= s < 0.75),
            ("high_auto", "detection_score >= 0.75", lambda s: s >= 0.75),
        ],
        eval_rows,
    )
    current_policy["code_verification"] = {
        "confidence_gate_in_engine_py": gate_value,
        "evidence": engine_evidence,
        "tier_0p75_in_engine_code": False,
        "tier_0p75_source": "docs/research/character-understanding.md "
                            "(initial gates); docs/architecture/editing-pipeline.md "
                            "states the 0.75 tier is not implemented",
    }

    if chosen_high is not None:
        dev_bands = [
            ("low_manual",
             f"detection_score < {chosen_low:g}" if chosen_low is not None else "none (chosen_low is null)",
             (lambda s: chosen_low is not None and s < chosen_low)),
            ("mid_preview_confirm",
             (f"{chosen_low:g} <= detection_score < {chosen_high:g}" if chosen_low is not None
              else f"detection_score < {chosen_high:g}"),
             (lambda s: (chosen_low is None or s >= chosen_low) and s < chosen_high)),
            ("high_auto", f"detection_score >= {chosen_high:g}",
             lambda s: s >= chosen_high),
        ]
        dev_description = ("Dev-chosen three-band policy: high >= chosen_high "
                           "auto-proceeds, mid preview-confirm, low manual.")
    else:
        dev_bands = [
            ("low_manual",
             f"detection_score < {chosen_low:g}" if chosen_low is not None else "none (chosen_low is null)",
             (lambda s: chosen_low is not None and s < chosen_low)),
            ("mid_preview_confirm",
             (f"detection_score >= {chosen_low:g} (no auto band: chosen_high is null)"
              if chosen_low is not None else "all eval rows (chosen_high and chosen_low are null)"),
             (lambda s: chosen_low is None or s >= chosen_low)),
            ("high_auto", "none (chosen_high is null: no auto-proceed band)",
             lambda s: False),
        ]
        dev_description = ("Dev-chosen policy with chosen_high=null: no band "
                           "auto-proceeds on detection score alone; below "
                           "chosen_low is manual, the rest is preview-confirm.")
    dev_policy = make_policy("dev_chosen_three_band", dev_description, dev_bands, eval_rows)
    dev_policy["chosen_high"] = chosen_high
    dev_policy["chosen_low"] = chosen_low

    # --- subsets ---------------------------------------------------------------
    def is_left_right(label):
        return label in LEFT_RIGHT_EXPLICIT or label.startswith("leg_front_") \
            or label.startswith("leg_back_")

    lr_rows = [r for r in rows if is_left_right(r["label"])]
    lr_per_label = []
    for label in sorted({r["label"] for r in lr_rows}):
        sel = [r for r in lr_rows if r["label"] == label]
        entry = {"label": label}
        entry.update(fix_accuracy(subset_stats(sel)))
        lr_per_label.append(entry)

    occluded_rows = [r for r in rows if r.get("occluded") is True]
    not_occluded_rows = [r for r in rows if r.get("occluded") is not True]
    occ_auc, occ_auc_status = auc_mann_whitney(
        [r["detection_score"] for r in occluded_rows],
        [r["_correct"] for r in occluded_rows])
    per_stratum_median = []
    for stratum in STRATA_ORDER:
        sel = [r for r in rows if r.get("stratum_key") == stratum]
        if not sel:
            continue
        entry = {"stratum": stratum}
        entry.update(fix_accuracy(subset_stats(sel)))
        per_stratum_median.append(entry)

    subsets = {
        "left_right": {
            "definition": "label in {arm_left, arm_right, leg_left, leg_right} "
                          "or label startswith leg_front_ / leg_back_",
            "labels_present": sorted({r["label"] for r in lr_rows}),
            "overall": fix_accuracy(subset_stats(lr_rows)),
            "per_label": lr_per_label,
        },
        "occluded": {
            "occluded": fix_accuracy(subset_stats(occluded_rows)),
            "not_occluded": fix_accuracy(subset_stats(not_occluded_rows)),
            "occluded_auc_detection_score_to_correct": {
                "auc": r6(occ_auc), "status": occ_auc_status,
                "n": len(occluded_rows),
                "n_correct": sum(1 for r in occluded_rows if r["_correct"]),
                "n_wrong": sum(1 for r in occluded_rows if not r["_correct"]),
            },
            "note": "occluded taken from row field 'occluded' (bool); "
                    "rows with occluded not exactly True (incl. null) are in not_occluded",
        },
        "per_stratum_median_detection_score": per_stratum_median,
    }

    # --- recommendation (dev-selection values only) ----------------------------
    if chosen_high is None and chosen_low is not None:
        recommendation_text = (
            f"No auto-proceed threshold: no dev grid t reached precision>=0.90 "
            f"at coverage>=0.10 (best at coverage>=0.10: precision "
            f"{best_cov10['precision_ge']} at t={best_cov10['threshold']:.2f}, "
            f"n={best_cov10['n_ge']}). Use detection score only as a low band: "
            f"score<{chosen_low:.2f} -> manual/refuse (dev accuracy below "
            f"{chosen_low:.2f} = {low_row['accuracy_lt']}, n_below="
            f"{low_row['n_lt']} -- small-n, fragile); score>={chosen_low:.2f} "
            f"-> preview-confirm. Do NOT auto-proceed at any detection-score "
            f"threshold on this evidence. Do not use sam_mask_iou_pred as a "
            f"correctness gate (see high_pred_iou test).")
    elif chosen_high is not None:
        recommendation_text = (
            f"Auto-proceed only at score>={chosen_high:.2f}; manual below "
            f"{chosen_low}; preview-confirm between (values from dev selection).")
    else:
        recommendation_text = (
            "No dev threshold qualified for high or low; do not auto-proceed "
            "on detection score alone from this data.")

    overall = fix_accuracy(subset_stats(rows))
    strata_counts = Counter(r.get("stratum_key") for r in rows)

    result = {
        "header": {
            "input_path": "validation/results/segmentation.json",
            "input_sha256": input_sha256,
            "git_head": git_head(),
            "split_rule": split["rule"],
            "split_counts": {
                "dev_rows": split["dev_rows"], "eval_rows": split["eval_rows"],
                "dev_n_entries": split["dev_n_entries"],
                "eval_n_entries": split["eval_n_entries"],
            },
            "note": "No timestamp in this file (determinism).",
        },
        "input_structure": {
            "top_level_keys": sorted(data.keys()),
            "per_image_keys": per_image_keys,
            "row_keys": row_keys,
            "n_per_image": len(data["per_image"]),
            "n_label_rows": len(rows),
            "status_values": {str(k): v for k, v in sorted(status_counts.items(), key=lambda kv: str(kv[0]))},
            "status_semantics": {
                "correct_definition": "iou >= 0.5 (derived per row)",
                "status_correct_iff_iou_ge_0p5_mismatches": mismatches,
                "n_status_correct": status_counts.get("correct", 0),
                "n_derived_correct": sum(1 for r in rows if r["_correct"]),
            },
            "stratum_key_counts": {str(k): strata_counts[k] for k in sorted(strata_counts, key=str)},
            "n_detection_score_null": sum(1 for r in rows if r.get("detection_score") is None),
            "n_sam_mask_iou_pred_null": sum(1 for r in rows if r.get("sam_mask_iou_pred") is None),
            "n_iou_null": sum(1 for r in rows if r.get("iou") is None),
        },
        "overall": overall,
        "three_quantities": {
            "detection_score": {
                "segmentation_json_field": "detection_score",
                "meaning": "GroundingDINO detection score for the prompted part; "
                           "eval script copies Confidence.detection.",
                "analysed_as": "predictor of correct (IoU>=0.5)",
            },
            "sam_mask_iou_pred": {
                "segmentation_json_field": "sam_mask_iou_pred",
                "meaning": "SAM predicted mask IoU (box-mask fit), copied from "
                           "Confidence.mask_iou_pred; NOT a part-correctness score.",
                "analysed_as": "predictor of correct (IoU>=0.5), hypothesis-tested below",
            },
            "label_confidence": {
                "segmentation_json_field": None,
                "meaning": "Confidence.label. Absent as a separate field in "
                           "segmentation.json rows.",
                "engine_construction": "Confidence(detection=score, label=score, "
                                       "mask_iou_pred=iou) -- same score variable",
                "verified_in_grounding_sam_py": label_identical,
                "evidence": grounding_evidence,
                "relation": "(a) detection == (c) label by construction; "
                            "not analysed separately, never merged as "
                            "independent evidence",
            },
        },
        "spot_check": spot_check,
        "split": split,
        "quantities": {
            "detection_score": det_q,
            "sam_mask_iou_pred": sam_q,
        },
        "dev_threshold_selection": dev_selection,
        "eval_policies": {
            "n_eval_rows": len(eval_rows),
            "current_documented_0p45_gate_0p75_tier": current_policy,
            "dev_chosen_three_band": dev_policy,
        },
        "subsets": subsets,
        "recommended_confidence_policy": {
            "basis": "dev-only threshold selection (grid above); eval numbers are "
                     "validation of that policy, not used to choose thresholds",
            "chosen_high": chosen_high,
            "chosen_low": chosen_low,
            "sam_mask_iou_pred_as_correctness_gate": "do not use (see sam high_pred_iou test)",
            "policy": recommendation_text,
        },
    }

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # --- human-readable tables (same values as JSON) -------------------------
    print(f"Input: validation/results/segmentation.json sha256={input_sha256}")
    print(f"git HEAD: {result['header']['git_head']}")
    print(f"Rows: {len(rows)} (status {dict(status_counts)}); "
          f"derived correct={sum(1 for r in rows if r['_correct'])}; "
          f"status-vs-IoU>=0.5 mismatches={mismatches}")
    print(f"Row keys: {row_keys}")
    print(f"Per-image keys: {per_image_keys}")
    print(f"Three quantities: detection_score (analysed), sam_mask_iou_pred "
          f"(analysed separately), label confidence identical to detection "
          f"by construction in grounding_sam.py (verified={label_identical}, "
          f"line {grounding_evidence['line']}: {grounding_evidence['text']})")
    print(f"Overall accuracy={fmt(overall['accuracy'])} "
          f"({overall['n_correct']}/{overall['n']}) median_iou={fmt(overall['median_iou'])}")
    print_reliability("DETECTION SCORE", det_q)
    print_reliability("SAM MASK_IOU_PRED", sam_q)
    print("\n== SAM high-pred_iou hypothesis: 'high pred_iou => correct part'")
    for h in sam_q["high_pred_iou_hypothesis_test"]["thresholds"]:
        print(f"  >= {h['threshold']:.2f}: n={h['n']} correct={h['n_correct']} "
              f"accuracy={fmt(h['accuracy'])} coverage={fmt(h['coverage_of_sam_used'])}")
    print(f"  verdict: {sam_q['high_pred_iou_hypothesis_test']['verdict']}")

    print(f"\n== Split (md5 first byte even=dev): dev rows={len(dev_rows)} "
          f"entries={split['dev_n_entries']} accuracy={fmt(split['dev']['accuracy'])}; "
          f"eval rows={len(eval_rows)} entries={split['eval_n_entries']} "
          f"accuracy={fmt(split['eval']['accuracy'])}")

    print("\n== DEV threshold grid (score>=t precision/coverage; score<t accuracy)")
    print("   t     n_ge precision coverage   n_lt  acc_lt frac_below")
    for g in grid:
        print(f"  {g['threshold']:.2f}  {g['n_ge']:>4}  {fmt(g['precision_ge']):>9} "
              f"{fmt(g['coverage_ge']):>8}  {g['n_lt']:>4}  {fmt(g['accuracy_lt']):>7} "
              f"{fmt(g['frac_below']):>10}")
    print(f"chosen_high={chosen_high} (precision>=0.90 & coverage>=0.10 on dev)")
    if chosen_high is None:
        print(f" best precision at coverage>=0.10: {public_best(best_cov10)}")
        print(f" best precision unconstrained:    {public_best(best_overall)}")
    print(f"chosen_low={chosen_low} (cap t<={low_cap:g}, dev acc(score<t)<=0.20, "
          f"frac_below>=0.10); grid row: {low_row}")

    for pol_key in ("current_documented_0p45_gate_0p75_tier", "dev_chosen_three_band"):
        pol = result["eval_policies"][pol_key]
        print(f"\n== EVAL policy: {pol_key}")
        print(f"   {pol['description']}")
        for b in pol["bands"]:
            print(f"  {b['band']:<22} rule={b['rule']:<55} n={b['n']:>3} "
                  f"correct={b['n_correct']:>3} accuracy={fmt(b['accuracy']):>6} "
                  f"error={fmt(b['error_rate']):>6} coverage={fmt(b['coverage']):>6}")
        s = pol["auto_proceed_summary"]
        print(f"  AUTO-PROCEED: fraction={fmt(s['fraction_auto'])} "
              f"n={s['n_auto']} accuracy={fmt(s['accuracy_auto'])} "
              f"error_rate={fmt(s['error_rate_auto'])}")

    print("\n== Subsets")
    lr = subsets["left_right"]["overall"]
    print(f" left/right overall: n={lr['n']} accuracy={fmt(lr['accuracy'])} "
          f"median_score_correct={fmt(lr['median_detection_score_correct'])} "
          f"median_score_wrong={fmt(lr['median_detection_score_wrong'])}")
    for e in subsets["left_right"]["per_label"]:
        print(f"  {e['label']:<18} n={e['n']:>2} acc={fmt(e['accuracy'])} "
              f"med_score_corr={fmt(e['median_detection_score_correct'])} "
              f"med_score_wrong={fmt(e['median_detection_score_wrong'])}")
    for name in ("occluded", "not_occluded"):
        e = subsets["occluded"][name]
        print(f" {name}: n={e['n']} acc={fmt(e['accuracy'])} "
              f"med_score_corr={fmt(e['median_detection_score_correct'])} "
              f"med_score_wrong={fmt(e['median_detection_score_wrong'])}")
    print(f" occluded AUC={fmt(occ_auc)} ({occ_auc_status})")
    print(" per-stratum median detection score (correct vs wrong):")
    for e in per_stratum_median:
        print(f"  {e['stratum']:<18} n={e['n']:>3} acc={fmt(e['accuracy'])} "
              f"med_corr={fmt(e['median_detection_score_correct'])} "
              f"med_wrong={fmt(e['median_detection_score_wrong'])}")

    print(f"\nSpot-check PASS: overall accuracy brute={fmt(brute_overall_acc)} "
          f"({brute_correct}/{brute_total}); bin [0.45,0.6) brute accuracy="
          f"{fmt(brute_bin_acc)} (n={brute_bin_n}) matches reliability table; "
          f"status mismatches=0")
    print(f"\nRecommended policy: {recommendation_text}")
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
