"""T4b: sequential + parallel JSON-RPC-over-stdio latency bench.

Spawns sidecar_rpc.py as subprocess, sends N sequential then M batches
of parallel (interleaved on the single pipe, requests pipelined) calls,
measures per-request latency. Also kill+restart recovery check.
Writes JSON summary to stdout and to the path given by --out.
"""

from __future__ import annotations

import argparse
import json
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    k = min(len(sorted_vals) - 1, int(round(p / 100 * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def stats(vals_ms):
    s = sorted(vals_ms)
    return {
        "n": len(s),
        "p50_ms": round(pct(s, 50), 3) if s else None,
        "p95_ms": round(pct(s, 95), 3) if s else None,
        "max_ms": round(s[-1], 3) if s else None,
        "mean_ms": round(statistics.mean(s), 3) if s else None,
    }


class Sidecar:
    def __init__(self, workspace):
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "desktop-spike" / "sidecar_rpc.py"),
             "--workspace", str(workspace)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self.next_id = 0

    def call(self, method, params):
        self.next_id += 1
        rid = self.next_id
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        dt = (time.perf_counter() - t0) * 1000
        resp = json.loads(line)
        assert resp.get("id") == rid, resp
        assert "error" not in resp, resp
        return dt, resp

    def pipelined(self, n, method, params):
        """Send n requests then read n responses; per-request latency approx
        (time from send of batch start to each reply; labelled pipelined)."""
        ids = []
        t0 = time.perf_counter()
        for _ in range(n):
            self.next_id += 1
            ids.append(self.next_id)
            self.proc.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": self.next_id, "method": method,
                 "params": params}) + "\n")
        self.proc.stdin.flush()
        lat = []
        for rid in ids:
            line = self.proc.stdout.readline()
            resp = json.loads(line)
            assert resp.get("id") == rid, resp
            assert "error" not in resp, resp
            lat.append((time.perf_counter() - t0) * 1000)
        # service time per request = inter-arrival spacing approx
        return lat

    def kill(self):
        self.proc.kill()
        self.proc.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--sequential", type=int, default=100)
    ap.add_argument("--parallel", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    sc = Sidecar(args.workspace)
    # warm-up (first call pays import)
    try:
        sc.call("capabilities", {})
    except Exception as e:
        print("warmup failed", e)
    startup_ms = (time.perf_counter() - t_start) * 1000

    seq = []
    for _ in range(args.sequential):
        dt, _ = sc.call("capabilities", {})
        seq.append(dt)

    par_lat = sc.pipelined(args.parallel, "capabilities", {})

    # kill + restart recovery
    sc.kill()
    t_restart = time.perf_counter()
    sc2 = Sidecar(args.workspace)
    dt_after, resp = sc2.call("capabilities", {})
    restart_ok = bool(resp.get("result") is not None)
    restart_ms = (time.perf_counter() - t_restart) * 1000
    sc2.kill()

    summary = {
        "sidecar": "desktop-spike/sidecar_rpc.py",
        "method": "capabilities",
        "startup_first_call_ms": round(startup_ms, 2),
        "sequential": stats(seq),
        "parallel_pipelined_20": stats(par_lat),
        "parallel_note": "20 requests written then read on one pipe; latency measured from batch send to each reply (queueing included) - sidecar is single-threaded stdio",
        "kill_restart_recovery": restart_ok,
        "restart_first_call_ms": round(restart_ms, 2),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
