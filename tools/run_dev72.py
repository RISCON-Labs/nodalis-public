#!/usr/bin/env python3
"""Run a Nodalis C-ABI dylib on a slice of the 72 DEV / regression cases (sequential, one isolated
worker process per case, single-thread environment) and append one record per case.

usage: run_dev72.py <out.jsonl> <from> <to> [--dylib PATH] [--label NAME] [--timeout S]

The record schema is the one the frozen grader writes for the engine: the wrapper record plus
topology_family, regime, size_tier and case_sha256 from the catalog. Timings are indicative only."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
WORKER = WS / "tools" / "capi_worker.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("lo", type=int)
    ap.add_argument("hi", type=int)
    ap.add_argument("--dylib", default=str(WS / "engine" / "build" / "libnodalis_opf_v3.dylib"))
    ap.add_argument("--label", default="nodalis_v3")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    cat = json.loads((WS / "inputs" / "dev72_catalog.json").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
    t0 = time.time()
    n = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for c in cat["cases"][args.lo:args.hi]:
            mp = WS / "inputs" / "dev" / c["filename"]
            try:
                proc = subprocess.run([sys.executable, "-B", str(WORKER), args.dylib, args.label, str(mp), str(args.timeout)],
                                      capture_output=True, text=True, timeout=args.timeout + 5.0, env=env)
                if proc.returncode == 0 and proc.stdout.strip():
                    rec = json.loads(proc.stdout.strip().splitlines()[-1])
                else:
                    rec = {"solver": args.label, "case_name": c["case_name"], "solver_status": f"PROC_EXIT_{proc.returncode}",
                           "solver_success": False, "iterations": 0, "solve_time_ms": args.timeout * 1000.0,
                           "total_wall_ms": args.timeout * 1000.0,
                           "verifier": {"certified_feasible": False, "reason": proc.stderr[-300:]}}
            except subprocess.TimeoutExpired:
                rec = {"solver": args.label, "case_name": c["case_name"], "solver_status": "HARD_TIMEOUT",
                       "solver_success": False, "iterations": 0, "solve_time_ms": args.timeout * 1000.0,
                       "total_wall_ms": args.timeout * 1000.0,
                       "verifier": {"certified_feasible": False, "reason": f"timeout {args.timeout}s"}}
            rec["topology_family"] = c["topology_family"]
            rec["regime"] = c["regime"]
            rec["size_tier"] = c["size_tier"]
            rec["case_sha256"] = c["sha256"]
            fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fout.flush()
            n += 1
    print(f"run_dev72 slice [{args.lo}:{args.hi}] label={args.label} n={n} wall={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
