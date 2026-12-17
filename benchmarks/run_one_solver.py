#!/usr/bin/env python3
"""
Single-(case, solver) isolated worker CLI.
Enforces single-thread BLAS/OMP settings and emits a single JSON line on stdout.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "benchmarks"))
sys.path.insert(0, str(WS / "engine"))

from oss_solvers import (  # noqa: E402
    run_ipopt_casadi,
    run_pandapower_pypower,
)


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: run_one_solver.py <solver> <case.m> <timeout_s>", file=sys.stderr)
        sys.exit(2)
    solver = sys.argv[1]
    m_path = Path(sys.argv[2])
    timeout_s = float(sys.argv[3])

    if solver == "ipopt_casadi_flat":
        res = run_ipopt_casadi(m_path, warm_start=False, timeout_s=timeout_s)
    elif solver == "ipopt_casadi_dcwarm":
        res = run_ipopt_casadi(m_path, warm_start=True, timeout_s=timeout_s)
    elif solver == "pandapower_pypower":
        res = run_pandapower_pypower(m_path, timeout_s=timeout_s)
    elif solver == "nodalis_v2":
        from nodalis_wrapper import run_nodalis_v2
        res = run_nodalis_v2(m_path, timeout_s=timeout_s)
    else:
        raise ValueError(f"Unknown solver: {solver}")

    print(json.dumps(res, separators=(",", ":")))


if __name__ == "__main__":
    main()
