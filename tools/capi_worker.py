#!/usr/bin/env python3
"""Isolated single-case worker: load a Nodalis C-ABI dylib, solve one MATPOWER case and certify the
solution with the package verifier. Prints one JSON record (same schema as engine/nodalis_wrapper.py).

The C API is called exactly once (engine/nodalis_wrapper.call_capi_once: one 64 MiB buffer,
no resize, no retry). If the output does not fit, the worker exits non-zero and the case counts
as a failure.

usage: capi_worker.py <dylib> <solver_label> <case.m> <timeout_s>"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "verifier"))
sys.path.insert(0, str(WS / "engine"))
from ac_opf_verifier import parse_matpower_m, verify_solution  # noqa: E402
from nodalis_wrapper import call_capi_once, configure_lib  # noqa: E402


def solve_record(lib, label: str, m_path: Path, timeout_s: float) -> dict:
    raw_text, capi_wall_ms = call_capi_once(lib, m_path, timeout_s)
    raw = json.loads(raw_text)
    case = parse_matpower_m(m_path)
    if raw.get("converged") and "vm" in raw and "va_rad" in raw and "pg_pu" in raw and "qg_pu" in raw:
        ver = verify_solution(case, raw["vm"], raw["va_rad"], raw["pg_pu"], raw["qg_pu"])
    else:
        ver = {"certified_feasible": False, "certified_feasible_1e8": False, "obj_cost": raw.get("cost"),
               "reason": raw.get("code", raw.get("status", "NOT_CONVERGED"))}
    return {
        "solver": label,
        "case_name": case.name,
        "nb": int(raw.get("nb", len(case.buses))),
        "ng": int(raw.get("ng", len(case.gens))),
        "nl": int(raw.get("nl", len(case.branches))),
        "solver_status": str(raw.get("code", raw.get("status", "UNKNOWN"))),
        "solver_success": bool(raw.get("converged", False)),
        "iterations": int(raw.get("iterations", 0)),
        "attempts": int(raw.get("attempts", 0)),
        "nnz_L_blocks": int(raw.get("nnz_L_blocks", 0)),
        "parse_ms": float(raw.get("parse_ms", 0.0)),
        "symbolic_ms": float(raw.get("symbolic_ms", 0.0)),
        "solve_time_ms": float(raw.get("solve_time_ms", capi_wall_ms)),
        "ipm_only_ms": float(raw.get("ipm_only_ms", 0.0)),
        "total_wall_ms": float(raw.get("total_wall_ms", capi_wall_ms)),
        "capi_wall_ms": capi_wall_ms,
        "rel_dual": raw.get("rel_dual"),
        "mu": raw.get("mu"),
        "verifier": ver,
    }


def main() -> None:
    dylib, label, m_path, timeout_s = sys.argv[1], sys.argv[2], Path(sys.argv[3]), float(sys.argv[4])
    lib = configure_lib(ctypes.CDLL(dylib))
    print(json.dumps(solve_record(lib, label, m_path, timeout_s), separators=(",", ":")))


if __name__ == "__main__":
    main()
