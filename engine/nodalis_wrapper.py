#!/usr/bin/env python3
"""
Python ctypes C-ABI wrapper for the compiled C++17 Nodalis AC-OPF v3 solver.
Calls libnodalis_opf_v3.dylib in-process (zero subprocess overhead) and
independently verifies every primal solution via verifier/ac_opf_verifier.py.

Relocatable: every path is derived from the location of this file.
The record schema is identical to the v2 wrapper; only the "solver" label changes.
`run_nodalis_v2` is kept as an alias because the frozen grader and its worker import
the engine under that interface name.

ONE SOLVE PER CASE: the C API parses and solves the case before it compares the length of
its output JSON with the buffer capacity, so calling it again after a "buffer too small"
return would solve the same case a second time. This wrapper therefore calls the C API
exactly once per case (call_capi_once), with one buffer of OUT_BUF_BYTES allocated up
front. If the C API still reports that the buffer is too small, the wrapper raises
NodalisOutputBufferTooSmall and the case counts as a failure. There is no resize and no retry.
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

WS = Path(__file__).resolve().parents[1]
LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
LIB_PATH = WS / "engine" / "build" / f"libnodalis_opf_v3{LIB_EXT}"
sys.path.insert(0, str(WS / "verifier"))
from ac_opf_verifier import parse_matpower_m, verify_solution  # noqa: E402

# 64 MiB output buffer, allocated once per case. The output JSON holds 2*(nb+ng) numbers
# printed with 17 significant digits (at most 24 characters + 1 separator = 25 bytes each)
# plus fewer than 1,024 bytes of scalar fields, so 64 MiB covers every case with
# nb + ng <= 1,342,156. Measured on the 72 DEV cases: at most 52.2 bytes per bus and
# 20.3 bytes per number for nb >= 1000 (evidence/E11_output_json_size.txt).
OUT_BUF_BYTES = 64 * 1024 * 1024

_LIB = None


class NodalisOutputBufferTooSmall(RuntimeError):
    """The C API reported an output longer than OUT_BUF_BYTES. Never retried."""


def configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.nodalis_solve_matpower_capi.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.nodalis_solve_matpower_capi.restype = ctypes.c_int
    return lib


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = configure_lib(ctypes.CDLL(str(LIB_PATH)))
    return _LIB


def call_capi_once(lib: Any, m_path: str | Path, timeout_s: float) -> Tuple[str, float]:
    """Exactly ONE call of nodalis_solve_matpower_capi for one case. No resize, no retry.

    Returns (output JSON text, wall time of the call in ms). Raises
    NodalisOutputBufferTooSmall if rc > 0 and RuntimeError if rc < 0.
    """
    buf = ctypes.create_string_buffer(OUT_BUF_BYTES)
    t_call_0 = time.perf_counter()
    rc = lib.nodalis_solve_matpower_capi(str(Path(m_path)).encode("utf-8"), float(timeout_s), 1, buf, OUT_BUF_BYTES)
    capi_wall_ms = (time.perf_counter() - t_call_0) * 1000.0
    if rc > 0:
        raise NodalisOutputBufferTooSmall(
            f"nodalis_solve_matpower_capi needs {rc} bytes > buffer {OUT_BUF_BYTES} bytes; "
            "not retried (one solve per case): the case counts as a failure")
    if rc != 0:
        raise RuntimeError(f"nodalis_solve_matpower_capi failed with rc={rc}")
    return buf.value.decode("utf-8"), capi_wall_ms


def run_nodalis_v3(m_path: str | Path, timeout_s: float = 60.0) -> Dict[str, Any]:
    lib = _get_lib()
    p = Path(m_path)
    raw_text, capi_wall_ms = call_capi_once(lib, p, timeout_s)
    raw = json.loads(raw_text)

    # Independent zero-dependency AC-OPF physics verification (exact same verifier as OSS solvers!)
    case = parse_matpower_m(p)
    if raw.get("converged") and "vm" in raw and "va_rad" in raw and "pg_pu" in raw and "qg_pu" in raw:
        ver = verify_solution(case, raw["vm"], raw["va_rad"], raw["pg_pu"], raw["qg_pu"])
    else:
        ver = {
            "certified_feasible": False,
            "certified_feasible_1e8": False,
            "obj_cost": raw.get("cost"),
            "reason": raw.get("code", raw.get("status", "NOT_CONVERGED")),
        }

    return {
        "solver": "nodalis_v3",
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


# Interface name used by the frozen grader (grade_nodalis_lock.py) and benchmarks/run_one_solver.py.
run_nodalis_v2 = run_nodalis_v3


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: nodalis_wrapper.py <case.m>", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(run_nodalis_v3(sys.argv[1]), indent=2))
