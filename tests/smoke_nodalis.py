#!/usr/bin/env python3
"""
Lightweight (< 5s) offline smoke test for nodalis-public:
  1. Python syntax compilation check on all shipped Python scripts.
  2. Runs tools/test_wrapper_single_call.py (8/8 single-call 64 MiB C-ABI contract tests).
  3. Runs supplement_judge.py --self-test AND recomputes archived holdout_verdict.json from holdout_runs.jsonl.
  4. Solves original synthetic_3bus.m via both C++ CLI and ctypes C-ABI wrapper, confirming
     independent verifier certification (<= 1e-6 and <= 1e-8) and 2x bit-exact determinism.
  5. Confirms synthetic_3bus_infeasible.m negative control is rejected (not converged, not certified).
"""
from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "verifier"))

import nodalis_wrapper as nw  # noqa: E402
from ac_opf_verifier import parse_matpower_m, verify_solution  # noqa: E402


def main() -> int:
    # 1. Python syntax check
    py_files = [
        ROOT / "engine/nodalis_wrapper.py",
        ROOT / "verifier/ac_opf_verifier.py",
        ROOT / "benchmarks/oss_solvers.py",
        ROOT / "benchmarks/run_one_solver.py",
        ROOT / "benchmarks/run_formal_gates.py",
        ROOT / "tools/capi_worker.py",
        ROOT / "tools/run_dev72.py",
        ROOT / "tools/test_wrapper_single_call.py",
        ROOT / "grade_nodalis_lock.py",
        ROOT / "supplement_judge.py",
        ROOT / "scripts/fetch_pglib_opf.py",
        ROOT / "tests/smoke_nodalis.py",
    ]
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"[PASS] py_compile ({len(py_files)} files)")

    # 2. Single-call C-ABI wrapper contract mock tests
    p_mock = subprocess.run([sys.executable, str(ROOT / "tools/test_wrapper_single_call.py")], capture_output=True, text=True)
    if p_mock.returncode != 0 or "WRAPPER_SINGLE_CALL_TEST PASS" not in p_mock.stdout:
        print("FAIL: test_wrapper_single_call.py:", p_mock.stdout, p_mock.stderr, file=sys.stderr)
        return 1
    print("[PASS] tools/test_wrapper_single_call.py (8/8)")

    # 3. Supplement judge self-test & archived holdout recomputation (if numpy installed)
    p_st = subprocess.run([sys.executable, str(ROOT / "supplement_judge.py"), "--self-test"], capture_output=True, text=True)
    if p_st.returncode != 0:
        print("FAIL: supplement_judge.py --self-test:", p_st.stderr, file=sys.stderr)
        return 1
    p_sj = subprocess.run(
        [
            sys.executable, str(ROOT / "supplement_judge.py"),
            "--runs", str(ROOT / "results/holdout_runs.jsonl"),
            "--catalog", str(ROOT / "inputs/holdout_catalog.json"),
            "--verdict", str(ROOT / "results/holdout_verdict.json"),
            "--manual-ok", "yes",
        ],
        capture_output=True, text=True,
    )
    if p_sj.returncode != 0:
        print("FAIL: supplement_judge.py holdout recompute:", p_sj.stderr, file=sys.stderr)
        return 1
    sj = json.loads(p_sj.stdout)
    assert sj["final"] == "achieved", sj["final"]
    assert sj["S0_recompute_matches_verdict"]["passed"] is True
    assert sj["S1_external_time"]["passed"] is True
    assert sj["S3_completeness"]["passed"] is True
    print("[PASS] supplement_judge.py recompute (S0/S1/S3 PASS, final=achieved)")

    # 4. Solve synthetic_3bus.m via CLI + C-ABI wrapper and verify via ac_opf_verifier.py
    cli = ROOT / "engine/build/nodalis_opf_v3"
    if not cli.exists():
        print("FAIL: missing compiled binary engine/build/nodalis_opf_v3; run bash build_v3.sh first", file=sys.stderr)
        return 1

    fx_ok = ROOT / "tests/fixtures/synthetic_3bus.m"
    fx_inf = ROOT / "tests/fixtures/synthetic_3bus_infeasible.m"

    # Analytical derivative finite-difference verification (--check-derivs)
    cd = subprocess.run([str(cli), str(fx_ok), "--check-derivs"], capture_output=True, text=True, check=True)
    assert cd.returncode == 0
    print("[PASS] CLI --check-derivs on synthetic_3bus.m")

    # CLI execution + 2x bit-exact determinism + independent verifier
    with tempfile.TemporaryDirectory(prefix="nodalis_smoke_") as td:
        s1, s2 = Path(td) / "s1.json", Path(td) / "s2.json"
        subprocess.run([str(cli), str(fx_ok), "--sol-out", str(s1)], capture_output=True, text=True, check=True)
        subprocess.run([str(cli), str(fx_ok), "--sol-out", str(s2)], capture_output=True, text=True, check=True)
        r1 = json.loads(s1.read_text(encoding="utf-8"))
        r2 = json.loads(s2.read_text(encoding="utf-8"))
    assert r1["converged"] is True and r2["converged"] is True
    assert r1["vm"] == r2["vm"] and r1["va_rad"] == r2["va_rad"] and r1["pg_pu"] == r2["pg_pu"] and r1["qg_pu"] == r2["qg_pu"]

    case = parse_matpower_m(fx_ok)
    ver = verify_solution(case, r1["vm"], r1["va_rad"], r1["pg_pu"], r1["qg_pu"])
    assert ver["certified_feasible"] is True, ver
    assert ver["certified_feasible_1e8"] is True, ver
    print(f"[PASS] CLI synthetic_3bus.m certified_1e8=True cost={ver['obj_cost']:.4f} iter={r1['iterations']}")

    # C-ABI ctypes wrapper check
    wrec = nw.run_nodalis_v3(fx_ok, timeout_s=10.0)
    assert wrec["solver_success"] is True and wrec["verifier"]["certified_feasible_1e8"] is True, wrec
    assert abs(wrec["verifier"]["obj_cost"] - ver["obj_cost"]) < 1e-12
    print(f"[PASS] C-ABI synthetic_3bus.m certified_1e8=True capi_wall_ms={wrec['capi_wall_ms']:.3f}")

    # 5. Physically infeasible negative control
    w_inf = nw.run_nodalis_v3(fx_inf, timeout_s=10.0)
    assert w_inf["solver_success"] is False and w_inf["verifier"]["certified_feasible"] is False, w_inf
    print(f"[PASS] negative control synthetic_3bus_infeasible.m rejected (status={w_inf['solver_status']})")

    print("NODALIS_SMOKE_TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
