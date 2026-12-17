#!/usr/bin/env python3
"""
Frozen Pre-Lock Verifier & Guarded One-Shot Non-Gemini Holdout Grader for Nodalis AC-OPF v2.

Modes:
  1. --self-test (safe pre-lock mode; NEVER reads or executes Holdout .m contents):
     - Verifies SHA-256 manifests (frozen_nodalis_v2_sha256.txt, DEV_SHA256SUMS.txt, HOLDOUT_SHA256SUMS.txt)
     - Asserts 0% topology-family overlap and holdout_executed == false
     - Verifies zero Holdout result files exist
     - Runs formal gates (zero-hardcoding audit, derivative FD check, 3x bit-determinism,
       5/5 physically infeasible negative controls, small DEV parity vs Ipopt via independent verifier)
     - Unit-tests evaluate_sota_verdict() on synthetic passing and failing inputs
     - Exits 0 if and only if every self-test check passes.

  2. --execute-holdout --i-am-not-gemini-auditor --confirm-24h-lock
     (guarded one-shot Holdout grader for independent non-Gemini auditor ONLY):
     - Refuses execution unless BOTH explicit guard flags are provided
     - Verifies all SHA-256 manifests first
     - Runs nodalis_v2, ipopt_casadi_flat, ipopt_casadi_dcwarm, pandapower_pypower sequentially
       (workers=1, single-thread BLAS/OMP, timeout=60s) on all 36 sealed inputs/holdout/ cases
     - Grades every solution via verifier/ac_opf_verifier.py
     - Computes 10,000-resample paired bootstrap 95% CIs and evaluates GROUND_TRUTH_SPEC.md G1..G7
     - Writes results/holdout_runs.jsonl and results/holdout_verdict.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

WS = Path(__file__).resolve().parent
PYTHON = WS / "work" / ".venv" / "bin" / "python"
WORKER = WS / "benchmarks" / "run_one_solver.py"
CLI = WS / "engine" / "build" / "nodalis_opf_v2"

sys.path.insert(0, str(WS / "verifier"))
sys.path.insert(0, str(WS / "benchmarks"))
sys.path.insert(0, str(WS / "engine"))

N_BOOT = 10000
BOOT_SEED = 20261205
HOLDOUT_SOLVERS = ["nodalis_v2", "ipopt_casadi_flat", "ipopt_casadi_dcwarm", "pandapower_pypower"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifest(manifest_path: Path, base_dir: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not manifest_path.exists():
        return False, [f"Missing manifest: {manifest_path}"]
    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return False, [f"Empty manifest: {manifest_path}"]
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed manifest line: {ln}")
            continue
        expected, rel = parts[0], parts[1].strip()
        target = base_dir / rel
        if not target.exists():
            errors.append(f"Missing file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != expected:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    return len(errors) == 0, errors


def gmean_bootstrap_ci(ratios: List[float], seed: int) -> Dict[str, Any]:
    if not ratios:
        return {"n": 0, "gmean": None, "ci95_lo": None, "ci95_hi": None, "median": None}
    log_r = np.log(np.asarray(ratios, dtype=np.float64))
    n = len(log_r)
    pt = float(np.mean(log_r))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = np.mean(log_r[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "gmean": math.exp(pt),
        "ci95_lo": math.exp(float(lo)),
        "ci95_hi": math.exp(float(hi)),
        "median": float(np.median(ratios)),
    }


def evaluate_sota_verdict(
    g1_integrity_ok: bool,
    g2_formal_ok: bool,
    solver_metrics: Dict[str, Dict[str, Any]],
    pairwise: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Pure, deterministic evaluator implementing GROUND_TRUTH_SPEC.md G1..G7.
    """
    nv = solver_metrics.get("nodalis_v2", {})
    oss_names = ["ipopt_casadi_flat", "ipopt_casadi_dcwarm", "pandapower_pypower"]

    nv_rate = float(nv.get("certified_rate", 0.0))
    oss_max_rate = max((float(solver_metrics.get(s, {}).get("certified_rate", 0.0)) for s in oss_names), default=0.0)
    g3_conv_ok = (nv_rate >= oss_max_rate - 1e-12) and (nv_rate >= 0.90)

    g4_zero_false_ok = (int(nv.get("false_convergence_count", 1)) == 0)

    gap_info = nv.get("optimality_gap_vs_best_certified") or {}
    med_gap = gap_info.get("median")
    p90_gap = gap_info.get("p90")
    g5_opt_ok = (
        med_gap is not None and p90_gap is not None
        and float(med_gap) <= 1e-5
        and float(p90_gap) <= 1e-4
    )

    g6_details = {}
    g7_details = {}
    g6_ok = True
    g7_ok = True
    for comp in oss_names:
        pw = pairwise.get(comp, {})
        ps = pw.get("pure_solve_speedup_common_certified") or {}
        ts = pw.get("total_wall_speedup_common_certified") or {}
        ps_lo = ps.get("ci95_lo")
        ts_lo = ts.get("ci95_lo")
        ok_p = (ps_lo is not None and float(ps_lo) > 1.0)
        ok_t = (ts_lo is not None and float(ts_lo) > 1.0)
        g6_details[comp] = {"ci95_lo": ps_lo, "passed": ok_p}
        g7_details[comp] = {"ci95_lo": ts_lo, "passed": ok_t}
        g6_ok = g6_ok and ok_p
        g7_ok = g7_ok and ok_t

    gates = {
        "G1_integrity_and_anti_leakage": bool(g1_integrity_ok),
        "G2_formal_engineering_gates": bool(g2_formal_ok),
        "G3_certified_convergence_rate": bool(g3_conv_ok),
        "G4_zero_false_convergence": bool(g4_zero_false_ok),
        "G5_optimality_parity_or_dominance": bool(g5_opt_ok),
        "G6_pure_solve_speedup_ci95_gt_1x": bool(g6_ok),
        "G7_total_wall_speedup_ci95_gt_1x": bool(g7_ok),
    }
    sota_met = all(gates.values())
    failed_gates = [k for k, v in gates.items() if not v]
    return {
        "sota_met": sota_met,
        "gates": gates,
        "failed_gates": failed_gates,
        "nodalis_certified_rate": nv_rate,
        "oss_max_certified_rate": oss_max_rate,
        "nodalis_median_gap": med_gap,
        "nodalis_p90_gap": p90_gap,
        "g6_pure_solve_speedup_details": g6_details,
        "g7_total_wall_speedup_details": g7_details,
    }


def unit_test_evaluator() -> Tuple[bool, List[str]]:
    errs: List[str] = []
    good_metrics = {
        "nodalis_v2": {
            "certified_rate": 1.0,
            "false_convergence_count": 0,
            "optimality_gap_vs_best_certified": {"median": 1e-8, "p90": 5e-7},
        },
        "ipopt_casadi_flat": {"certified_rate": 1.0},
        "ipopt_casadi_dcwarm": {"certified_rate": 1.0},
        "pandapower_pypower": {"certified_rate": 0.6},
    }
    good_pw = {
        c: {
            "pure_solve_speedup_common_certified": {"ci95_lo": 5.0},
            "total_wall_speedup_common_certified": {"ci95_lo": 10.0},
        }
        for c in ("ipopt_casadi_flat", "ipopt_casadi_dcwarm", "pandapower_pypower")
    }
    v_pass = evaluate_sota_verdict(True, True, good_metrics, good_pw)
    if not v_pass["sota_met"]:
        errs.append(f"Expected synthetic pass to succeed, got {v_pass}")

    # Test each failure mode flips sota_met to False
    v_fail_g1 = evaluate_sota_verdict(False, True, good_metrics, good_pw)
    if v_fail_g1["sota_met"] or "G1_integrity_and_anti_leakage" not in v_fail_g1["failed_gates"]:
        errs.append("G1 failure did not fail sota_met")

    v_fail_g2 = evaluate_sota_verdict(True, False, good_metrics, good_pw)
    if v_fail_g2["sota_met"] or "G2_formal_engineering_gates" not in v_fail_g2["failed_gates"]:
        errs.append("G2 failure did not fail sota_met")

    bad_conv = json.loads(json.dumps(good_metrics))
    bad_conv["nodalis_v2"]["certified_rate"] = 0.85
    v_fail_g3 = evaluate_sota_verdict(True, True, bad_conv, good_pw)
    if v_fail_g3["sota_met"] or "G3_certified_convergence_rate" not in v_fail_g3["failed_gates"]:
        errs.append("G3 failure did not fail sota_met")

    bad_fc = json.loads(json.dumps(good_metrics))
    bad_fc["nodalis_v2"]["false_convergence_count"] = 1
    v_fail_g4 = evaluate_sota_verdict(True, True, bad_fc, good_pw)
    if v_fail_g4["sota_met"] or "G4_zero_false_convergence" not in v_fail_g4["failed_gates"]:
        errs.append("G4 failure did not fail sota_met")

    bad_opt = json.loads(json.dumps(good_metrics))
    bad_opt["nodalis_v2"]["optimality_gap_vs_best_certified"]["p90"] = 2e-4
    v_fail_g5 = evaluate_sota_verdict(True, True, bad_opt, good_pw)
    if v_fail_g5["sota_met"] or "G5_optimality_parity_or_dominance" not in v_fail_g5["failed_gates"]:
        errs.append("G5 failure did not fail sota_met")

    bad_spd = json.loads(json.dumps(good_pw))
    bad_spd["ipopt_casadi_flat"]["pure_solve_speedup_common_certified"]["ci95_lo"] = 0.95
    v_fail_g6 = evaluate_sota_verdict(True, True, good_metrics, bad_spd)
    if v_fail_g6["sota_met"] or "G6_pure_solve_speedup_ci95_gt_1x" not in v_fail_g6["failed_gates"]:
        errs.append("G6 failure did not fail sota_met")

    bad_wall = json.loads(json.dumps(good_pw))
    bad_wall["ipopt_casadi_dcwarm"]["total_wall_speedup_common_certified"]["ci95_lo"] = 0.99
    v_fail_g7 = evaluate_sota_verdict(True, True, good_metrics, bad_wall)
    if v_fail_g7["sota_met"] or "G7_total_wall_speedup_ci95_gt_1x" not in v_fail_g7["failed_gates"]:
        errs.append("G7 failure did not fail sota_met")

    return len(errs) == 0, errs


def verify_zero_warning_compile_in_tmpdir() -> Dict[str, Any]:
    """Verify frozen C++17 source compiles cleanly with -O3 -Wall -Wextra -Werror into a temp dir without touching frozen binaries."""
    src = WS / "engine" / "src" / "nodalis_opf.cpp"
    with tempfile.TemporaryDirectory(prefix="nodalis_g2_build_") as td:
        tmp_cli = Path(td) / "nodalis_opf_v2_tmp"
        cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"
        eigen_inc = os.environ.get("EIGEN_INC")
        if not eigen_inc:
            for cand in ("/usr/include/eigen3", "/usr/local/include/eigen3"):
                if Path(cand).is_dir():
                    eigen_inc = cand
                    break
        if not eigen_inc:
            brew = subprocess.run(["brew", "--prefix", "eigen"], capture_output=True, text=True, check=False)
            if brew.returncode == 0:
                eigen_inc = str(Path(brew.stdout.strip()) / "include" / "eigen3")
        eigen_inc = eigen_inc or "/usr/include/eigen3"
        arch_flag = "-mcpu=native" if sys.platform == "darwin" else "-march=native"
        cmd = [
            cxx,
            "-std=c++17", "-O3", arch_flag,
            "-Wall", "-Wextra", "-Werror",
            "-isystem", eigen_inc,
            str(src), "-o", str(tmp_cli),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)
        passed = (proc.returncode == 0) and (proc.stderr.strip() == "")
        return {
            "passed": passed,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[:400],
        }


def run_integrity_checks(expect_holdout_unexecuted: bool) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    ok_f, err_f = verify_sha256_manifest(WS / "frozen_nodalis_v2_sha256.txt", WS)
    ok_d, err_d = verify_sha256_manifest(WS / "inputs" / "DEV_SHA256SUMS.txt", WS / "inputs" / "dev")
    ok_h, err_h = verify_sha256_manifest(WS / "inputs" / "HOLDOUT_SHA256SUMS.txt", WS / "inputs" / "holdout")

    dev_cat = json.loads((WS / "inputs" / "dev_catalog.json").read_text(encoding="utf-8"))
    ho_cat = json.loads((WS / "inputs" / "holdout_catalog.json").read_text(encoding="utf-8"))
    prov = json.loads((WS / "inputs" / "PGLib_PROVENANCE.json").read_text(encoding="utf-8"))

    overlap = sorted(set(dev_cat["topology_families"]) & set(ho_cat["topology_families"]))
    no_overlap = (len(overlap) == 0)

    # Zero-hardcoding static audit
    from run_formal_gates import gate6_zero_hardcoding_audit
    g6 = gate6_zero_hardcoding_audit()

    ho_runs_exists = (WS / "results" / "holdout_runs.jsonl").exists()
    ho_verd_exists = (WS / "results" / "holdout_verdict.json").exists()
    prelock_clean = (not prov.get("holdout_executed", True)) and (not ho_runs_exists) and (not ho_verd_exists)

    details["frozen_sha256_ok"] = ok_f
    details["frozen_sha256_errors"] = err_f
    details["dev_sha256_ok"] = ok_d
    details["dev_sha256_errors"] = err_d
    details["holdout_sha256_ok"] = ok_h
    details["holdout_sha256_errors"] = err_h
    details["topology_family_overlap"] = overlap
    details["zero_hardcoding_ok"] = g6["passed"]
    details["zero_hardcoding_hits"] = g6["hits"]
    details["holdout_prelock_clean"] = prelock_clean

    all_ok = ok_f and ok_d and ok_h and no_overlap and g6["passed"]
    if expect_holdout_unexecuted:
        all_ok = all_ok and prelock_clean
    return all_ok, details


def run_self_test() -> int:
    print("=== NODALIS AC-OPF v2 PRE-LOCK SELF-TEST ===", flush=True)
    g1_ok, g1_det = run_integrity_checks(expect_holdout_unexecuted=True)

    # Formal gates (without overwriting frozen binaries!)
    from run_formal_gates import (
        gate2_check_derivatives,
        gate4_bit_determinism,
        gate5_infeasible_negative_controls,
    )
    g1_build = verify_zero_warning_compile_in_tmpdir()
    g2_deriv = gate2_check_derivatives()
    g4_det = gate4_bit_determinism()
    g5_neg = gate5_infeasible_negative_controls()

    # Small DEV sanity parity: nodalis_v2 vs ipopt_casadi_flat on case3_lmbd & case14_ieee via independent verifier
    from nodalis_wrapper import run_nodalis_v2
    from oss_solvers import run_ipopt_casadi
    parity_details = []
    parity_ok = True
    for fn in ("pglib_opf_case3_lmbd.m", "pglib_opf_case14_ieee.m", "pglib_opf_case30_ieee__sad.m"):
        mp = WS / "inputs" / "dev" / fn
        rn = run_nodalis_v2(mp, timeout_s=30.0)
        ri = run_ipopt_casadi(mp, warm_start=False, timeout_s=30.0)
        cn = rn["verifier"].get("obj_cost")
        ci = ri["verifier"].get("obj_cost")
        rel_gap = abs(cn - ci) / abs(ci) if (cn is not None and ci is not None) else 1.0
        ok = (
            rn["verifier"].get("certified_feasible")
            and ri["verifier"].get("certified_feasible")
            and rel_gap <= 1e-5
        )
        parity_ok = parity_ok and ok
        parity_details.append({
            "case": fn,
            "passed": ok,
            "nodalis_cost": cn,
            "ipopt_cost": ci,
            "rel_gap": rel_gap,
            "nodalis_solve_ms": rn["solve_time_ms"],
            "ipopt_solve_ms": ri["solve_time_ms"],
        })

    eval_ok, eval_errs = unit_test_evaluator()

    all_ok = g1_ok and g1_build["passed"] and g2_deriv["passed"] and g4_det["passed"] and g5_neg["passed"] and parity_ok and eval_ok
    report = {
        "mode": "self-test",
        "holdout_executed": False,
        "sota_status": "not_met (pre-lock)",
        "all_passed": all_ok,
        "integrity_and_anti_leakage": {"passed": g1_ok, "details": g1_det},
        "zero_warning_tmp_build": g1_build,
        "derivative_fd_check": g2_deriv,
        "bit_determinism_3x": g4_det,
        "infeasible_negative_controls": g5_neg,
        "small_dev_ipopt_parity": {"passed": parity_ok, "details": parity_details},
        "sota_evaluator_unit_tests": {"passed": eval_ok, "errors": eval_errs},
    }
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


def run_holdout_execution(timeout_s: float) -> int:
    print("=== NODALIS AC-OPF v2 ONE-SHOT UNSEEN HOLDOUT EXECUTION ===", flush=True)
    g1_ok, g1_det = run_integrity_checks(expect_holdout_unexecuted=False)
    if not g1_ok:
        print("FATAL: Integrity / SHA-256 / anti-leakage check FAILED before Holdout run!", file=sys.stderr)
        print(json.dumps(g1_det, indent=2), file=sys.stderr)
        return 2

    from run_formal_gates import (
        gate2_check_derivatives,
        gate4_bit_determinism,
        gate5_infeasible_negative_controls,
    )
    g2_ok = (
        verify_zero_warning_compile_in_tmpdir()["passed"]
        and gate2_check_derivatives()["passed"]
        and gate4_bit_determinism()["passed"]
        and gate5_infeasible_negative_controls()["passed"]
    )

    ho_cat = json.loads((WS / "inputs" / "holdout_catalog.json").read_text(encoding="utf-8"))
    cases = ho_cat["cases"]
    runs_path = WS / "results" / "holdout_runs.jsonl"
    verdict_path = WS / "results" / "holdout_verdict.json"

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with runs_path.open("w", encoding="utf-8") as fout:
        for c in cases:
            mp = WS / "inputs" / "holdout" / c["filename"]
            for s in HOLDOUT_SOLVERS:
                try:
                    proc = subprocess.run(
                        ["nice", "-n", "15", str(PYTHON), str(WORKER), s, str(mp), str(timeout_s)],
                        capture_output=True, text=True, timeout=timeout_s + 5.0, env=env,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        rec = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])
                    else:
                        rec = {
                            "solver": s, "case_name": c["case_name"],
                            "solver_status": f"PROC_EXIT_{proc.returncode}",
                            "solver_success": False, "iterations": 0,
                            "solve_time_ms": timeout_s * 1000.0, "total_wall_ms": timeout_s * 1000.0,
                            "verifier": {"certified_feasible": False, "reason": proc.stderr[-300:]},
                        }
                except subprocess.TimeoutExpired:
                    rec = {
                        "solver": s, "case_name": c["case_name"],
                        "solver_status": "HARD_TIMEOUT",
                        "solver_success": False, "iterations": 0,
                        "solve_time_ms": timeout_s * 1000.0, "total_wall_ms": timeout_s * 1000.0,
                        "verifier": {"certified_feasible": False, "reason": f"timeout {timeout_s}s"},
                    }
                rec["topology_family"] = c["topology_family"]
                rec["regime"] = c["regime"]
                rec["size_tier"] = c["size_tier"]
                rec["case_sha256"] = c["sha256"]
                fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fout.flush()
                records[(c["case_name"], s)] = rec

    # Best-known certified cost per Holdout case
    case_names = [c["case_name"] for c in cases]
    best_cost: Dict[str, float] = {}
    for cn in case_names:
        for s in HOLDOUT_SOLVERS:
            v = records[(cn, s)].get("verifier", {})
            if v.get("certified_feasible") and isinstance(v.get("obj_cost"), (int, float)):
                cost = float(v["obj_cost"])
                if cn not in best_cost or cost < best_cost[cn]:
                    best_cost[cn] = cost

    solver_metrics: Dict[str, Dict[str, Any]] = {}
    for s in HOLDOUT_SOLVERS:
        recs = [records[(cn, s)] for cn in case_names]
        n_cert = sum(1 for r in recs if r.get("verifier", {}).get("certified_feasible"))
        n_cert8 = sum(1 for r in recs if r.get("verifier", {}).get("certified_feasible_1e8"))
        fc = sum(1 for r in recs if r.get("solver_success") and not r.get("verifier", {}).get("certified_feasible"))
        gaps = []
        for r in recs:
            v = r.get("verifier", {})
            if v.get("certified_feasible") and r["case_name"] in best_cost:
                bc = best_cost[r["case_name"]]
                gaps.append((float(v["obj_cost"]) - bc) / max(abs(bc), 1e-12))
        solver_metrics[s] = {
            "n_total": len(recs),
            "certified_feasible_1e6": n_cert,
            "certified_feasible_1e8": n_cert8,
            "certified_rate": n_cert / len(recs),
            "false_convergence_count": fc,
            "sum_solve_ms": sum(float(r["solve_time_ms"]) for r in recs),
            "sum_total_wall_ms": sum(float(r["total_wall_ms"]) for r in recs),
            "optimality_gap_vs_best_certified": {
                "median": float(np.median(gaps)) if gaps else None,
                "p90": float(np.percentile(gaps, 90)) if gaps else None,
                "max": float(np.max(gaps)) if gaps else None,
            },
        }

    pairwise: Dict[str, Dict[str, Any]] = {}
    for idx_s, comp in enumerate(HOLDOUT_SOLVERS[1:]):
        ps_r, ts_r = [], []
        for cn in case_names:
            rn, rc = records[(cn, "nodalis_v2")], records[(cn, comp)]
            if rn.get("verifier", {}).get("certified_feasible") and rc.get("verifier", {}).get("certified_feasible"):
                ps_r.append(max(float(rc["solve_time_ms"]), 0.01) / max(float(rn["solve_time_ms"]), 0.01))
                ts_r.append(max(float(rc["total_wall_ms"]), 0.01) / max(float(rn["total_wall_ms"]), 0.01))
        pairwise[comp] = {
            "pure_solve_speedup_common_certified": gmean_bootstrap_ci(ps_r, BOOT_SEED + 100 + idx_s),
            "total_wall_speedup_common_certified": gmean_bootstrap_ci(ts_r, BOOT_SEED + 200 + idx_s),
        }

    verdict = evaluate_sota_verdict(g1_ok, g2_ok, solver_metrics, pairwise)
    full_out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_executed": True,
        "verdict": verdict,
        "solver_metrics": solver_metrics,
        "pairwise": pairwise,
        "integrity_details": g1_det,
    }
    verdict_path.write_text(json.dumps(full_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["sota_met"] else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--execute-holdout", action="store_true")
    ap.add_argument("--i-am-not-gemini-auditor", action="store_true")
    ap.add_argument("--confirm-24h-lock", action="store_true")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())
    elif args.execute_holdout:
        if not (args.i_am_not_gemini_auditor and args.confirm_24h_lock):
            print(
                "REFUSED: --execute-holdout requires BOTH --i-am-not-gemini-auditor AND --confirm-24h-lock.",
                file=sys.stderr,
            )
            sys.exit(2)
        sys.exit(run_holdout_execution(args.timeout))
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
