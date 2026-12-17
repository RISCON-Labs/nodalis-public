#!/usr/bin/env python3
"""
Official OSS AC-OPF baseline solvers for same-hardware apples-to-apples benchmarking:
  1. ipopt_casadi_flat    : CasADi + Ipopt (MUMPS) exact analytical sparse polar AC-OPF, flat start
  2. ipopt_casadi_dcwarm  : CasADi + Ipopt (MUMPS) exact analytical sparse polar AC-OPF, DC-OPF (HiGHS) warm start
  3. pandapower_pypower   : Official pandapower bundled PYPOWER MIPS AC-OPF (runopf)
  4. prior_aeo_v1         : Read-only execution of prior aeo-track-04 compiled C11 binary

All solvers are run with identical single-thread BLAS/OMP settings and verified by
verifier/ac_opf_verifier.py.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.optimize as sp_opt
import scipy.sparse as sp

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "verifier"))
from ac_opf_verifier import MatpowerCase, parse_matpower_m, verify_solution  # noqa: E402


def solve_dc_opf_highs(case: MatpowerCase) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Fast DC-OPF warm start using SciPy HiGHS (linearized power balance + branch angle/thermal limits).
    Returns (va_rad, pg_pu, elapsed_ms).
    """
    t0 = time.perf_counter()
    nb = len(case.buses)
    ng = len(case.gens)
    nl = len(case.branches)

    # Variables: [va (nb), pg (ng)]
    # Objective: linear approx c1*pg + c2*(pmin+pmax)*pg (since HiGHS is LP)
    c = np.zeros(nb + ng, dtype=np.float64)
    lb = np.full(nb + ng, -np.inf, dtype=np.float64)
    ub = np.full(nb + ng, np.inf, dtype=np.float64)
    for i in range(nb):
        lb[i] = -math.pi
        ub[i] = math.pi
    for r in case.ref_buses:
        lb[r] = 0.0
        ub[r] = 0.0
    for k, g in enumerate(case.gens):
        lb[nb + k] = g.pmin_pu
        ub[nb + k] = g.pmax_pu
        pmid = 0.5 * (g.pmin_pu + g.pmax_pu)
        c[nb + k] = g.c1_pu + 2.0 * g.c2_pu * pmid

    # Equality: B_dc * va - Cg * pg = -pd - gs - p_shift
    rows_eq: List[int] = []
    cols_eq: List[int] = []
    vals_eq: List[float] = []
    b_eq = np.array([-b.pd_pu - b.gs_pu for b in case.buses], dtype=np.float64)

    diag_b = np.zeros(nb, dtype=np.float64)
    # Also inequality: branch DC flows and angle diffs
    rows_ub: List[int] = []
    cols_ub: List[int] = []
    vals_ub: List[float] = []
    rhs_ub: List[float] = []
    ub_row = 0

    for br in case.branches:
        i, j = br.fbus, br.tbus
        # DC susceptance: b_dc = 1 / (x * tap)
        if abs(br.x) < 1e-12:
            continue
        b_ij = 1.0 / (br.x * br.tap)
        diag_b[i] += b_ij
        diag_b[j] += b_ij
        rows_eq.extend([i, j])
        cols_eq.extend([j, i])
        vals_eq.extend([-b_ij, -b_ij])
        p_sh = -b_ij * br.shift_rad
        b_eq[i] -= p_sh
        b_eq[j] += p_sh

        # Combined angle/thermal bound on (va_i - va_j)
        d_lo = -math.pi
        d_hi = math.pi
        if br.has_angmin:
            d_lo = max(d_lo, br.angmin_rad)
        if br.has_angmax:
            d_hi = min(d_hi, br.angmax_rad)
        if br.smax_pu > 0.0 and abs(b_ij) > 1e-12:
            # |b_ij * (va_i - va_j - shift)| <= smax
            lim = br.smax_pu / abs(b_ij)
            d_lo = max(d_lo, br.shift_rad - lim)
            d_hi = min(d_hi, br.shift_rad + lim)
        if d_hi < math.pi - 1e-6:
            rows_ub.extend([ub_row, ub_row])
            cols_ub.extend([i, j])
            vals_ub.extend([1.0, -1.0])
            rhs_ub.append(d_hi)
            ub_row += 1
        if d_lo > -math.pi + 1e-6:
            rows_ub.extend([ub_row, ub_row])
            cols_ub.extend([i, j])
            vals_ub.extend([-1.0, 1.0])
            rhs_ub.append(-d_lo)
            ub_row += 1

    for i in range(nb):
        rows_eq.append(i)
        cols_eq.append(i)
        vals_eq.append(diag_b[i])
    for k, g in enumerate(case.gens):
        rows_eq.append(g.bus)
        cols_eq.append(nb + k)
        vals_eq.append(-1.0)

    A_eq = sp.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(nb, nb + ng))
    A_ub = sp.csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(ub_row, nb + ng)) if ub_row > 0 else None
    b_ub_arr = np.array(rhs_ub, dtype=np.float64) if ub_row > 0 else None

    res = sp_opt.linprog(
        c, A_ub=A_ub, b_ub=b_ub_arr, A_eq=A_eq, b_eq=b_eq,
        bounds=list(zip(lb, ub)), method="highs",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res.success and res.x is not None:
        return res.x[:nb].copy(), res.x[nb:].copy(), elapsed_ms
    return None, None, elapsed_ms


def run_ipopt_casadi(
    m_path: str | Path,
    warm_start: bool = False,
    timeout_s: float = 120.0,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """
    Build and solve exact polar AC-OPF using CasADi SX + Ipopt (MUMPS).
    Returns both total_wall_ms (including parse + model build + solve) and
    solve_time_ms (pure Ipopt solve + warm-start time).
    """
    import casadi as ca

    t_total_0 = time.perf_counter()
    case = parse_matpower_m(m_path)
    nb = len(case.buses)
    ng = len(case.gens)
    nl = len(case.branches)

    # Decision variables: [va (nb), vm (nb), pg (ng), qg (ng)]
    va = ca.SX.sym("va", nb)
    vm = ca.SX.sym("vm", nb)
    pg = ca.SX.sym("pg", ng)
    qg = ca.SX.sym("qg", ng)
    x = ca.vertcat(va, vm, pg, qg)

    # Variable bounds
    lbx = np.empty(2 * nb + 2 * ng, dtype=np.float64)
    ubx = np.empty(2 * nb + 2 * ng, dtype=np.float64)
    for i, b in enumerate(case.buses):
        lbx[i] = -2.0 * math.pi
        ubx[i] = 2.0 * math.pi
        lbx[nb + i] = b.vmin
        ubx[nb + i] = b.vmax
    for r in case.ref_buses:
        lbx[r] = 0.0
        ubx[r] = 0.0
    for k, g in enumerate(case.gens):
        lbx[2 * nb + k] = g.pmin_pu
        ubx[2 * nb + k] = g.pmax_pu
        lbx[2 * nb + ng + k] = g.qmin_pu
        ubx[2 * nb + ng + k] = g.qmax_pu

    # Objective
    obj_terms = []
    for k, g in enumerate(case.gens):
        pk = pg[k]
        obj_terms.append(g.c2_pu * pk * pk + g.c1_pu * pk + g.c0)
    f_expr = ca.sum1(ca.vertcat(*obj_terms)) if obj_terms else ca.SX(0.0)

    # Nodal power balance accumulators (using sparse list of terms per bus)
    p_terms: List[List[Any]] = [[b.gs_pu * vm[i] * vm[i] + b.pd_pu] for i, b in enumerate(case.buses)]
    q_terms: List[List[Any]] = [[-b.bs_pu * vm[i] * vm[i] + b.qd_pu] for i, b in enumerate(case.buses)]

    for k, g in enumerate(case.gens):
        p_terms[g.bus].append(-pg[k])
        q_terms[g.bus].append(-qg[k])

    ineq_exprs: List[Any] = []
    ineq_lb: List[float] = []
    ineq_ub: List[float] = []

    for br in case.branches:
        i = br.fbus
        j = br.tbus
        vi = vm[i]
        vj = vm[j]
        vi2 = vi * vi
        vj2 = vj * vj
        dth = va[i] - va[j]
        c_ij = vi * vj * ca.cos(dth)
        s_ij = vi * vj * ca.sin(dth)

        pf = br.g_ff * vi2 + br.g_ft * c_ij + br.b_ft * s_ij
        qf = -br.b_ff * vi2 - br.b_ft * c_ij + br.g_ft * s_ij
        pt = br.g_tt * vj2 + br.g_tf * c_ij - br.b_tf * s_ij
        qt = -br.b_tt * vj2 - br.b_tf * c_ij - br.g_tf * s_ij

        p_terms[i].append(pf)
        q_terms[i].append(qf)
        p_terms[j].append(pt)
        q_terms[j].append(qt)

        if br.smax_pu > 0.0:
            smax2 = br.smax_pu * br.smax_pu
            ineq_exprs.append(pf * pf + qf * qf)
            ineq_lb.append(-np.inf)
            ineq_ub.append(smax2)
            ineq_exprs.append(pt * pt + qt * qt)
            ineq_lb.append(-np.inf)
            ineq_ub.append(smax2)

        if br.has_angmin or br.has_angmax:
            ineq_exprs.append(dth)
            ineq_lb.append(br.angmin_rad if br.has_angmin else -np.inf)
            ineq_ub.append(br.angmax_rad if br.has_angmax else np.inf)

    g_p = [ca.sum1(ca.vertcat(*terms)) for terms in p_terms]
    g_q = [ca.sum1(ca.vertcat(*terms)) for terms in q_terms]
    g_expr = ca.vertcat(*(g_p + g_q + ineq_exprs))
    lbg = np.concatenate([np.zeros(2 * nb), np.array(ineq_lb, dtype=np.float64)])
    ubg = np.concatenate([np.zeros(2 * nb), np.array(ineq_ub, dtype=np.float64)])

    opts = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": tol,
        "ipopt.constr_viol_tol": min(tol, 1e-8),
        "ipopt.acceptable_tol": 1e-6,
        "ipopt.acceptable_constr_viol_tol": 1e-6,
        "ipopt.max_iter": 500,
        "ipopt.max_wall_time": float(timeout_s),
        "ipopt.linear_solver": "mumps",
    }
    t_build_0 = time.perf_counter()
    solver = ca.nlpsol("ipopt_acopf", "ipopt", {"x": x, "f": f_expr, "g": g_expr}, opts)
    build_ms = (time.perf_counter() - t_build_0) * 1000.0

    # Initial point
    x0 = np.zeros(2 * nb + 2 * ng, dtype=np.float64)
    for i, b in enumerate(case.buses):
        x0[i] = 0.0
        x0[nb + i] = 0.5 * (b.vmin + b.vmax)
    for k, g in enumerate(case.gens):
        x0[2 * nb + k] = 0.5 * (g.pmin_pu + g.pmax_pu)
        x0[2 * nb + ng + k] = 0.5 * (g.qmin_pu + g.qmax_pu)

    dc_ms = 0.0
    dc_ok = False
    if warm_start:
        va_dc, pg_dc, dc_ms = solve_dc_opf_highs(case)
        if va_dc is not None and pg_dc is not None:
            x0[:nb] = va_dc
            x0[2 * nb:2 * nb + ng] = pg_dc
            dc_ok = True

    t_solve_0 = time.perf_counter()
    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    ipopt_call_ms = (time.perf_counter() - t_solve_0) * 1000.0
    total_wall_ms = (time.perf_counter() - t_total_0) * 1000.0

    stats = solver.stats()
    ret_status = str(stats.get("return_status", "UNKNOWN"))
    success = bool(stats.get("success", False))
    iters = int(stats.get("iter_count", 0))
    ipopt_internal_wall_ms = float(stats.get("t_wall_total", ipopt_call_ms / 1000.0)) * 1000.0

    x_sol = np.array(sol["x"]).ravel()
    va_sol = x_sol[:nb]
    vm_sol = x_sol[nb:2 * nb]
    pg_sol = x_sol[2 * nb:2 * nb + ng]
    qg_sol = x_sol[2 * nb + ng:2 * nb + 2 * ng]

    ver = verify_solution(case, vm_sol, va_sol, pg_sol, qg_sol)
    return {
        "solver": "ipopt_casadi_dcwarm" if warm_start else "ipopt_casadi_flat",
        "case_name": case.name,
        "nb": nb,
        "ng": ng,
        "nl": nl,
        "solver_status": ret_status,
        "solver_success": success,
        "iterations": iters,
        "dc_warm_ok": dc_ok,
        "dc_warm_ms": dc_ms,
        "casadi_build_ms": build_ms,
        "solve_time_ms": dc_ms + ipopt_call_ms,
        "ipopt_only_ms": ipopt_call_ms,
        "ipopt_internal_wall_ms": ipopt_internal_wall_ms,
        "total_wall_ms": total_wall_ms,
        "verifier": ver,
    }


def run_pandapower_pypower(m_path: str | Path, timeout_s: float = 120.0) -> Dict[str, Any]:
    """
    Run official pandapower's bundled PYPOWER MIPS AC-OPF (pandapower.pypower.runopf)
    directly on the parsed MATPOWER case matrices (avoiding pandapower.from_mpc
    conversion losses while using official pandapower/PYPOWER MIPS solver).
    """
    from pandapower.pypower.opf import opf as runopf
    from pandapower.pypower.ppoption import ppoption

    t_total_0 = time.perf_counter()
    case = parse_matpower_m(m_path)
    nb = len(case.buses)
    ng = len(case.gens)
    nl = len(case.branches)

    # Build exact pandapower/PYPOWER ppc dict (0-indexed bus IDs, matching pandapower internal convention)
    from pandapower.pypower import idx_brch, idx_bus, idx_gen
    bus = np.zeros((nb, idx_bus.bus_cols), dtype=np.float64)
    for i, b in enumerate(case.buses):
        bus[i, 0] = i
        bus[i, 1] = b.bus_type
        bus[i, 2] = b.pd_pu * case.base_mva
        bus[i, 3] = b.qd_pu * case.base_mva
        bus[i, 4] = b.gs_pu * case.base_mva
        bus[i, 5] = b.bs_pu * case.base_mva
        bus[i, 6] = 1.0
        bus[i, 7] = b.vm_init
        bus[i, 8] = math.degrees(b.va_init_rad)
        bus[i, 9] = 100.0
        bus[i, 10] = 1.0
        bus[i, 11] = b.vmax
        bus[i, 12] = b.vmin

    gen = np.zeros((ng, idx_gen.gen_cols), dtype=np.float64)
    gencost = np.zeros((ng, 7), dtype=np.float64)
    for k, g in enumerate(case.gens):
        gen[k, 0] = g.bus
        gen[k, 1] = g.pg_init_pu * case.base_mva
        gen[k, 2] = g.qg_init_pu * case.base_mva
        gen[k, 3] = g.qmax_pu * case.base_mva
        gen[k, 4] = g.qmin_pu * case.base_mva
        gen[k, 5] = 1.0
        gen[k, 6] = case.base_mva
        gen[k, 7] = 1.0
        gen[k, 8] = g.pmax_pu * case.base_mva
        gen[k, 9] = g.pmin_pu * case.base_mva
        gencost[k, 0] = 2.0
        gencost[k, 3] = 3.0
        gencost[k, 4] = g.c2_mw
        gencost[k, 5] = g.c1_mw
        gencost[k, 6] = g.c0

    branch = np.zeros((nl, idx_brch.branch_cols), dtype=np.float64)
    for l, br in enumerate(case.branches):
        branch[l, 0] = br.fbus
        branch[l, 1] = br.tbus
        branch[l, 2] = br.r
        branch[l, 3] = br.x
        branch[l, 4] = br.b
        branch[l, 5] = br.smax_pu * case.base_mva
        branch[l, 8] = br.tap
        branch[l, 9] = math.degrees(br.shift_rad)
        branch[l, 10] = 1.0
        branch[l, 11] = math.degrees(br.angmin_rad) if br.has_angmin else -360.0
        branch[l, 12] = math.degrees(br.angmax_rad) if br.has_angmax else 360.0

    ppc = {
        "version": "2",
        "baseMVA": case.base_mva,
        "bus": bus,
        "gen": gen,
        "branch": branch,
        "gencost": gencost,
    }
    ppopt = ppoption(
        VERBOSE=0,
        OUT_ALL=0,
        PF_DC=False,
        INIT="flat",
        OPF_FLOW_LIM=0,  # apparent power MVA |S| <= rateA (exact MATPOWER/PGLib)
        OPF_ALG=560,     # PYPOWER MIPS (PDIPM)
        OPF_VIOLATION=1e-7,
        PDIPM_FEASTOL=1e-7,
        PDIPM_GRADTOL=1e-6,
        PDIPM_COMPTOL=1e-7,
        PDIPM_COSTTOL=1e-7,
        PDIPM_MAX_IT=200,
    )

    t_solve_0 = time.perf_counter()
    try:
        res = runopf(ppc, ppopt)
        solve_ms = (time.perf_counter() - t_solve_0) * 1000.0
        total_wall_ms = (time.perf_counter() - t_total_0) * 1000.0
        success = bool(res.get("success", False))
        vm_sol = res["bus"][:, 7]
        va_sol = np.radians(res["bus"][:, 8])
        pg_sol = res["gen"][:, 1] / case.base_mva
        qg_sol = res["gen"][:, 2] / case.base_mva
        iters = int(res.get("raw", {}).get("output", {}).get("iterations", 0)) if isinstance(res.get("raw"), dict) else 0
        ver = verify_solution(case, vm_sol, va_sol, pg_sol, qg_sol)
        return {
            "solver": "pandapower_pypower",
            "case_name": case.name,
            "nb": nb,
            "ng": ng,
            "nl": nl,
            "solver_status": "CONVERGED" if success else "FAILED",
            "solver_success": success,
            "iterations": iters,
            "solve_time_ms": solve_ms,
            "total_wall_ms": total_wall_ms,
            "verifier": ver,
        }
    except Exception as exc:
        solve_ms = (time.perf_counter() - t_solve_0) * 1000.0
        total_wall_ms = (time.perf_counter() - t_total_0) * 1000.0
        return {
            "solver": "pandapower_pypower",
            "case_name": case.name,
            "nb": nb,
            "ng": ng,
            "nl": nl,
            "solver_status": f"ERROR:{type(exc).__name__}",
            "solver_success": False,
            "iterations": 0,
            "solve_time_ms": solve_ms,
            "total_wall_ms": total_wall_ms,
            "verifier": {"certified_feasible": False, "reason": str(exc)[:200]},
        }


if __name__ == "__main__":
    # Quick smoke test on case3_lmbd, case14_ieee, case118_ieee
    smoke_cases = [
        WS / "inputs" / "dev" / "pglib_opf_case3_lmbd.m",
        WS / "inputs" / "dev" / "pglib_opf_case14_ieee.m",
        WS / "inputs" / "dev" / "pglib_opf_case118_ieee.m",
    ]
    for cp in smoke_cases:
        print(f"=== {cp.stem} ===")
        for fn in (
            lambda p: run_ipopt_casadi(p, warm_start=False),
            lambda p: run_ipopt_casadi(p, warm_start=True),
            run_pandapower_pypower,
        ):
            r = fn(cp)
            v = r["verifier"]
            print(
                f"  {r['solver']:20s} ok={str(r['solver_success']):5s} "
                f"cert={str(v.get('certified_feasible')):5s} "
                f"cost={v.get('obj_cost')!s:14s} "
                f"it={r['iterations']:3d} "
                f"solve_ms={r['solve_time_ms']:8.2f} "
                f"tot_ms={r['total_wall_ms']:8.2f} "
                f"max_viol={v.get('max_overall_viol', v.get('max_p_mismatch'))}"
            )
