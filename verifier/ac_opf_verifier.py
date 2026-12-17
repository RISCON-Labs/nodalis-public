#!/usr/bin/env python3
"""
Independent Zero-Dependency AC-OPF Physics & Feasibility Verifier.

Parses official IEEE PES PGLib-OPF / MATPOWER v2 (.m) files directly using
only Python standard library (zero third-party solver or numeric dependencies),
and independently verifies any solver's primal solution (Vm, Va_rad, Pg_pu, Qg_pu)
against exact AC power flow equations, voltage/generator bounds, two-port
apparent power thermal limits at BOTH from/to ends, and branch angle-difference
limits.

Every solver (nodalis_v2 AND all external OSS competitors) is graded strictly
by this identical verifier.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BusData:
    idx: int
    bus_id: int
    bus_type: int
    pd_pu: float
    qd_pu: float
    gs_pu: float
    bs_pu: float
    vm_init: float
    va_init_rad: float
    vmax: float
    vmin: float


@dataclass(frozen=True)
class GenData:
    idx: int
    orig_idx: int
    bus: int
    bus_id: int
    pmin_pu: float
    pmax_pu: float
    qmin_pu: float
    qmax_pu: float
    pg_init_pu: float
    qg_init_pu: float
    c2_pu: float
    c1_pu: float
    c0: float
    c2_mw: float
    c1_mw: float


@dataclass(frozen=True)
class BranchData:
    idx: int
    orig_idx: int
    fbus: int
    tbus: int
    fbus_id: int
    tbus_id: int
    r: float
    x: float
    b: float
    tap: float
    shift_rad: float
    smax_pu: float
    has_angmin: bool
    has_angmax: bool
    angmin_rad: float
    angmax_rad: float
    g_ff: float
    b_ff: float
    g_ft: float
    b_ft: float
    g_tf: float
    b_tf: float
    g_tt: float
    b_tt: float


@dataclass(frozen=True)
class MatpowerCase:
    name: str
    base_mva: float
    buses: Tuple[BusData, ...]
    gens: Tuple[GenData, ...]
    branches: Tuple[BranchData, ...]
    ref_buses: Tuple[int, ...]
    bus_id_to_idx: Dict[int, int]
    n_bus_raw: int
    n_gen_raw: int
    n_branch_raw: int


def _strip_matlab_comments(text: str) -> str:
    out_lines: List[str] = []
    for line in text.splitlines():
        pos = line.find("%")
        if pos != -1:
            line = line[:pos]
        out_lines.append(line)
    return "\n".join(out_lines)


def _extract_matrix(text: str, name: str) -> List[List[float]]:
    pat = re.compile(rf"mpc\.{name}\s*=\s*\[(.*?)\]\s*;", re.S)
    m = pat.search(text)
    if not m:
        raise ValueError(f"Missing mpc.{name} matrix")
    body = m.group(1)
    rows: List[List[float]] = []
    for raw_row in re.split(r"[;\n]+", body):
        s = raw_row.strip()
        if not s:
            continue
        toks = re.split(r"[\s,]+", s)
        vals = [float(t) for t in toks if t]
        if vals:
            rows.append(vals)
    return rows


def _extract_scalar(text: str, name: str, default: float = 100.0) -> float:
    m = re.search(rf"mpc\.{name}\s*=\s*([0-9eE.+\-]+)", text)
    return float(m.group(1)) if m else default


def parse_matpower_m(path: str | Path, case_name: Optional[str] = None) -> MatpowerCase:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    clean = _strip_matlab_comments(raw)
    base_mva = _extract_scalar(clean, "baseMVA", 100.0)
    if not math.isfinite(base_mva) or base_mva <= 0.0:
        raise ValueError(f"Invalid baseMVA: {base_mva}")

    bus_rows = _extract_matrix(clean, "bus")
    gen_rows = _extract_matrix(clean, "gen")
    branch_rows = _extract_matrix(clean, "branch")
    gencost_rows = _extract_matrix(clean, "gencost")

    if len(gencost_rows) < len(gen_rows):
        raise ValueError(f"gencost rows ({len(gencost_rows)}) < gen rows ({len(gen_rows)})")

    bus_id_to_idx: Dict[int, int] = {}
    buses: List[BusData] = []
    for r in bus_rows:
        bid = int(round(r[0]))
        btype = int(round(r[1]))
        if btype == 4:
            continue
        idx = len(buses)
        bus_id_to_idx[bid] = idx
        buses.append(BusData(
            idx=idx,
            bus_id=bid,
            bus_type=btype,
            pd_pu=r[2] / base_mva,
            qd_pu=r[3] / base_mva,
            gs_pu=r[4] / base_mva,
            bs_pu=r[5] / base_mva,
            vm_init=r[7],
            va_init_rad=math.radians(r[8]),
            vmax=r[11],
            vmin=r[12],
        ))

    gens: List[GenData] = []
    for g_orig, r in enumerate(gen_rows):
        status = r[7]
        if status <= 0.0:
            continue
        bid = int(round(r[0]))
        if bid not in bus_id_to_idx:
            continue
        gc = gencost_rows[g_orig]
        model = int(round(gc[0]))
        if model != 2:
            raise ValueError(f"Unsupported gencost model {model} at gen {g_orig} (only model=2 polynomial)")
        ncoef = int(round(gc[3]))
        coefs = gc[4:4 + ncoef]
        c2 = 0.0
        c1 = 0.0
        c0 = 0.0
        if ncoef == 3:
            c2, c1, c0 = coefs[0], coefs[1], coefs[2]
        elif ncoef == 2:
            c1, c0 = coefs[0], coefs[1]
        elif ncoef == 1:
            c0 = coefs[0]
        elif ncoef == 0:
            pass
        else:
            raise ValueError(f"Unsupported polynomial ncoef={ncoef} at gen {g_orig}")
        gens.append(GenData(
            idx=len(gens),
            orig_idx=g_orig,
            bus=bus_id_to_idx[bid],
            bus_id=bid,
            pmin_pu=r[9] / base_mva,
            pmax_pu=r[8] / base_mva,
            qmin_pu=r[4] / base_mva,
            qmax_pu=r[3] / base_mva,
            pg_init_pu=r[1] / base_mva,
            qg_init_pu=r[2] / base_mva,
            c2_pu=c2 * base_mva * base_mva,
            c1_pu=c1 * base_mva,
            c0=c0,
            c2_mw=c2,
            c1_mw=c1,
        ))

    branches: List[BranchData] = []
    for l_orig, r in enumerate(branch_rows):
        status = r[10] if len(r) > 10 else 1.0
        if status <= 0.0:
            continue
        fb = int(round(r[0]))
        tb = int(round(r[1]))
        if fb not in bus_id_to_idx or tb not in bus_id_to_idx:
            continue
        br_r = r[2]
        br_x = r[3]
        br_b = r[4]
        rate_a = r[5]
        tap_raw = r[8] if len(r) > 8 else 0.0
        shift_deg = r[9] if len(r) > 9 else 0.0
        angmin_deg = r[11] if len(r) > 11 else -360.0
        angmax_deg = r[12] if len(r) > 12 else 360.0

        tap = 1.0 if tap_raw == 0.0 else tap_raw
        shift_rad = math.radians(shift_deg)
        denom = br_r * br_r + br_x * br_x
        if denom == 0.0:
            raise ValueError(f"Branch {l_orig} has zero impedance r=x=0")
        ys = complex(br_r / denom, -br_x / denom)
        t_c = complex(tap * math.cos(shift_rad), tap * math.sin(shift_rad))
        y_ff = (ys + complex(0.0, 0.5 * br_b)) / (tap * tap)
        y_ft = -ys / t_c.conjugate()
        y_tf = -ys / t_c
        y_tt = ys + complex(0.0, 0.5 * br_b)

        smax_pu = (rate_a / base_mva) if (rate_a > 0.0 and math.isfinite(rate_a)) else 0.0
        unconstrained = (angmin_deg == 0.0 and angmax_deg == 0.0)
        has_angmin = (not unconstrained) and (-360.0 < angmin_deg < 360.0)
        has_angmax = (not unconstrained) and (-360.0 < angmax_deg < 360.0)

        branches.append(BranchData(
            idx=len(branches),
            orig_idx=l_orig,
            fbus=bus_id_to_idx[fb],
            tbus=bus_id_to_idx[tb],
            fbus_id=fb,
            tbus_id=tb,
            r=br_r,
            x=br_x,
            b=br_b,
            tap=tap,
            shift_rad=shift_rad,
            smax_pu=smax_pu,
            has_angmin=has_angmin,
            has_angmax=has_angmax,
            angmin_rad=math.radians(angmin_deg) if has_angmin else -math.pi,
            angmax_rad=math.radians(angmax_deg) if has_angmax else math.pi,
            g_ff=y_ff.real,
            b_ff=y_ff.imag,
            g_ft=y_ft.real,
            b_ft=y_ft.imag,
            g_tf=y_tf.real,
            b_tf=y_tf.imag,
            g_tt=y_tt.real,
            b_tt=y_tt.imag,
        ))

    ref_buses = tuple(b.idx for b in buses if b.bus_type == 3)
    if not ref_buses and buses:
        ref_buses = (0,)

    return MatpowerCase(
        name=case_name or p.stem,
        base_mva=base_mva,
        buses=tuple(buses),
        gens=tuple(gens),
        branches=tuple(branches),
        ref_buses=ref_buses,
        bus_id_to_idx=bus_id_to_idx,
        n_bus_raw=len(bus_rows),
        n_gen_raw=len(gen_rows),
        n_branch_raw=len(branch_rows),
    )


def verify_solution(
    case: MatpowerCase,
    vm: Sequence[float],
    va_rad: Sequence[float],
    pg_pu: Sequence[float],
    qg_pu: Sequence[float],
    tol_strict: float = 1e-6,
    tol_tight: float = 1e-8,
) -> Dict[str, Any]:
    """
    Independently verify an AC-OPF solution in polar coordinates (Vm, Va_rad, Pg_pu, Qg_pu).
    Returns exact objective cost, all physical residual maxima, and certification flags.
    """
    nb = len(case.buses)
    ng = len(case.gens)

    if len(vm) != nb or len(va_rad) != nb or len(pg_pu) != ng or len(qg_pu) != ng:
        return {
            "valid_dims": False,
            "all_finite": False,
            "certified_feasible": False,
            "certified_feasible_1e8": False,
            "reason": f"dim mismatch: got vm={len(vm)}, va={len(va_rad)}, pg={len(pg_pu)}, qg={len(qg_pu)} vs nb={nb}, ng={ng}",
        }

    e = [0.0] * nb
    f = [0.0] * nb
    p_bal = [0.0] * nb
    q_bal = [0.0] * nb

    max_vm_viol = 0.0
    for i, b in enumerate(case.buses):
        vmi = float(vm[i])
        vai = float(va_rad[i])
        if not (math.isfinite(vmi) and math.isfinite(vai)):
            return {
                "valid_dims": True,
                "all_finite": False,
                "certified_feasible": False,
                "certified_feasible_1e8": False,
                "reason": f"non-finite voltage at bus {i}",
            }
        if vmi < 0.0:
            max_vm_viol = max(max_vm_viol, b.vmin - vmi)
        max_vm_viol = max(max_vm_viol, b.vmin - vmi, vmi - b.vmax)
        ei = vmi * math.cos(vai)
        fi = vmi * math.sin(vai)
        e[i] = ei
        f[i] = fi
        v2 = vmi * vmi
        # Shunt + load demand
        p_bal[i] = b.gs_pu * v2 + b.pd_pu
        q_bal[i] = -b.bs_pu * v2 + b.qd_pu

    obj_cost = 0.0
    max_pg_viol = 0.0
    max_qg_viol = 0.0
    for k, g in enumerate(case.gens):
        pgk = float(pg_pu[k])
        qgk = float(qg_pu[k])
        if not (math.isfinite(pgk) and math.isfinite(qgk)):
            return {
                "valid_dims": True,
                "all_finite": False,
                "certified_feasible": False,
                "certified_feasible_1e8": False,
                "reason": f"non-finite gen dispatch at gen {k}",
            }
        max_pg_viol = max(max_pg_viol, g.pmin_pu - pgk, pgk - g.pmax_pu)
        max_qg_viol = max(max_qg_viol, g.qmin_pu - qgk, qgk - g.qmax_pu)
        p_bal[g.bus] -= pgk
        q_bal[g.bus] -= qgk
        obj_cost += g.c2_pu * pgk * pgk + g.c1_pu * pgk + g.c0

    max_thermal_viol_pu = 0.0
    max_thermal_viol_rel = 0.0
    max_angle_viol_rad = 0.0

    for br in case.branches:
        i = br.fbus
        j = br.tbus
        ei, fi = e[i], f[i]
        ej, fj = e[j], f[j]
        vi2 = ei * ei + fi * fi
        vj2 = ej * ej + fj * fj
        cij = ei * ej + fi * fj
        sij = fi * ej - ei * fj

        pf = br.g_ff * vi2 + br.g_ft * cij + br.b_ft * sij
        qf = -br.b_ff * vi2 - br.b_ft * cij + br.g_ft * sij
        pt = br.g_tt * vj2 + br.g_tf * cij - br.b_tf * sij
        qt = -br.b_tt * vj2 - br.b_tf * cij - br.g_tf * sij

        p_bal[i] += pf
        q_bal[i] += qf
        p_bal[j] += pt
        q_bal[j] += qt

        if br.smax_pu > 0.0:
            sf = math.hypot(pf, qf)
            st = math.hypot(pt, qt)
            viol_pu = max(sf - br.smax_pu, st - br.smax_pu)
            if viol_pu > max_thermal_viol_pu:
                max_thermal_viol_pu = viol_pu
            viol_rel = viol_pu / br.smax_pu
            if viol_rel > max_thermal_viol_rel:
                max_thermal_viol_rel = viol_rel

        if br.has_angmin or br.has_angmax:
            dtheta = math.atan2(sij, cij)
            if br.has_angmin:
                v_lo = br.angmin_rad - dtheta
                if v_lo > max_angle_viol_rad:
                    max_angle_viol_rad = v_lo
            if br.has_angmax:
                v_hi = dtheta - br.angmax_rad
                if v_hi > max_angle_viol_rad:
                    max_angle_viol_rad = v_hi

    max_p_mismatch = max((abs(v) for v in p_bal), default=0.0)
    max_q_mismatch = max((abs(v) for v in q_bal), default=0.0)
    max_bound_viol = max(max_vm_viol, max_pg_viol, max_qg_viol)
    max_overall_viol = max(
        max_p_mismatch,
        max_q_mismatch,
        max_bound_viol,
        max_thermal_viol_pu,
        max_angle_viol_rad,
    )

    all_finite = math.isfinite(obj_cost) and math.isfinite(max_overall_viol)
    cert_strict = all_finite and (max_overall_viol <= tol_strict)
    cert_tight = all_finite and (max_overall_viol <= tol_tight)

    return {
        "valid_dims": True,
        "all_finite": all_finite,
        "obj_cost": obj_cost,
        "max_p_mismatch": max_p_mismatch,
        "max_q_mismatch": max_q_mismatch,
        "max_vm_viol": max_vm_viol,
        "max_pg_viol": max_pg_viol,
        "max_qg_viol": max_qg_viol,
        "max_bound_viol": max_bound_viol,
        "max_thermal_viol": max_thermal_viol_pu,
        "max_thermal_viol_rel": max_thermal_viol_rel,
        "max_angle_viol": max_angle_viol_rad,
        "max_overall_viol": max_overall_viol,
        "certified_feasible": cert_strict,
        "certified_feasible_1e8": cert_tight,
        "tol_strict": tol_strict,
        "tol_tight": tol_tight,
    }


def verify_rectangular_solution(
    case: MatpowerCase,
    e: Sequence[float],
    f: Sequence[float],
    pg_pu: Sequence[float],
    qg_pu: Sequence[float],
    tol_strict: float = 1e-6,
    tol_tight: float = 1e-8,
) -> Dict[str, Any]:
    vm = [math.hypot(float(ei), float(fi)) for ei, fi in zip(e, f)]
    va = [math.atan2(float(fi), float(ei)) for ei, fi in zip(e, f)]
    return verify_solution(case, vm, va, pg_pu, qg_pu, tol_strict=tol_strict, tol_tight=tol_tight)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: ac_opf_verifier.py <case.m> <solution.json>", file=sys.stderr)
        sys.exit(2)
    case = parse_matpower_m(sys.argv[1])
    sol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if "vm" in sol and "va_rad" in sol:
        rep = verify_solution(case, sol["vm"], sol["va_rad"], sol["pg_pu"], sol["qg_pu"])
    elif "e" in sol and "f" in sol:
        rep = verify_rectangular_solution(case, sol["e"], sol["f"], sol["pg_pu"], sol["qg_pu"])
    else:
        raise ValueError("solution.json must contain (vm, va_rad) or (e, f) plus (pg_pu, qg_pu)")
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep.get("certified_feasible") else 1)


if __name__ == "__main__":
    main()
