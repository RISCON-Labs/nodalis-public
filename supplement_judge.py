#!/usr/bin/env python3
"""Nodalis AC-OPF v3(frozen v3 release) 홀드아웃 채점의 보완 판정 (채점 전에 고정).

v2 판(nodalis/supplement_judge.py)과 다른 점은 하나다. 잠긴 채점기는 기록을 자기 키 "nodalis_v2"로 묶지만,
실행 기록의 "solver" 칸은 엔진이 정상으로 끝나면 래퍼가 적은 "nodalis_v3", 실패하면 채점기가 적은 "nodalis_v2"다.
그래서 읽을 때 "nodalis_v3"을 "nodalis_v2"로 바꿔 같은 엔진으로 센다(SOLVER_ALIAS). 계산식과 기준은 v2 판과 같다.


잠긴 채점기(grade_nodalis_lock.py)가 남긴 실행 기록(holdout_runs.jsonl)에서
  S0  잠긴 판정의 독립 재계산(G3~G7)과 판정 파일의 일치
  S1  후보 시간을 래퍼가 밖에서 잰 capi_wall_ms로 바꾼 속도 관문(G6', G7')
  S3  실행 기록의 완결성(36건 x 4풀이기)
을 계산한다. 보고용 수치(공통 인증 건수, 토폴로지 단위 재표집, 자기 보고와 바깥 시간의 비)는
판정에 넣지 않는다. numpy가 필요하므로 꾸러미의 work/.venv 파이썬으로 돌린다.
"""
import argparse
import json
import math
import sys

import numpy as np

N_BOOT = 10000
BOOT_SEED = 20261205
SOLVERS = ["nodalis_v2", "ipopt_casadi_flat", "ipopt_casadi_dcwarm", "pandapower_pypower"]
OSS = SOLVERS[1:]
SOLVER_ALIAS = {"nodalis_v3": "nodalis_v2"}


def gmean_ci(ratios, seed):
    if not ratios:
        return {"n": 0, "gmean": None, "ci95_lo": None, "ci95_hi": None}
    log_r = np.log(np.asarray(ratios, dtype=np.float64))
    n = len(log_r)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = np.mean(log_r[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": n, "gmean": math.exp(float(np.mean(log_r))),
            "ci95_lo": math.exp(float(lo)), "ci95_hi": math.exp(float(hi))}


def cluster_ci(pairs, seed):
    """pairs: [(family, ratio)]. 토폴로지 계열을 단위로 재표집한다(보고용)."""
    fams = sorted({f for f, _ in pairs})
    if not fams:
        return {"n_families": 0, "ci95_lo": None, "ci95_hi": None}
    by = {f: [math.log(r) for ff, r in pairs if ff == f] for f in fams}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(fams), size=len(fams))
        vals = [v for i in pick for v in by[fams[i]]]
        out.append(sum(vals) / len(vals))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"n_families": len(fams), "ci95_lo": math.exp(float(lo)), "ci95_hi": math.exp(float(hi))}


def cert(r):
    return bool(r.get("verifier", {}).get("certified_feasible"))


def analyze(rows, case_names):
    rec = {}
    for r in rows:
        s = SOLVER_ALIAS.get(r.get("solver"), r.get("solver"))
        if s in SOLVERS:
            if (r["case_name"], s) in rec:
                raise SystemExit(f"중복 기록: {r['case_name']} {s}")
            rec[(r["case_name"], s)] = r
    missing = [(c, s) for c in case_names for s in SOLVERS if (c, s) not in rec]
    s3 = {"expected_records": len(case_names) * len(SOLVERS), "found": len(rec),
          "missing": missing[:8], "passed": not missing and len(rec) == len(case_names) * len(SOLVERS)}
    if missing:
        return {"S3_completeness": s3}

    best = {}
    for c in case_names:
        for s in SOLVERS:
            v = rec[(c, s)].get("verifier", {})
            if v.get("certified_feasible") and isinstance(v.get("obj_cost"), (int, float)):
                best[c] = min(best.get(c, float("inf")), float(v["obj_cost"]))

    metrics = {}
    for s in SOLVERS:
        rs = [rec[(c, s)] for c in case_names]
        n_cert = sum(1 for r in rs if cert(r))
        gaps = [(float(r["verifier"]["obj_cost"]) - best[r["case_name"]]) / max(abs(best[r["case_name"]]), 1e-12)
                for r in rs if cert(r) and r["case_name"] in best]
        metrics[s] = {
            "certified": n_cert, "certified_rate": n_cert / len(rs),
            "false_convergence_count": sum(1 for r in rs if r.get("solver_success") and not cert(r)),
            "gap_median": float(np.median(gaps)) if gaps else None,
            "gap_p90": float(np.percentile(gaps, 90)) if gaps else None,
            "timeouts_or_proc_exit": sum(1 for r in rs if str(r.get("solver_status", "")).startswith(("PROC_EXIT", "TIMEOUT"))),
        }

    locked, ext, report = {}, {}, {}
    for i, comp in enumerate(OSS):
        ps, ts, ps_x, ts_x, fam = [], [], [], [], []
        for c in case_names:
            rn, rc = rec[(c, "nodalis_v2")], rec[(c, comp)]
            if cert(rn) and cert(rc):
                ps.append(max(float(rc["solve_time_ms"]), 0.01) / max(float(rn["solve_time_ms"]), 0.01))
                ts.append(max(float(rc["total_wall_ms"]), 0.01) / max(float(rn["total_wall_ms"]), 0.01))
                capi = rn.get("capi_wall_ms")
                if isinstance(capi, (int, float)) and capi > 0:
                    ps_x.append(max(float(rc["solve_time_ms"]), 0.01) / max(float(capi), 0.01))
                    ts_x.append(max(float(rc["total_wall_ms"]), 0.01) / max(float(capi), 0.01))
                    fam.append(rn.get("topology_family") or c)
        locked[comp] = {"pure": gmean_ci(ps, BOOT_SEED + 100 + i), "total": gmean_ci(ts, BOOT_SEED + 200 + i)}
        ext[comp] = {"pure_ext": gmean_ci(ps_x, BOOT_SEED + 100 + i), "total_ext": gmean_ci(ts_x, BOOT_SEED + 200 + i),
                     "n_common": len(ps), "n_with_capi": len(ps_x)}
        report[comp] = {"n_common_certified": len(ps), "n_below_12": len(ps) < 12,
                        "family_cluster_pure_ext": cluster_ci(list(zip(fam, ps_x)), BOOT_SEED + 300 + i),
                        "family_cluster_total_ext": cluster_ci(list(zip(fam, ts_x)), BOOT_SEED + 400 + i)}

    nv = metrics["nodalis_v2"]
    oss_max = max(metrics[s]["certified_rate"] for s in OSS)
    gates = {
        "G3": nv["certified_rate"] >= oss_max - 1e-12 and nv["certified_rate"] >= 0.90,
        "G4": nv["false_convergence_count"] == 0,
        "G5": nv["gap_median"] is not None and nv["gap_median"] <= 1e-5 and nv["gap_p90"] <= 1e-4,
        "G6": all(locked[c]["pure"]["ci95_lo"] is not None and locked[c]["pure"]["ci95_lo"] > 1.0 for c in OSS),
        "G7": all(locked[c]["total"]["ci95_lo"] is not None and locked[c]["total"]["ci95_lo"] > 1.0 for c in OSS),
    }
    s1 = {
        "G6_ext": all(ext[c]["pure_ext"]["ci95_lo"] is not None and ext[c]["pure_ext"]["ci95_lo"] > 1.0
                      and ext[c]["n_with_capi"] == ext[c]["n_common"] for c in OSS),
        "G7_ext": all(ext[c]["total_ext"]["ci95_lo"] is not None and ext[c]["total_ext"]["ci95_lo"] > 1.0
                      and ext[c]["n_with_capi"] == ext[c]["n_common"] for c in OSS),
    }
    s1["passed"] = s1["G6_ext"] and s1["G7_ext"]
    ratios = [float(rec[(c, "nodalis_v2")]["capi_wall_ms"]) / max(float(rec[(c, "nodalis_v2")]["total_wall_ms"]), 1e-9)
              for c in case_names if isinstance(rec[(c, "nodalis_v2")].get("capi_wall_ms"), (int, float))]
    report["capi_over_self_total"] = {"n": len(ratios), "median": float(np.median(ratios)) if ratios else None,
                                      "max": float(np.max(ratios)) if ratios else None}
    report["boundary"] = {"nodalis_rate": nv["certified_rate"], "oss_max_rate": oss_max,
                          "rate_equals_oss_max": abs(nv["certified_rate"] - oss_max) < 1e-12,
                          "rate_is_33_of_36": nv["certified"] == 33}
    return {"S3_completeness": s3, "metrics": metrics, "recomputed_gates": gates, "locked_pairwise": locked,
            "S1_external_time": s1, "external_pairwise": ext, "report_only": report}


def compare_with_verdict(res, verdict):
    """S0: 독립 재계산이 판정 파일과 같은가."""
    v = verdict.get("verdict", {})
    diffs = []
    vg = v.get("gates", {})
    name_map = {"G3": ("g3", "G3"), "G4": ("g4", "G4"), "G5": ("g5", "G5"), "G6": ("g6", "G6"), "G7": ("g7", "G7")}
    for g, val in res["recomputed_gates"].items():
        found = None
        for k, vv in vg.items():
            if k.lower().startswith(name_map[g][0]):
                found = vv if isinstance(vv, bool) else (vv.get("passed") if isinstance(vv, dict) else None)
        if found is None:
            diffs.append(f"{g}: 판정 파일에서 관문 값을 찾지 못함")
        elif bool(found) != bool(val):
            diffs.append(f"{g}: 재계산 {val} != 판정 파일 {found}")
    pw = verdict.get("pairwise", {})
    for c in OSS:
        for mine, theirs in (("pure", "pure_solve_speedup_common_certified"), ("total", "total_wall_speedup_common_certified")):
            a = res["locked_pairwise"][c][mine]["ci95_lo"]
            b = (pw.get(c, {}).get(theirs) or {}).get("ci95_lo")
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9 * max(1.0, abs(b))):
                diffs.append(f"{c}.{mine}.ci95_lo: 재계산 {a} != 판정 파일 {b}")
    sm = verdict.get("solver_metrics", {})
    for s in SOLVERS:
        a = res["metrics"][s]["certified"]
        b = sm.get(s, {}).get("certified_feasible_1e6")
        if a != b:
            diffs.append(f"{s}.certified: 재계산 {a} != 판정 파일 {b}")
    return {"passed": not diffs, "diffs": diffs}


def final(locked_met, s0, s1, s3, manual_ok):
    if locked_met is False:
        return "not_met"
    if locked_met is True and s0 and s1 and s3 and manual_ok:
        return "achieved"
    return "inconclusive"


def self_test():
    def row(case, solver, ok, solve, total, capi=None, cost=100.0, fam="f"):
        r = {"case_name": case, "solver": solver, "solver_success": ok, "solver_status": "OK",
             "solve_time_ms": solve, "total_wall_ms": total, "topology_family": fam,
             "verifier": {"certified_feasible": ok, "obj_cost": cost}}
        if capi is not None:
            r["capi_wall_ms"] = capi
        return r
    cases = [f"c{i}" for i in range(12)]
    def build(capi_mult, cand_ok=True):
        rows = []
        for i, c in enumerate(cases):
            rows.append(row(c, "nodalis_v2", cand_ok, 1.0, 1.5, 1.5 * capi_mult, fam=f"f{i % 4}"))
            for s in OSS:
                rows.append(row(c, s, True, 10.0 + i, 20.0 + i, fam=f"f{i % 4}"))
        return rows
    a = analyze(build(1.1), cases)
    assert a["S3_completeness"]["passed"] and a["S1_external_time"]["passed"] and all(a["recomputed_gates"].values())
    b = analyze(build(40.0), cases)          # 바깥 시간이 훨씬 길면 S1 실패
    assert all(b["recomputed_gates"].values()) and not b["S1_external_time"]["passed"]
    c = analyze(build(1.1, cand_ok=False), cases)   # 후보 인증 0건이면 G3 실패
    assert not c["recomputed_gates"]["G3"]
    d = analyze(build(1.1)[:-1], cases)      # 기록 하나 빠지면 S3 실패
    assert not d["S3_completeness"]["passed"]
    assert final(False, True, True, True, True) == "not_met"
    assert final(True, True, True, True, True) == "achieved"
    assert final(True, True, False, True, True) == "inconclusive"
    assert final(True, False, True, True, True) == "inconclusive"
    assert final(None, True, True, True, True) == "inconclusive"
    v = {"verdict": {"gates": {"g3_x": True, "g4_x": True, "g5_x": True, "g6_x": True, "g7_x": False}},
         "pairwise": {}, "solver_metrics": {}}
    assert not compare_with_verdict(a, v)["passed"]
    print("self-test OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--catalog")
    ap.add_argument("--verdict")
    ap.add_argument("--manual-ok", choices=["yes", "no"], default="no",
                    help="채점 전 점검 S2·S4·S5·S6·S7이 모두 통과했는가(감사자가 기록에서 확인)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    rows = [json.loads(l) for l in open(a.runs, encoding="utf-8") if l.strip()]
    cat = json.load(open(a.catalog, encoding="utf-8"))
    case_names = [c["case_name"] for c in cat["cases"]]
    res = analyze(rows, case_names)
    out = {"runs": a.runs, "n_cases": len(case_names), **res}
    if a.verdict:
        vd = json.load(open(a.verdict, encoding="utf-8"))
        locked_met = vd.get("verdict", {}).get("sota_met")
        s0 = compare_with_verdict(res, vd) if "recomputed_gates" in res else {"passed": False, "diffs": ["기록 불완전"]}
        out["S0_recompute_matches_verdict"] = s0
        out["locked_sota_met"] = locked_met
        out["locked_failed_gates"] = vd.get("verdict", {}).get("failed_gates")
        out["manual_checks_ok"] = a.manual_ok == "yes"
        out["final"] = final(locked_met, s0["passed"], res.get("S1_external_time", {}).get("passed", False),
                             res["S3_completeness"]["passed"], a.manual_ok == "yes")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
