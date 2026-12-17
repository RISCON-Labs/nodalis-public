#!/usr/bin/env python3
"""
Formal Engineering Gate Suite for nodalis_opf_v2.
Verifies:
  1. Zero-warning -O3 -Wall -Wextra -Werror build (both CLI and C-ABI dylib)
  2. Exact analytical sparse Jacobian & Hessian finite-difference verification
  3. AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined) clean run
  4. 3x bit-level determinism check (max_diff == 0.0, exact IEEE-754 bit identity)
  5. Physically infeasible negative controls (5 distinct classes -> 100% rejected)
  6. Zero hardcoding / zero Holdout token static audit on engine/
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SRC = WS / "engine" / "src" / "nodalis_opf.cpp"
BUILD = WS / "engine" / "build"
CLI = BUILD / "nodalis_opf_v2"
LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
DYLIB = BUILD / f"libnodalis_opf_v3{LIB_EXT}"
ASAN_BIN = WS / "work" / "nodalis_opf_v3_asan"

def _detect_eigen_inc() -> str:
    env = os.environ.get("EIGEN_INC")
    if env and Path(env).is_dir():
        return env
    for cand in (
        "/usr/include/eigen3",
        "/usr/local/include/eigen3",
        str(Path(sys.prefix) / "include" / "eigen3"),
    ):
        if Path(cand).is_dir():
            return cand
    try:
        brew = subprocess.run(["brew", "--prefix", "eigen"], capture_output=True, text=True, check=False)
        if brew.returncode == 0:
            cand = str(Path(brew.stdout.strip()) / "include" / "eigen3")
            if Path(cand).is_dir():
                return cand
    except FileNotFoundError:
        pass
    return "/usr/include/eigen3"

def _detect_cxx() -> str:
    return os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"

EIGEN_INC = _detect_eigen_inc()
CXX = _detect_cxx()
ARCH_FLAG = "-mcpu=native" if sys.platform == "darwin" else "-march=native"

sys.path.insert(0, str(WS / "engine"))
sys.path.insert(0, str(WS / "verifier"))


def gate1_zero_warning_build() -> dict:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd_cli = [
        CXX, "-std=c++17", "-O3", ARCH_FLAG,
        "-Wall", "-Wextra", "-Werror",
        "-isystem", EIGEN_INC,
        str(SRC), "-o", str(CLI),
    ]
    cmd_lib = [
        CXX, "-std=c++17", "-O3", ARCH_FLAG,
        "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-DNODALIS_BUILD_LIB",
        "-isystem", EIGEN_INC,
        str(SRC), "-o", str(DYLIB),
    ]
    p1 = subprocess.run(cmd_cli, capture_output=True, text=True)
    p2 = subprocess.run(cmd_lib, capture_output=True, text=True)
    ok = (p1.returncode == 0 and p2.returncode == 0 and not p1.stderr.strip() and not p2.stderr.strip())
    return {
        "passed": ok,
        "cli_rc": p1.returncode,
        "dylib_rc": p2.returncode,
        "stderr": (p1.stderr + p2.stderr).strip(),
    }


def gate2_check_derivatives() -> dict:
    cases = ["pglib_opf_case14_ieee.m", "pglib_opf_case30_ieee.m", "pglib_opf_case118_ieee.m"]
    details = []
    all_ok = True
    for fn in cases:
        p = subprocess.run([str(CLI), str(WS / "inputs/dev" / fn), "--check-derivs"], capture_output=True, text=True)
        ok = (p.returncode == 0)
        all_ok = all_ok and ok
        details.append({"case": fn, "passed": ok, "output": p.stdout.strip()})
    return {"passed": all_ok, "details": details}


def gate3_asan_ubsan() -> dict:
    cmd = [
        CXX, "-std=c++17", "-O1", "-g",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Werror",
        "-isystem", EIGEN_INC,
        str(SRC), "-o", str(ASAN_BIN),
    ]
    pb = subprocess.run(cmd, capture_output=True, text=True)
    if pb.returncode != 0:
        return {"passed": False, "build_error": pb.stderr}

    test_cases = [
        "pglib_opf_case3_lmbd.m",
        "pglib_opf_case14_ieee__sad.m",
        "pglib_opf_case118_ieee__api.m",
        "pglib_opf_case179_goc__api.m",
        "pglib_opf_case500_goc__sad.m",
        "pglib_opf_case1888_rte__sad.m",
        "pglib_opf_case2869_pegase__api.m",
    ]
    details = []
    all_ok = True
    for fn in test_cases:
        pr = subprocess.run([str(ASAN_BIN), str(WS / "inputs/dev" / fn)], capture_output=True, text=True, timeout=60)
        conv = False
        if pr.returncode == 0 and pr.stdout.strip():
            conv = bool(json.loads(pr.stdout).get("converged", False))
        san_err = ("ERROR: AddressSanitizer" in pr.stderr) or ("runtime error:" in pr.stderr) or (pr.returncode != 0)
        ok = (not san_err) and conv
        all_ok = all_ok and ok
        details.append({"case": fn, "rc": pr.returncode, "converged": conv, "sanitizer_clean": not san_err})
    ASAN_BIN.unlink(missing_ok=True)
    return {"passed": all_ok, "details": details}


def gate4_bit_determinism() -> dict:
    test_cases = [
        "pglib_opf_case14_ieee__api.m",
        "pglib_opf_case118_ieee__sad.m",
        "pglib_opf_case1354_pegase.m",
        "pglib_opf_case2869_pegase__api.m",
    ]
    details = []
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        for fn in test_cases:
            hashes = []
            vecs = []
            for rep in range(3):
                sol_p = Path(td) / f"sol_{rep}.json"
                subprocess.run([str(CLI), str(WS / "inputs/dev" / fn), "--sol-out", str(sol_p)],
                               check=True, capture_output=True, text=True)
                data = json.loads(sol_p.read_text(encoding="utf-8"))
                assert data["converged"], f"Non-converged on {fn}"
                # Canonical bit-exact tuple of primal solution + cost + iterations
                payload = json.dumps({
                    "cost": data["cost"],
                    "iterations": data["iterations"],
                    "vm": data["vm"],
                    "va_rad": data["va_rad"],
                    "pg_pu": data["pg_pu"],
                    "qg_pu": data["qg_pu"],
                }, separators=(",", ":"))
                hashes.append(hashlib.sha256(payload.encode()).hexdigest())
                vecs.append(data["vm"] + data["va_rad"] + data["pg_pu"] + data["qg_pu"])
            max_diff = 0.0
            for r in (1, 2):
                for a, b in zip(vecs[0], vecs[r]):
                    d = abs(a - b)
                    if d > max_diff:
                        max_diff = d
            ok = (len(set(hashes)) == 1 and max_diff == 0.0)
            all_ok = all_ok and ok
            details.append({"case": fn, "passed": ok, "max_diff": max_diff, "sha256": hashes[0][:16]})
    return {"passed": all_ok, "details": details}


def gate5_infeasible_negative_controls() -> dict:
    # 5 distinct provably infeasible AC-OPF synthetic cases
    neg_cases = {
        "neg_islanded_load": """
function mpc = neg_islanded_load
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 50 10 0 0 1 1.0 0 100 1 1.05 0.95;
  2 1 40 10 0 0 1 1.0 0 100 1 1.05 0.95;
];
mpc.gen = [
  1 50 0 50 -50 1.0 100 1 200 0;
];
mpc.branch = [
  1 2 0.01 0.05 0.0 100 100 100 0 0 0 -30 30;
];
mpc.gencost = [
  2 0 0 3 0.01 10 0;
];
""",
        "neg_total_overload": """
function mpc = neg_total_overload
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 100 10 0 0 1 1.0 0 100 1 1.05 0.95;
  2 1 150 20 0 0 1 1.0 0 100 1 1.05 0.95;
];
mpc.gen = [
  1 100 0 100 -100 1.0 100 1 200 0;
];
mpc.branch = [
  1 2 0.01 0.05 0.0 500 500 500 0 0 1 -30 30;
];
mpc.gencost = [
  2 0 0 3 0.01 10 0;
];
""",
        "neg_inverted_bounds": """
function mpc = neg_inverted_bounds
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 50 10 0 0 1 1.0 0 100 1 0.90 1.10;
  2 1 50 10 0 0 1 1.0 0 100 1 1.05 0.95;
];
mpc.gen = [
  1 100 0 50 -50 1.0 100 1 200 0;
];
mpc.branch = [
  1 2 0.01 0.05 0.0 500 500 500 0 0 1 -30 30;
];
mpc.gencost = [
  2 0 0 3 0.01 10 0;
];
""",
        "neg_ac_voltage_collapse": """
function mpc = neg_ac_voltage_collapse
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 0   0  0 0 1 1.0 0 100 1 1.05 0.95;
  2 1 115 30 0 0 1 1.0 0 100 1 1.05 0.95;
];
mpc.gen = [
  1 115 30 200 -200 1.0 100 1 300 0;
];
mpc.branch = [
  1 2 0.03 0.16 0.02 500 500 500 0 0 1 -60 60;
];
mpc.gencost = [
  2 0 0 3 0.01 20 0;
];
""",
        "neg_thermal_bottleneck": """
function mpc = neg_thermal_bottleneck
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
  1 3 10  0 0 0 1 1.0 0 100 1 1.05 0.95;
  2 1 100 0 0 0 1 1.0 0 100 1 1.05 0.95;
];
mpc.gen = [
  1 110 0 100 -100 1.0 100 1 200 0;
];
mpc.branch = [
  1 2 0.01 0.05 0.0 40 40 40 0 0 1 -30 30;
];
mpc.gencost = [
  2 0 0 3 0.01 10 0;
];
""",
    }
    details = []
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, txt in neg_cases.items():
            mp = Path(td) / f"{name}.m"
            mp.write_text(txt, encoding="utf-8")
            p = subprocess.run([str(CLI), str(mp), "--timeout", "10"], capture_output=True, text=True, timeout=20)
            data = json.loads(p.stdout)
            rejected = (not data.get("converged", True))
            all_ok = all_ok and rejected
            details.append({"case": name, "rejected": rejected, "status": data.get("status"), "code": data.get("code")})
    return {"passed": all_ok, "details": details}


def gate6_zero_hardcoding_audit() -> dict:
    # Check ALL files under engine/src and engine/*.py for any case/topology names or Holdout tokens
    holdout_cat = json.loads((WS / "inputs/holdout_catalog.json").read_text(encoding="utf-8"))
    dev_cat = json.loads((WS / "inputs/dev_catalog.json").read_text(encoding="utf-8"))
    forbidden_tokens = set(holdout_cat["topology_families"]) | set(dev_cat["topology_families"])
    forbidden_tokens |= {"pglib_opf", "pegase", "ieee", "pserc", "activ", "sdet", "snem", "epri", "lmbd", "pjm", "holdout"}
    hits = []
    for p in list((WS / "engine/src").glob("*")) + list((WS / "engine").glob("*.py")):
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore").lower()
        for tok in sorted(forbidden_tokens):
            if re.search(rf"\b{re.escape(tok.lower())}\b", text):
                hits.append({"file": str(p.relative_to(WS)), "token": tok})
    return {"passed": len(hits) == 0, "hits": hits}


def main() -> None:
    report = {
        "gate1_zero_warning_build": gate1_zero_warning_build(),
        "gate2_check_derivatives": gate2_check_derivatives(),
        "gate3_asan_ubsan": gate3_asan_ubsan(),
        "gate4_bit_determinism": gate4_bit_determinism(),
        "gate5_infeasible_negative_controls": gate5_infeasible_negative_controls(),
        "gate6_zero_hardcoding_audit": gate6_zero_hardcoding_audit(),
    }
    all_passed = all(v["passed"] for v in report.values())
    report["all_gates_passed"] = all_passed
    out_p = WS / "results" / "formal_gates.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
