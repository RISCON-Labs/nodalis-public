# Nodalis AC-OPF v3 (`nodalis`)

Compiled C++17 sparse polar primal-dual interior-point AC Optimal Power Flow (AC-OPF) solver and zero-dependency MATPOWER v2 physics feasibility verifier from the Aeolipile Energy Research Group at RISCON Co., Ltd.

- **License**: Dual-licensed under `MIT OR Apache-2.0` (`Copyright (c) 2026 RISCON Co., Ltd.`).
- **Benchmark Status**: **SOTA Achieved (Scoped PGLib-OPF v23.07 Unseen Holdout)** — passed all 7 locked gates (`G1`–`G7`) and supplementary checks (`S0`–`S7`) on 36 unseen PGLib-OPF v23.07 test networks (12 disjoint topology families across `typ`, `api`, `sad`, spanning 30 to 78,484 buses) against same-hardware open-source baselines (`CasADi + Ipopt + MUMPS` flat-start and DC-warm-start, and `pandapower / PYPOWER`).

---

## Core Architecture

- `engine/src/nodalis_opf.cpp`, `engine/src/block_ldlt.hpp`, `engine/src/matpower_io.hpp`:
  - Direct MATPOWER v2 `.m` parser (zero case-name or topology hardcoding).
  - Exact analytical sparse polar power-flow Jacobian and Lagrangian Hessian.
  - Symbolic-once `4x4` block-sparse AMD-ordered `LDL^T` factorization with exact Sylvester inertia control.
  - Partial condensation of active-inequality borders into the bus KKT block, iterative refinement on the full bordered KKT system, and second-order correction (SOC) in the monotone/filter line search.
  - Single-call C-ABI (`nodalis_solve_matpower_capi`) wrapped in `engine/nodalis_wrapper.py` (fixed 64 MiB output buffer, strictly one C-API call per case, no resize/retry).
- `verifier/ac_opf_verifier.py`:
  - Zero-dependency Python standard-library AC-OPF physics verifier checking nodal active/reactive power balance, voltage/generator bounds, two-port apparent power thermal limits at both `from` and `to` ends, and branch angle-difference bounds directly against the raw `.m` file (`<= 1e-6` pu/rad certification gate, plus `<= 1e-8` tier).

---

## Verified Holdout Results (`results/holdout_verdict.json`, `results/holdout_runs.jsonl`)

Evaluated sequentially, single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), 60.0s per-case wall-clock timeout, on Apple M2-class hardware across 36 unseen PGLib-OPF v23.07 cases (commit `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`, 12 topology families strictly disjoint from the 24 DEV/regression families):

| Solver | Certified (`<= 1e-6`) | Certified (`<= 1e-8`) | False Conv. | Median Obj. Gap | p90 Obj. Gap | Sum Solve (ms) | Sum Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nodalis_v3`** | **35 / 36 (97.22%)** | **35 / 36 (97.22%)** | **0** | **`1.02e-8`** | **`2.18e-7`** | **148,314** | **149,897** |
| `ipopt_casadi_dcwarm` (`CasADi 3.8.2` + `Ipopt 3.14.19` + `MUMPS 5.8.2`) | 33 / 36 (91.67%) | 29 / 36 (80.56%) | 0 | `0.00` | `1.97e-14` | 336,213 | 522,030 |
| `ipopt_casadi_flat` (`CasADi 3.8.2` + `Ipopt 3.14.19` + `MUMPS 5.8.2`) | 32 / 36 (88.89%) | 28 / 36 (77.78%) | 0 | `0.00` | `4.24e-11` | 348,358 | 545,386 |
| `pandapower_pypower` (`pandapower 3.5.6` MIPS) | 14 / 36 (38.89%) | 8 / 36 (22.22%) | 3 | `2.39e-8` | `1.47e-6` | 1,238,776 | 1,239,258 |

Paired 10,000-resample bootstrap geometric-mean speedup on commonly certified cases (`seed=20261205`):

| Comparator | Common Certified (`n`) | Pure-Solve Speedup GMean [95% CI] | External C-API Speedup GMean [95% CI] | End-to-End Wall Speedup GMean [95% CI] |
|---|---:|---|---|---|
| vs `ipopt_casadi_flat` | 31 | **10.73x** `[8.63x, 13.47x]` | **8.54x** `[6.63x, 11.05x]` | **31.75x** `[26.37x, 38.86x]` |
| vs `ipopt_casadi_dcwarm` | 32 | **10.42x** `[8.62x, 12.59x]` | **8.33x** `[6.70x, 10.33x]` | **28.88x** `[24.71x, 33.32x]` |
| vs `pandapower_pypower` | 14 | **167.69x** `[126.58x, 225.08x]` | **122.90x** `[90.70x, 172.17x]` | **128.54x** `[95.27x, 177.75x]` |

You can independently re-verify all `S0` / `S1` / `S3` calculations directly from the archived 144-row log in under 1 second:
```bash
python3 supplement_judge.py \
  --runs results/holdout_runs.jsonl \
  --catalog inputs/holdout_catalog.json \
  --verdict results/holdout_verdict.json \
  --manual-ok yes
```

---

## Explicit Non-Claims & Limitations

1. **1 Uncertified Case**: `nodalis_v3` achieved `35/36` certified feasible (`97.22%`) and failed to certify 1 of the 36 holdout cases.
2. **Prior v2 Miss**: The prior `nodalis_v2` attempt missed SOTA (`35/36` vs `ipopt_casadi_dcwarm` `36/36`); all 72 cases from v2 were retired to DEV/regression and never reused for v3 holdout grading.
3. **Baseline Scope**: Comparisons cover only `CasADi + Ipopt + MUMPS` (flat and DC-warm starts) and `pandapower / PYPOWER`. Not evaluated: `Ipopt + HSL` (`MA27`/`MA57`/`MA97`), `PowerModels.jl`, `MATPOWER` MATLAB/Octave, or commercial solvers (`KNITRO`, `Gurobi`, `MOSEK`, `COPT`).
4. **Small Common Set with PYPOWER**: Only `14/36` cases were certified by both `nodalis_v3` and `pandapower_pypower`.
5. **Single-Host, Single-Thread Scope**: Benchmarks ran single-threaded on one Apple M2-class host (start 1-minute load average `5.62 <= 6.0` after load-gate wait). Multi-threaded scaling and GPU solvers are out of scope.
6. **Problem Scope**: Covers standard single-period steady-state AC-OPF (local KKT stationarity + primal feasibility). Does **not** claim global optimality proofs, N-1 security-constrained OPF (SCOPF), multi-period/unit-commitment OPF, or real-time grid operations certification.
7. **PGLib-OPF Files Not Vendored**: Third-party IEEE PES PGLib-OPF `.m` network files (CC-BY-4.0) are not redistributed in this repository; use `scripts/fetch_pglib_opf.py` to download the pinned `v23.07` commit and verify SHA-256 digests.

---

## Quickstart Build & Smoke Verification

```bash
# 1. Install Eigen3 (macOS: brew install eigen | Ubuntu: sudo apt-get install libeigen3-dev)
# 2. Build C++17 CLI and C-ABI shared library (-O3 -Wall -Wextra -Werror)
bash build_v3.sh

# 3. Run lightweight (<5s) offline smoke test (original synthetic 3-bus feasible + infeasible cases,
#    single-call wrapper mock tests, and archived holdout verdict recomputation)
python3 tests/smoke_nodalis.py

# 4. Optional: fetch official PGLib-OPF v23.07 cases (pinned commit) and verify SHA-256 checksums
python3 scripts/fetch_pglib_opf.py

# 5. Verify repository file digests
shasum -a 256 -c SHA256SUMS.txt
```
