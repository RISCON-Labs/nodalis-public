# GROUND_TRUTH_SPEC — Nodalis AC-OPF v2 (`aeo-track-04` / SOTA #11)

- **Status**: Pre-Lock (Holdout Unexecuted)
- **`holdout_executed`**: `false`
- **`SOTA`**: `not_met` (cannot become `met` until an independent non-Gemini auditor executes `grade_nodalis_lock.py --execute-holdout --i-am-not-gemini-auditor --confirm-24h-lock` on the sealed 36-case unseen Holdout suite)
- **Benchmark Source**: Official IEEE PES PGLib-OPF (`https://github.com/power-grid-lib/pglib-opf`, tag `v23.07`, commit `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`)
- **Partitioning Rule**: Strictly disjoint by **base network topology family** (`0%` overlap between 12 DEV topology families and 12 UNSEEN HOLDOUT topology families; all 3 regimes `typ`, `api`, `sad` of a given base topology belong to the same partition -> 36 DEV cases, 36 UNSEEN HOLDOUT cases spanning 5 to 3,012 buses).

---

## 1. Independent Physics & Feasibility Ground Truth (`verifier/ac_opf_verifier.py`)

Every solver — `nodalis_v2` and all official external OSS baselines — is graded by the identical zero-dependency Python standard-library verifier (`verifier/ac_opf_verifier.py`) directly against the raw MATPOWER v2 `.m` file:

- **AC Nodal Power Balance**: Exact two-port $\pi$-model branch flows ($y_{ff}, y_{ft}, y_{tf}, y_{tt}$ including `tap`, `shift`, line charging `b`, parallel branches, bus shunts `Gs`, `Bs`, active online `status > 0` generators/branches, non-isolated `type != 4` buses).
- **Exact Objective Cost**: $\sum_{k \in \text{online}} \left(c_{2,k}(B \cdot P_{g,k})^2 + c_{1,k}(B \cdot P_{g,k}) + c_{0,k}\right)$ in \$/hr where $B = \text{baseMVA}$.
- **Strict Certification Gate (`certified_feasible`)**: All outputs finite AND:
  - `max_p_mismatch <= 1e-6` pu
  - `max_q_mismatch <= 1e-6` pu
  - `max_bound_viol <= 1e-6` pu (`Vm`, `Pg`, `Qg`)
  - `max_thermal_viol <= 1e-6` pu (`max(|S_f| - smax, |S_t| - smax)` at BOTH from & to ends when `rateA > 0`)
  - `max_angle_viol <= 1e-6` rad (wrapped $\Delta\theta_{ft} = \text{atan2}(s_{ft}, c_{ft})$ when angle bounds active)
- **Ultra-Strict Tier (`certified_feasible_1e8`)**: Logged identically at `<= 1e-8` across all five residual classes.

---

## 2. Same-Hardware Execution Protocol

All Holdout runs executed by the non-Gemini auditor MUST enforce:
- Single-thread BLAS/OMP environment: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`.
- Sequential zero-contention execution (`workers = 1`), `nice -n 15`, identical per-case wall-clock timeout `60.0s`.
- Mandatory same-hardware external OSS competitors re-executed on every Holdout case:
  1. `ipopt_casadi_flat`: Official `CasADi 3.8.2` + `Ipopt 3.14.19` + `MUMPS 5.8.2`, exact analytical sparse polar Jacobian & Hessian, flat start (`tol=1e-8`, `constr_viol_tol=1e-8`, `acceptable_tol=1e-6`, `max_iter=500`).
  2. `ipopt_casadi_dcwarm`: Same official `CasADi` + `Ipopt` + `MUMPS`, initialized from `SciPy HiGHS` DC-OPF warm start.
  3. `pandapower_pypower`: Official `pandapower 3.5.6` bundled `PYPOWER` MIPS solver (`OPF_FLOW_LIM=0` apparent power MVA, `OPF_ALG=560`, `PDIPM_FEASTOL=1e-7`, `PDIPM_MAX_IT=200`).
- **Dual Timing Disclosure**: Record and evaluate BOTH pure solver solve time (`solve_time_ms`, excluding `.m` parsing and CasADi symbolic graph construction for Ipopt, while including symbolic AMD + IPM for `nodalis_v2`) AND full end-to-end wall-clock time (`total_wall_ms`).

---

## 3. Falsifiable Holdout SOTA Pass Criteria (`sota_met == true`)

`grade_nodalis_lock.py` returns `sota_met: true` if and only if **ALL SEVEN** gates pass simultaneously on the 36-case UNSEEN HOLDOUT suite:

| Gate ID | Criterion | Strict Threshold |
|---|---|---|
| **G1. Integrity & Anti-Leakage** | `frozen_nodalis_v2_sha256.txt`, `inputs/DEV_SHA256SUMS.txt`, `inputs/HOLDOUT_SHA256SUMS.txt` 100% match; `0%` topology family overlap; zero hardcoding/Holdout tokens in `engine/` | 100% PASS |
| **G2. Formal Engineering Gates** | Zero-warning `-O3 -Wall -Wextra -Werror` build, analytical FD derivative check, 3x bit-determinism (`max_diff == 0.0`), 5/5 physically infeasible negative controls rejected (`0` false convergence) | 100% PASS |
| **G3. Certified Convergence Rate** | `nodalis_v2` Holdout `certified_feasible` rate (`<= 1e-6`) `>= max(ipopt_casadi_flat, ipopt_casadi_dcwarm, pandapower_pypower)` AND `>= 90.0%` (`>= 33/36`) | `>= max_oss` and `>= 0.90` |
| **G4. Zero False Convergence** | Every Holdout case where `nodalis_v2` reports `converged == true` MUST pass independent `verifier/ac_opf_verifier.py` (`<= 1e-6`) | `false_convergence_count == 0` |
| **G5. Objective Optimality Parity / Dominance** | Across all Holdout cases certified by `nodalis_v2` vs best-known certified feasible cost across all solvers: median relative gap `<= 1e-5` AND p90 relative gap `<= 1e-4` (lower cost than baselines counts as `<= 0`) | `median <= 1e-5` and `p90 <= 1e-4` |
| **G6. Pure-Solve Wall-Clock Speedup (95% CI)** | 10,000-resample paired bootstrap (`seed=20261205`) 95% CI lower bound (`ci95_lo`) of geometric-mean pure-solve speedup (`t_base_solve / t_nodalis_solve`) on commonly certified Holdout cases `> 1.0x` against EVERY OSS competitor (`ipopt_casadi_flat`, `ipopt_casadi_dcwarm`, `pandapower_pypower`) | `ci95_lo > 1.0` vs all 3 OSS baselines |
| **G7. End-to-End Wall-Clock Speedup (95% CI)** | Same 10,000-resample paired bootstrap 95% CI lower bound (`ci95_lo`) on full end-to-end `total_wall_ms` `> 1.0x` against EVERY OSS competitor | `ci95_lo > 1.0` vs all 3 OSS baselines |

If ANY gate fails (including `G1`–`G7`), `sota_met` MUST evaluate to `false` and the grader MUST record the exact failing gate IDs and numeric evidence.
