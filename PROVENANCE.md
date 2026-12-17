# Provenance & Clean-Room Audit Record — `nodalis`

## Authorship & Chronology
- **Author / Rights Holder**: RISCON Co., Ltd. (`Copyright (c) 2026 RISCON Co., Ltd.`)
- **License**: `MIT OR Apache-2.0`
- **Creation Timeline**:
  - `nodalis` v2 PGLib-OPF benchmark harness and C++17 solver: `2026-12-05`
  - `nodalis` v3 frozen engine (`nodalis_opf.cpp`, `block_ldlt.hpp`, `matpower_io.hpp`) and single-call wrapper: `2026-12-06`
  - Unseen 36-case PGLib-OPF v23.07 holdout execution and verification: `2026-12-06T23:04:37Z` to `2026-12-06T23:49:11Z`
  - Pre-Oct 2026 authored files in repository: **0**
  - Overlap with legacy commercial datasets/entities: **0**

## Verbatim Frozen Engine & Evidence Digests
The C++17 solver source, independent physics verifier, benchmark specification, checksum manifests, and holdout execution evidence are copied **byte-for-byte verbatim** from the frozen `nodalis_v3` release (whose upstream manifest `frozen_nodalis_v3_sha256.txt` has SHA-256 `ed616580905fc11121d6e6035b09758498745ee5cf28dff0817919b9e7d8f1d4`):

- `engine/src/matpower_io.hpp`: `cd4bf3b190ae81dfac8db37418a014f68fa5e9c1637b91107ec006f30b506499`
- `engine/src/block_ldlt.hpp`: `243b610a555a9ad88944fb47155f95ab0718c39fce4364b5acad4958123af1be`
- `engine/src/nodalis_opf.cpp`: `a77915e27fce88391931ad78083f64e17683c6f47d0296dcf42139a2fc83ef32`
- `verifier/ac_opf_verifier.py`: `b1119452527838bf8da93c47eba9e57148e0309f77b60e2c8b25510c90bc9aea`
- `GROUND_TRUTH_SPEC.md`: `afcdd94d168bd5cf7de7e37c4e8c7f5912d5bded00f0978bb7a8adbff6f43dae`
- `inputs/PGLib_PROVENANCE.json`: `dbe653de88c88cac95ecf0989422b074f0853c237c6b45db13d32ca94c555dd1`
- `inputs/DEV_SHA256SUMS.txt`: `1a91f02fa49157b97b8df8abb1315ee8db5afa7693372eda47d96437f429346e`
- `inputs/HOLDOUT_SHA256SUMS.txt`: `8341cc76c48f15b323cf8819db7a8bed60e13322542daea070c9abd001b9d7ce`
- `inputs/holdout_catalog.json`: `d894c71ce34c3c34f5d43805e3d9910e2d91179d6376a73a97fbd25a6c865b49`
- `results/holdout_verdict.json`: `03c4623bdcd8ab862ae771609d74139359b842e3c73d6254a7079c7fee9c09d2`
- `results/holdout_runs.jsonl`: `79925979172fbf19edf469b03502ef30f858180bfde7ebf0ec45e2339ee373f5`

Minimal clean-room sanitization applied to build/benchmark scripts:
- `build_v3.sh`, `benchmarks/run_formal_gates.py`, `grade_nodalis_lock.py`: replaced macOS Homebrew-specific compiler/Eigen paths with cross-platform `CXX` and `EIGEN_INC` auto-detection (`.dylib` on macOS, `.so` on Linux).
- `engine/nodalis_wrapper.py`: added `.dylib`/`.so` platform extension selection while keeping the exact single-call 64 MiB `call_capi_once` contract unchanged.
- `benchmarks/oss_solvers.py`, `benchmarks/run_one_solver.py`: removed unused `run_prior_aeo_v1` helper that referenced a local workspace directory.
- `tools/test_wrapper_single_call.py`: falls back to original synthetic fixture `tests/fixtures/synthetic_3bus.m` when optional PGLib-OPF files have not been fetched.
- `inputs/dev72_catalog.json`, `supplement_judge.py`: removed internal ledger receipt IDs from comments/notes.

Excluded files (not staged):
- Precompiled host-specific Mach-O binaries (`engine/build/nodalis_opf_v3`, `libnodalis_opf_v3.dylib`, `nodalis_opf_v2`).
- Third-party IEEE PES PGLib-OPF `.m` network files (`inputs/dev/*.m`, `inputs/holdout/*.m`) — users fetch directly from official GitHub via `scripts/fetch_pglib_opf.py`.
- Internal diff/audit scaffolding (`CHANGES.diff`, `GRADER_RELOCATION.diff`, `v2_identical/`, `selfcheck_v3.*`, `run_once.sh`, `work/.venv/`).

## External Dependencies & Third-Party Attribution (None Vendored)
No third-party source code, compiled libraries, or PGLib-OPF `.m` datasets are vendored into this repository.

| Component | Role | License | Redistribution Status |
|---|---|---|---|
| `Eigen` (`>= 3.4` / `5.0.1`) | C++17 header-only sparse AMD & dense Cholesky | MPL-2.0 | External system header (`libeigen3-dev` / `brew install eigen`) |
| `IEEE PES PGLib-OPF` (`v23.07`, commit `dc6be4b2...`) | Benchmark AC-OPF `.m` test networks | CC-BY-4.0 | External (fetched via `scripts/fetch_pglib_opf.py`) |
| `NumPy` (`1.26.4`) | Bootstrap CI & optional OSS benchmark scripts | BSD-3-Clause | External (`pip`) |
| `SciPy` (`1.13.1`) | Optional HiGHS DC-OPF warm start for Ipopt comparator | BSD-3-Clause | External (`pip`) |
| `CasADi` (`3.8.2`) | Optional external baseline NLP interface | LGPL-3.0+ | External (`pip`) |
| `Ipopt` (`3.14.19`) / `MUMPS` (`5.8.2`) | Optional external baseline solver bundled with CasADi | EPL-2.0 / CeCILL-C | External (`pip`) |
| `pandapower` (`3.5.6`) / `PYPOWER` | Optional external baseline MIPS OPF comparator | BSD-3-Clause | External (`pip`) |
