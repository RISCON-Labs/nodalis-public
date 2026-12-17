#!/usr/bin/env python3
"""Mock-C-API test: the engine is called exactly ONCE per case, and an output that does not fit the
buffer is an error (no resize, no retry).

No real engine call is made: the C API object is replaced by a mock that records every call.
Exit code 0 if and only if every test passes. Last line: "WRAPPER_SINGLE_CALL_TEST PASS|FAIL ..."."""
from __future__ import annotations

import ctypes
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "engine"))
sys.path.insert(0, str(WS / "tools"))

import nodalis_wrapper as W  # noqa: E402
import capi_worker as CW  # noqa: E402

SYNTHETIC = WS / "synthetic-nonexistent.m"          # never opened: the wrapper must fail before parsing
_PGLIB_DEV_CASE = WS / "inputs" / "dev" / "pglib_opf_case3_lmbd.m"
DEV_CASE = _PGLIB_DEV_CASE if _PGLIB_DEV_CASE.exists() else (WS / "tests" / "fixtures" / "synthetic_3bus.m")


class MockCapi:
    """Stands in for nodalis_solve_matpower_capi; records the arguments of every call."""

    def __init__(self, rc: int, payload: bytes | None = None):
        self.rc = rc
        self.payload = payload
        self.calls = []

    def __call__(self, m_bytes, timeout_s, include_sol, buf, cap):
        self.calls.append({"path": m_bytes.decode("utf-8"), "timeout_s": timeout_s, "include_sol": include_sol,
                           "buffer_bytes": len(buf), "cap": cap})
        if self.payload is not None and self.rc == 0:
            data = self.payload + b"\0"
            assert len(data) <= cap
            ctypes.memmove(buf, data, len(data))
        return self.rc


class MockLib:
    def __init__(self, capi: MockCapi):
        self.nodalis_solve_matpower_capi = capi


def expect_raise(fn, exc_type):
    try:
        fn()
    except exc_type as e:  # noqa: PERF203
        return True, f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        return False, f"unexpected {type(e).__name__}: {e}"
    return False, "no exception"


def main() -> int:
    results = []

    def record(name, ok, **det):
        results.append({"test": name, "passed": bool(ok), **det})

    cap = W.OUT_BUF_BYTES
    record("buffer_size_is_64MiB", cap == 64 * 1024 * 1024, out_buf_bytes=cap)

    # T1: first return > 0 through call_capi_once -> exactly 1 call, NodalisOutputBufferTooSmall
    m = MockCapi(rc=cap + 1)
    ok, msg = expect_raise(lambda: W.call_capi_once(MockLib(m), SYNTHETIC, 60.0), W.NodalisOutputBufferTooSmall)
    record("call_capi_once_rc_gt_0", ok and len(m.calls) == 1 and m.calls[0]["cap"] == cap and m.calls[0]["buffer_bytes"] == cap
           and m.calls[0]["include_sol"] == 1, calls=len(m.calls), call_args=m.calls, error=msg)

    # T2/T3: the public entry points used by the grader (run_nodalis_v3 and its alias run_nodalis_v2)
    for name, fn in (("run_nodalis_v3", W.run_nodalis_v3), ("run_nodalis_v2_alias", W.run_nodalis_v2)):
        m = MockCapi(rc=4_194_305)                       # the value used by the static-audit probe
        saved = W._get_lib
        W._get_lib = lambda m=m: MockLib(m)
        try:
            ok, msg = expect_raise(lambda: fn(SYNTHETIC, timeout_s=60.0), W.NodalisOutputBufferTooSmall)
        finally:
            W._get_lib = saved
        record(f"{name}_rc_gt_0", ok and len(m.calls) == 1, calls=len(m.calls), error=msg)

    # T4: capi_worker (DEV regression tool) uses the same single-call path
    m = MockCapi(rc=cap + 1024)
    ok, msg = expect_raise(lambda: CW.solve_record(MockLib(m), "nodalis_v3", SYNTHETIC, 60.0), W.NodalisOutputBufferTooSmall)
    record("capi_worker_rc_gt_0", ok and len(m.calls) == 1, calls=len(m.calls), error=msg)

    # T5: negative return -> 1 call, RuntimeError
    m = MockCapi(rc=-1)
    ok, msg = expect_raise(lambda: W.call_capi_once(MockLib(m), SYNTHETIC, 60.0), RuntimeError)
    record("call_capi_once_rc_lt_0", ok and len(m.calls) == 1 and "rc=-1" in msg, calls=len(m.calls), error=msg)

    # T6: normal path (rc == 0) -> exactly 1 call and a record; a non-converged mock answer is not certified
    payload = json.dumps({"status": "FAILED", "code": "MOCK-NOT-CONVERGED", "converged": False, "nb": 3, "ng": 3, "nl": 3,
                          "iterations": 0, "attempts": 0, "cost": None}).encode()
    m = MockCapi(rc=0, payload=payload)
    saved = W._get_lib
    W._get_lib = lambda: MockLib(m)
    try:
        rec = W.run_nodalis_v3(DEV_CASE, timeout_s=60.0)
        ok = (len(m.calls) == 1 and rec["solver_status"] == "MOCK-NOT-CONVERGED" and rec["solver_success"] is False
              and rec["verifier"]["certified_feasible"] is False)
        record("run_nodalis_v3_rc_eq_0", ok, calls=len(m.calls), solver_status=rec["solver_status"])
    except Exception as e:  # noqa: BLE001
        record("run_nodalis_v3_rc_eq_0", False, calls=len(m.calls), error=repr(e))
    finally:
        W._get_lib = saved

    # T7: static: the only call site of the C API among the package's executable Python files is call_capi_once
    sites = []
    for p in sorted(WS.rglob("*.py")):
        rel = p.relative_to(WS).as_posix()
        if rel.startswith("v2_identical/") or rel.startswith("work/") or "__pycache__" in rel or rel == "tools/test_wrapper_single_call.py":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"nodalis_solve_matpower_capi\s*\(", line):
                sites.append(f"{rel}:{i}")
    wl = (WS / "engine" / "nodalis_wrapper.py").read_text(encoding="utf-8").splitlines()
    fn_start = next(i for i, l in enumerate(wl, 1) if l.startswith("def call_capi_once("))
    fn_end = next(i for i, l in enumerate(wl, 1) if i > fn_start and l.startswith("def "))
    in_fn = [s for s in sites if s.startswith("engine/nodalis_wrapper.py:") and fn_start < int(s.split(":")[1]) < fn_end]
    no_resize = not re.search(r"create_string_buffer\(\s*rc", "\n".join(wl))
    record("single_call_site", len(sites) == 1 and len(in_fn) == 1 and no_resize, call_sites=sites,
           call_capi_once_lines=f"engine/nodalis_wrapper.py:{fn_start}-{fn_end - 1}", resize_on_rc_present=not no_resize)

    n_fail = sum(1 for r in results if not r["passed"])
    print(json.dumps({"tests": results, "n": len(results), "failed": n_fail}, indent=1))
    print("WRAPPER_SINGLE_CALL_TEST %s n=%d failed=%d" % ("PASS" if n_fail == 0 else "FAIL", len(results), n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
