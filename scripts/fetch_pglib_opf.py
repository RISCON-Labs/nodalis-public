#!/usr/bin/env python3
"""
Download official IEEE PES PGLib-OPF v23.07 MATPOWER (.m) files at pinned commit
dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3 and verify every file against
inputs/DEV_SHA256SUMS.txt and inputs/HOLDOUT_SHA256SUMS.txt.

PGLib-OPF is Copyright (c) IEEE PES Power Grid Library contributors and licensed
under CC-BY-4.0 (https://github.com/power-grid-lib/pglib-opf).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PGLIB_COMMIT = "dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3"
RAW_BASE = f"https://raw.githubusercontent.com/power-grid-lib/pglib-opf/{PGLIB_COMMIT}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_subpath(filename: str) -> str:
    if filename.endswith("__api.m"):
        return f"api/{filename}"
    if filename.endswith("__sad.m"):
        return f"sad/{filename}"
    return filename


def fetch_partition(catalog_path: Path, sums_path: Path, out_dir: Path, limit: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split(None, 1)
        expected[fname.strip()] = digest.strip()

    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    cases = cat["cases"][:limit] if limit > 0 else cat["cases"]
    for idx, c in enumerate(cases, 1):
        fname = c["filename"]
        dst = out_dir / fname
        want = expected[fname]
        if dst.exists() and sha256_file(dst) == want:
            print(f"[{idx}/{len(cases)}] OK (cached): {fname}")
            continue
        url = f"{RAW_BASE}/{remote_subpath(fname)}"
        print(f"[{idx}/{len(cases)}] Fetching {fname} ...")
        urllib.request.urlretrieve(url, dst)
        got = sha256_file(dst)
        if got != want:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {got}, expected {want}")
        print(f"    verified SHA-256: {got[:16]}...")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch pinned PGLib-OPF v23.07 cases and verify SHA-256.")
    ap.add_argument("--partition", choices=["dev", "holdout", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on cases per partition (0 = all).")
    args = ap.parse_args()

    if args.partition in ("dev", "all"):
        fetch_partition(
            ROOT / "inputs/dev72_catalog.json",
            ROOT / "inputs/DEV_SHA256SUMS.txt",
            ROOT / "inputs/dev",
            limit=args.limit,
        )
    if args.partition in ("holdout", "all"):
        fetch_partition(
            ROOT / "inputs/holdout_catalog.json",
            ROOT / "inputs/HOLDOUT_SHA256SUMS.txt",
            ROOT / "inputs/holdout",
            limit=args.limit,
        )
    print("PGLib-OPF fetch & SHA-256 verification complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
