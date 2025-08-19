#!/usr/bin/env python
"""
Check whether one or more dataset .npz shards correspond to a converged SCF
run by consulting the dataset's status cache and manifest.

Usage:
  .venv/bin/python scripts/check_npz_status.py --npz data/msracc_s1000_def2tzvp/0214_Al2HNa.npz
  .venv/bin/python scripts/check_npz_status.py --dir data/msracc_s1000_def2tzvp

Notes:
  - With the current builder, failed SCF runs do not produce .npz files at all.
    A present .npz therefore typically implies SCF converged.
  - This tool cross-checks the status cache (<root>/_status) and manifest.json to
    verify consistency and report any anomalies (e.g., npz not in manifest or
    a mismatched status record).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def check_one(npz_path: Path) -> Dict:
    root = npz_path.parent
    status_dir = root / "_status"
    manifest_path = root / "manifest.json"

    base = npz_path.name
    # Expect pattern: 0000_Name.npz
    idx_str = None
    name = None
    if "_" in base:
        idx_str, rest = base.split("_", 1)
        name = rest.rsplit(".", 1)[0]
    else:
        name = base.rsplit(".", 1)[0]

    # Status cache lookup
    status = "unknown"
    reason = ""
    retries = None
    if status_dir.exists() and idx_str is not None and name:
        st_file = status_dir / f"{idx_str}_{name}.json"
        if st_file.exists():
            try:
                st = json.load(open(st_file))
                status = st.get("status", "unknown")
                reason = st.get("reason", "")
                retries = st.get("retries", None)
            except Exception:
                status = "unknown"

    # Manifest membership
    in_manifest = False
    if manifest_path.exists():
        try:
            man = json.load(open(manifest_path))
            in_manifest = any((row.get("shard") == base) for row in man if isinstance(row, dict))
        except Exception:
            in_manifest = False

    # Lightweight integrity check: load .npz arrays
    readable = False
    shapes: Dict[str, Tuple[int, ...]] = {}
    try:
        data = np.load(npz_path)
        # Probe minimal keys
        for k in ("coords", "weights", "atoms", "rho_u", "rho_d", "g_u", "g_d", "tau_u", "tau_d"):
            if k in data.files:
                arr = data[k]
                shapes[k] = tuple(arr.shape)
        readable = True
    except Exception:
        readable = False

    return dict(
        npz=str(npz_path),
        exists=npz_path.exists(),
        status=status,
        reason=reason,
        retries=retries,
        in_manifest=in_manifest,
        readable=readable,
        shapes=shapes,
    )


def main():
    ap = argparse.ArgumentParser(description="Check .npz SCF status via status cache and manifest")
    ap.add_argument("--npz", nargs="*", default=[], help="one or more .npz files to check")
    ap.add_argument("--dir", default=None, help="dataset directory (checks all *.npz if given)")
    args = ap.parse_args()

    targets: List[Path] = []
    if args.dir:
        d = Path(args.dir)
        targets.extend(sorted(d.glob("*.npz")))
    targets.extend(Path(p) for p in args.npz)
    if not targets:
        raise SystemExit("No targets provided. Use --npz files or --dir directory")

    rows = [check_one(p) for p in targets]
    # Print a compact table
    print("npz,status,in_manifest,readable,retries,reason")
    for r in rows:
        print(
            f"{r['npz']},{r['status']},{'yes' if r['in_manifest'] else 'no'},{'yes' if r['readable'] else 'no'},{r['retries'] if r['retries'] is not None else ''},{r['reason']}"
        )


if __name__ == "__main__":
    main()

