#!/usr/bin/env python
"""
Create or update a global MSR-ACC registry CSV using Polars.

Each row corresponds to a source JSON in the MSR-ACC repository with basic
metadata and mutable columns for build status and outputs. If an existing
registry CSV is provided, this script merges updates and preserves existing
status fields.

Columns (schema):
  - id: int (stable id within registry)
  - name: str
  - natoms: int
  - path: str (relative or absolute path to source JSON)
  - charge: int
  - multiplicity: int
  - status: str (unknown|ok|failed)
  - retries: int
  - shard: str (output .npz file name)
  - out_dir: str (dataset output dir where shard lives)
  - scf_cycles: int (total cycles)
  - scf_status: str (converged|non_converged|error|unknown)
  - last_error: str
  - basis: str
  - method: str
  - updated_at: str (ISO timestamp)

Usage:
  .venv/bin/python scripts/build_msracc_registry.py \
      --src msr-acc/tae25 --out data/msracc_registry.csv --basis def2-tzvp --method b3lyp
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List
from datetime import datetime, timezone

try:
    import polars as pl
except Exception as e:
    raise SystemExit("polars is required for the registry. Install with `pip install polars`.\nError: %s" % e)


def scan_sources(src_dir: str) -> List[dict]:
    files = sorted(Path(src_dir).glob('*.json'))
    rows = []
    for f in files:
        try:
            d = json.load(open(f))
            symbols = d['symbols']
            natoms = int(len(symbols))
            name = d.get('name') or f.stem
            charge = int(round(float(d.get('molecular_charge', 0.0))))
            mult = int(d.get('molecular_multiplicity', 1))
            rows.append(dict(
                name=name, natoms=natoms, path=str(f), charge=charge, multiplicity=mult,
            ))
        except Exception:
            continue
    rows.sort(key=lambda r: (r['natoms'], r['name']))
    # Assign provisional id by sorted order
    for i, r in enumerate(rows):
        r['id'] = i
    return rows


def main():
    ap = argparse.ArgumentParser(description='Build/merge global MSR-ACC registry CSV using Polars')
    ap.add_argument('--src', default=os.path.join('msr-acc', 'tae25'), help='root directory of MSR-ACC JSON sources')
    ap.add_argument('--out', default=os.path.join('data', 'msracc_registry.csv'), help='output CSV path')
    ap.add_argument('--basis', default='def2-tzvp', help='basis label to annotate new rows')
    ap.add_argument('--method', default='b3lyp', help='method/functional label to annotate new rows')
    args = ap.parse_args()

    rows = scan_sources(args.src)
    if not rows:
        raise SystemExit(f'No JSON sources found under {args.src}')

    now = datetime.now(timezone.utc).isoformat()
    df_new = pl.DataFrame(rows)
    # Add mutable columns with defaults
    df_new = df_new.with_columns([
        pl.lit('unknown').alias('status'),
        pl.lit(0).alias('retries'),
        pl.lit('').alias('shard'),
        pl.lit('').alias('out_dir'),
        pl.lit(None, dtype=pl.Int64).alias('scf_cycles'),
        pl.lit('unknown').alias('scf_status'),
        pl.lit('').alias('last_error'),
        pl.lit(args.basis).alias('basis'),
        pl.lit(args.method).alias('method'),
        pl.lit(now).alias('updated_at'),
    ])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        try:
            df_old = pl.read_csv(out)
            # Merge by path, keeping existing mutable fields and updating metadata
            on_cols = ['path']
            df = df_new.join(df_old, on=on_cols, how='outer', suffix='_old')
            # Prefer old mutable fields when present; else take new defaults
            def coalesce(col: str):
                a = pl.col(col)
                b = pl.col(col + '_old')
                return pl.when(b.is_not_null()).then(b).otherwise(a).alias(col)

            cols = df_new.columns
            select_cols = []
            for c in cols:
                if c + '_old' in df.columns:
                    select_cols.append(coalesce(c))
                else:
                    select_cols.append(pl.col(c))
            df = df.select(select_cols).unique(subset=['path'], keep='first')
            # Default ordering: smallest first → sort by natoms (A) then by label (name)
            # Assign fresh, deterministic ids by this order (do not preserve old ids)
            df = df.sort(['natoms', 'name']).with_row_index(name='id')
        except Exception:
            df = df_new
    else:
        df = df_new

    df = df.sort('id')
    df.write_csv(out)
    print(f'Wrote registry with {df.height} entries to {out}')


if __name__ == '__main__':
    main()
