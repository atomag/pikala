#!/usr/bin/env python
"""
Merge multiple dataset manifests into one.

Usage:
  .venv/bin/python scripts/merge_manifests.py --outs data/part0 data/part1 --dest data/msracc_s1000_def2tzvp

Assumes each input directory contains shard files and a manifest.json.
Writes merged manifest.json under --dest and does not move shard files; to
consolidate, use the same --dest for both runs, or move files beforehand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outs', nargs='+', required=True, help='one or more output dirs with manifest.json')
    ap.add_argument('--dest', required=True, help='destination directory for merged manifest')
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    merged = []
    for d in args.outs:
        p = Path(d) / 'manifest.json'
        if not p.exists():
            print(f'[warn] missing manifest: {p}')
            continue
        part = json.load(open(p))
        merged.extend(part)
    # Deduplicate by shard name if any overlap
    seen = set()
    uniq = []
    for rec in merged:
        s = rec.get('shard')
        if s in seen:
            continue
        seen.add(s)
        uniq.append(rec)
    (dest / 'manifest.json').write_text(json.dumps(uniq, indent=2))
    print(f'wrote merged manifest with {len(uniq)} entries to {dest}/manifest.json')


if __name__ == '__main__':
    main()

