#!/usr/bin/env python
"""
Build a TAE reaction index using reference total energies provided in a CSV.

CSV format (two columns, no header by default):
  key, energy_hartree

Where key for molecules matches `meta.name` in the molecule manifest
(`data/.../manifest.json`), and key for atoms matches element symbols (e.g., H, B, C, ...).

Writes a reaction index JSON (same schema as build_tae_index.py) with
 target_delta_e computed from reference energies and weights 1/(0.001+|ΔE|).
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List


def count_symbols_from_json(json_path: str) -> Counter:
    d = json.load(open(json_path))
    return Counter(d['symbols'])


def load_ref_csv(csv_path: str, has_header: bool = False) -> Dict[str, float]:
    ref: Dict[str, float] = {}
    with open(csv_path, newline='') as fh:
        reader = csv.reader(fh)
        if has_header:
            next(reader, None)
        for row in reader:
            if not row: continue
            key = row[0].strip()
            try:
                val = float(row[1])
            except Exception:
                continue
            ref[key] = val
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol-manifest', default=os.path.join('data', 'msracc_s100_def2svp', 'manifest.json'))
    ap.add_argument('--atom-manifest', default=os.path.join('data', 'msracc_s100_def2svp_atoms', 'manifest.json'))
    ap.add_argument('--csv', required=True, help='CSV with key,energy_hartree')
    ap.add_argument('--out', default=os.path.join('data', 'msracc_s100_def2svp', 'tae_index_ref.json'))
    ap.add_argument('--has-header', action='store_true')
    args = ap.parse_args()

    mol_man = json.load(open(args.mol_manifest))
    atom_man = json.load(open(args.atom_manifest))
    ref = load_ref_csv(args.csv, has_header=args.has_header)
    atom_ref = {row['symbol']: ref[row['symbol']] for row in atom_man if row['symbol'] in ref}

    reactions: List[Dict] = []
    missing_counter = 0
    for row in mol_man:
        meta = row.get('meta', {})
        name = meta.get('name')
        src = meta.get('path')
        if not src or not name:
            continue
        if name not in ref:
            missing_counter += 1
            continue
        counts = count_symbols_from_json(src)
        # Compute ref ΔE
        E_mol = ref[name]
        E_atoms = 0.0
        stoich = []
        ok = True
        for sym, n in sorted(counts.items()):
            if sym not in atom_ref:
                ok = False
                break
            E_atoms += n * atom_ref[sym]
            stoich.append({'symbol': sym, 'count': int(n), 'atom_shard': f'{sym}.npz'})
        if not ok:
            continue
        dE = E_atoms - E_mol
        reactions.append({
            'type': 'TAE',
            'molecule_shard': row['shard'],
            'stoich': stoich,
            'target_delta_e': dE,
            'weight': 1.0 / (0.001 + abs(dE)),
        })

    with open(args.out, 'w') as fh:
        json.dump(reactions, fh, indent=2)
    print(f'Wrote {len(reactions)} reactions to {args.out} (missing {missing_counter} molecule energies)')


if __name__ == '__main__':
    main()
