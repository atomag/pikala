#!/usr/bin/env python
"""
Create a TAE (atomization energy) reaction index for msracc_s100_def2svp using
atomic shards from data/msracc_s100_def2svp_atoms.

Each reaction:
  ΔE_tgt = sum_atoms (etot+e_d3) - (etot+e_d3)_mol
  ΔE_pred = sum_atoms (etot_minus_exc + E_xc^θ) - (etot_minus_exc + E_xc^θ)_mol

Writes data/msracc_s100_def2svp/tae_index.json
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List


def load_manifest(path: str):
    return json.load(open(path))


def count_symbols_from_json(json_path: str) -> Counter:
    d = json.load(open(json_path))
    return Counter(d['symbols'])


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Build TAE reaction index')
    ap.add_argument('--mol-manifest', default=os.path.join('data', 'msracc_s100_def2svp', 'manifest.json'))
    ap.add_argument('--atom-manifest', default=os.path.join('data', 'msracc_s100_def2svp_atoms', 'manifest.json'))
    ap.add_argument('--out', default=os.path.join('data', 'msracc_s100_def2svp', 'tae_index.json'))
    args = ap.parse_args()

    mol_man = load_manifest(args.mol_manifest)
    atom_man = load_manifest(args.atom_manifest)
    atom_map = {e['symbol']: e for e in atom_man}

    reactions: List[Dict] = []
    for row in mol_man:
        meta = row.get('meta', {})
        src = meta.get('path')
        if not src:
            continue
        counts = count_symbols_from_json(src)

        # Compute target ΔE from scalars (include D3 and gCP if present)
        mol_scal = row['scalars']
        E_mol = mol_scal['etot'] + mol_scal.get('e_disp', mol_scal.get('e_d3', 0.0)) + mol_scal.get('e_gcp', 0.0)
        E_atoms = 0.0
        stoich = []
        missing = False
        for sym, n in sorted(counts.items()):
            a = atom_map.get(sym)
            if a is None:
                print(f"[warn] missing atom shard for {sym}; skipping reaction")
                missing = True
                break
            E_atoms += n * (a['scalars']['etot'] + a['scalars'].get('e_disp', a['scalars'].get('e_d3', 0.0)) + a['scalars'].get('e_gcp', 0.0))
            stoich.append({'symbol': sym, 'count': int(n), 'atom_shard': a['shard']})
        if missing:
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
    print(f"Wrote {len(reactions)} reactions to {args.out}")


if __name__ == '__main__':
    main()
