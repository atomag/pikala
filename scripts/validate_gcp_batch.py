#!/usr/bin/env python
"""
Validate native gCP implementation vs gcp64 on a small batch.

Default: compare 10 smallest molecules from msr-acc/tae25 using
method b3lyp/def2tzvp (def2-TZVP) and report per-molecule deltas
plus MAE/Max errors.

Usage (examples):
  .venv/bin/python scripts/validate_gcp_batch.py
  .venv/bin/python scripts/validate_gcp_batch.py --k 25 --method b3lyp/def2svp
  .venv/bin/python scripts/validate_gcp_batch.py --src msr-acc/tae25 --k 10 --method b3lyp/def2tzvp
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

import sys as _sys
_sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc.gcp_torch import gcp_energy_numpy


@dataclass
class MolRef:
    path: Path
    name: str
    natoms: int
    units: str
    symbols: List[str]
    geometry: np.ndarray  # (N,3) in source units


def list_smallest(src: Path, k: int) -> List[MolRef]:
    items: List[MolRef] = []
    for p in sorted(src.glob('*.json')):
        try:
            d = json.load(open(p))
            symbols = list(d['symbols'])
            geom = np.array(d['geometry'], dtype=float).reshape(-1, 3)
            units = d.get('units') or 'Angstrom'
            name = d.get('name', p.stem)
            items.append(MolRef(path=p, name=name, natoms=len(symbols), units=units, symbols=symbols, geometry=geom))
        except Exception:
            continue
    items.sort(key=lambda m: (m.natoms, m.name))
    return items[:k]


def run_gcp64(symbols: List[str], coords_ang: np.ndarray, method: str) -> Optional[float]:
    root = Path(__file__).resolve().parent.parent
    exe = root / 'gcp64'
    if not exe.exists():
        return None
    lines = [str(len(symbols)), 'validate']
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s} {x:.10f} {y:.10f} {z:.10f}")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        xyzp = td / 'mol.xyz'
        xyzp.write_text("\n".join(lines))
        out = subprocess.run([str(exe), xyzp.name, '-l', method], cwd=td, capture_output=True, text=True)
        m = re.search(r"Egcp:\s*([0-9Ee+\-\.]+)\s*/\s*\(a\.u\.\)", out.stdout)
        if not m:
            return None
        return float(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join('msr-acc', 'tae25'))
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--method', default='b3lyp/def2tzvp', help='gCP method label for both impls (e.g., b3lyp/def2tzvp)')
    args = ap.parse_args()

    src = Path(args.src)
    mols = list_smallest(src, args.k)
    if not mols:
        raise SystemExit(f'No molecules found in {src}')

    bohr_to_ang = 0.529177210903
    records = []
    misses = 0
    for m in mols:
        coords_ang = m.geometry if m.units.lower().startswith('ang') else (m.geometry * bohr_to_ang)
        Zmap = {
            'H':1,'He':2,'Li':3,'Be':4,'B':5,'C':6,'N':7,'O':8,'F':9,'Ne':10,
            'Na':11,'Mg':12,'Al':13,'Si':14,'P':15,'S':16,'Cl':17,'Ar':18,
            'K':19,'Ca':20,'Sc':21,'Ti':22,'V':23,'Cr':24,'Mn':25,'Fe':26,
            'Co':27,'Ni':28,'Cu':29,'Zn':30,'Ga':31,'Ge':32,'As':33,'Se':34,'Br':35,'Kr':36,
        }
        Z = np.array([Zmap[s] for s in m.symbols], dtype=np.int32)
        # ours (uses native support for def2-tzvp)
        e_np = gcp_energy_numpy(Z, coords_ang, method=args.method, units='Angstrom')
        # ref
        e_ref = run_gcp64(m.symbols, coords_ang, method=args.method)
        if e_ref is None:
            misses += 1
            continue
        records.append((m.name, m.natoms, e_np, e_ref, e_np - e_ref))

    if not records:
        print('No comparable records (gcp64 missing?)')
        return
    print(f'Compared {len(records)} molecules; skipped (no gcp64 or parse fail): {misses}')
    print('Name,N,Egcp_ours(Eh),Egcp_gcp64(Eh),Delta(Eh),Delta(kcal/mol)')
    EH2KCAL = 627.5094740631
    deltas = []
    for name, n, a, b, d in records:
        print(f'{name},{n},{a:.12f},{b:.12f},{d:.12e},{d*EH2KCAL:.9e}')
        deltas.append(d)
    deltas = np.array(deltas)
    mae = float(np.mean(np.abs(deltas)))
    mxe = float(np.max(np.abs(deltas)))
    print('\nSummary:')
    print(f'MAE(Eh)={mae:.12e} | Max|err|(Eh)={mxe:.12e}')
    print(f'MAE(kcal/mol)={mae*EH2KCAL:.9e} | Max|err|(kcal/mol)={mxe*EH2KCAL:.9e}')


if __name__ == '__main__':
    main()

