#!/usr/bin/env python
"""
Validate D4 dispersion availability and results using tad-dftd4 (preferred)
and optionally cross-check with dftd4 if present.

Defaults to the 10 smallest molecules from msr-acc/tae25 and functional B3LYP.

Usage:
  .venv/bin/python scripts/validate_d4.py
  .venv/bin/python scripts/validate_d4.py --k 20 --functional b3lyp --src msr-acc/tae25
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np


@dataclass
class Mol:
    name: str
    symbols: List[str]
    coords_ang: np.ndarray  # (N,3) Angstrom


def list_smallest(src: Path, k: int) -> List[Mol]:
    items = []
    tmp = []
    for p in sorted(src.glob('*.json')):
        try:
            d = json.load(open(p))
            symbols = list(d['symbols'])
            geom = np.array(d['geometry'], dtype=float).reshape(-1, 3)
            units = d.get('units') or 'Angstrom'
            if not units.lower().startswith('ang'):
                bohr_to_ang = 0.529177210903
                geom = geom * bohr_to_ang
            name = d.get('name', p.stem)
            tmp.append((len(symbols), name, symbols, geom))
        except Exception:
            continue
    tmp.sort(key=lambda t: (t[0], t[1]))
    for n, name, symbols, geom in tmp[:k]:
        items.append(Mol(name=name, symbols=symbols, coords_ang=geom))
    return items


def d4_tad_energy(numbers: np.ndarray, positions_ang: np.ndarray, functional: str) -> Optional[float]:
    """Compute D4 via tad-dftd4 DispD4.calculate with params from damping.get_params."""
    try:
        import torch
        from tad_dftd4 import damping
        from tad_dftd4.dispersion.d4 import DispD4
    except Exception:
        return None
    try:
        Z = torch.as_tensor(numbers, dtype=torch.int64)
        pos = torch.as_tensor(positions_ang, dtype=torch.float64)
        charge = torch.tensor(0.0, dtype=torch.float64)
        param = dict(damping.get_params(method='d4', functional=functional))
        param.setdefault('s6', 1.0)
        param.setdefault('s9', 1.0)
        calc = DispD4(model='d4', dtype=torch.float64)
        # Let EEQ charges be computed internally by leaving q unset
        e_atom = calc.calculate(numbers=Z, positions=pos, charge=charge, param=param)
        return float(e_atom.sum().cpu().item())
    except Exception:
        return None


def d4_alt_energy(numbers: np.ndarray, positions_ang: np.ndarray, functional: str) -> Optional[float]:
    """Compute D4 via dftd4.interface using parameters mapped from tad_dftd4.damping."""
    try:
        from dftd4.interface import DispersionModel, DampingParam
        from tad_dftd4 import damping
    except Exception:
        return None
    try:
        params = dict(damping.get_params(method='d4', functional=functional))
        s8 = float(params.get('s8', 1.0))
        a1 = float(params.get('a1', 3.0))
        a2 = float(params.get('a2', 5.0))
        s6 = float(params.get('s6', 1.0))
        s9 = float(params.get('s9', 1.0))
        dp = DampingParam.new_param(s6=s6, s8=s8, s9=s9, a1=a1, a2=a2, alp=16.0)
        dm = DispersionModel(numbers=numbers.astype(int), positions=positions_ang.astype(float))
        out = dm.get_dispersion(dp, grad=False)
        return float(out['energy'])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join('msr-acc', 'tae25'))
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--functional', default='b3lyp')
    args = ap.parse_args()

    src = Path(args.src)
    mols = list_smallest(src, args.k)
    if not mols:
        raise SystemExit(f'No molecules found in {src}')

    def sym_to_Z(sym: List[str]) -> np.ndarray:
        ZMAP = {
            'H':1,'He':2,'Li':3,'Be':4,'B':5,'C':6,'N':7,'O':8,'F':9,'Ne':10,
            'Na':11,'Mg':12,'Al':13,'Si':14,'P':15,'S':16,'Cl':17,'Ar':18,
            'K':19,'Ca':20,'Sc':21,'Ti':22,'V':23,'Cr':24,'Mn':25,'Fe':26,
            'Co':27,'Ni':28,'Cu':29,'Zn':30,'Ga':31,'Ge':32,'As':33,'Se':34,'Br':35,'Kr':36,
        }
        return np.array([ZMAP[s] for s in sym], dtype=np.int32)

    rows = []
    n_ok = 0
    n_alt = 0
    for m in mols:
        Z = sym_to_Z(m.symbols)
        e_tad = d4_tad_energy(Z, m.coords_ang, args.functional)
        e_alt = d4_alt_energy(Z, m.coords_ang, args.functional)
        if e_tad is not None:
            n_ok += 1
        if e_alt is not None:
            n_alt += 1
        rows.append((m.name, len(m.symbols), e_tad, e_alt, (None if (e_tad is None or e_alt is None) else (e_tad - e_alt))))

    print(f'Molecules tested: {len(rows)} | tad-dftd4 ok: {n_ok} | dftd4 ok: {n_alt}')
    print('Name,N,E_tad_d4(Eh),E_dftd4(Eh),Delta(Eh)')
    for name, n, a, b, d in rows:
        a_str = f'{a:.12f}' if a is not None else 'None'
        b_str = f'{b:.12f}' if b is not None else 'None'
        d_str = f'{d:.12e}' if d is not None else 'None'
        print(f'{name},{n},{a_str},{b_str},{d_str}')


if __name__ == '__main__':
    main()
