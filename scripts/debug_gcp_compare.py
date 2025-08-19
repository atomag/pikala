#!/usr/bin/env python
"""
Debug gCP: dump exponents, shells, and intermediate A_k/B_k/Bint terms for a diatomic
and compare to gcp64 outputs (Egcp and per-atom BSSE lines).

Usage:
  .venv/bin/python scripts/debug_gcp_compare.py --atoms B Cl --r 1.8 --method b3lyp/def2svp
  .venv/bin/python scripts/debug_gcp_compare.py --molecule data/msracc_s10_def2svp_gcp/manifest.json --index 3
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc.gcp_torch import gcp_debug_two_atom


ZMAP = {
    'H':1,'He':2,'Li':3,'Be':4,'B':5,'C':6,'N':7,'O':8,'F':9,'Ne':10,
    'Na':11,'Mg':12,'Al':13,'Si':14,'P':15,'S':16,'Cl':17,'Ar':18,
    'K':19,'Ca':20,'Sc':21,'Ti':22,'V':23,'Cr':24,'Mn':25,'Fe':26,
    'Co':27,'Ni':28,'Cu':29,'Zn':30,'Ga':31,'Ge':32,'As':33,'Se':34,'Br':35,'Kr':36,
}


def run_gcp64(sym1: str, sym2: str, r_ang: float, method: str) -> dict:
    tmp = Path('tmp_gcp_debug'); tmp.mkdir(exist_ok=True)
    xyz = f"2\n{sym1}{sym2}\n{sym1} 0 0 0\n{sym2} 0 0 {r_ang}\n"
    f = tmp / f"{sym1}{sym2}_{r_ang:.3f}.xyz"
    f.write_text(xyz)
    out = subprocess.run(['../gcp64', f.name, '-l', method], cwd=tmp, capture_output=True, text=True)
    text = out.stdout
    egcp = None
    m = re.search(r"Egcp:\s*([0-9Ee+\-\.]+)\s*/\s*\(a\.u\.\)", text)
    if m:
        egcp = float(m.group(1))
    # parse per-atom BSSE lines: last numeric on lines under the header
    bsse_vals = []
    capture = False
    for line in text.splitlines():
        if 'BSSE [kcal/mol]' in line:
            capture = True
            continue
        if capture:
            if line.strip() == '' or line.strip().startswith('**'):
                break
            parts = line.split()
            try:
                bsse = float(parts[-1])
                bsse_vals.append(bsse)
            except Exception:
                pass
            if len(bsse_vals) >= 2:
                break
    return {'egcp': egcp, 'bsse_kcal': bsse_vals, 'stdout': text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--atoms', nargs=2, default=None, help='two symbols, e.g., B Cl')
    ap.add_argument('--r', type=float, default=None, help='bond distance in Angstrom')
    ap.add_argument('--method', default='b3lyp/def2svp')
    ap.add_argument('--molecule', default=None, help='manifest.json path to pick a diatomic')
    ap.add_argument('--index', type=int, default=0)
    args = ap.parse_args()

    if args.atoms and args.r is not None:
        sym1, sym2 = args.atoms
        Z = np.array([ZMAP[sym1], ZMAP[sym2]], dtype=np.int32)
        xyz = np.array([[0,0,0],[0,0,args.r]], dtype=float)
        name = f"{sym1}{sym2}"
    elif args.molecule:
        man = json.load(open(args.molecule))
        row = man[args.index]
        d = json.load(open(row['meta']['path']))
        sym = d['symbols']
        geo = np.array(d['geometry'], dtype=float).reshape(-1,3)
        if len(sym) != 2:
            raise ValueError('Selected molecule is not diatomic')
        Z = np.array([ZMAP[sym[0]], ZMAP[sym[1]]], dtype=np.int32)
        # place second atom on z-axis preserving distance
        r = float(np.linalg.norm(geo[1]-geo[0]))
        xyz = np.array([[0,0,0],[0,0,r]], dtype=float)
        name = row['meta']['name']
    else:
        raise SystemExit('Provide --atoms A B --r dist or --molecule manifest.json --index i')

    dbg = gcp_debug_two_atom(Z, xyz, method=args.method, units='Angstrom')
    ref = run_gcp64(sym1 if args.atoms else name[0:1], sym2 if args.atoms else name[1:2], float(xyz[1,2]), args.method)

    print('=== gCP debug ===')
    print('Name:', name)
    print('Method:', args.method)
    print('Z:', dbg['Z'], 'r_bohr:', dbg['r_bohr'])
    print('p:', dbg['p'])
    print('shells:', dbg['shells'], 'za:', dbg['za'], 'vbasis:', dbg['vbasis'])
    print('Our ene_old (i->j, j->i):', dbg['ene_old'])
    print('Our ea per atom:', dbg['ea'])
    print('Our BSSE_kcal per atom:', dbg['BSSE_kcal'])
    print('Our Egcp (Ha):', dbg['Egcp'])
    print('gcp64 Egcp (Ha):', ref['egcp'], ' per-atom BSSE_kcal:', ref['bsse_kcal'])
    print('\n-- i -> j terms --')
    for k,v in dbg['i_to_j'].items():
        if isinstance(v, float):
            print(f"{k:10s}: {v:.10e}")
        else:
            print(f"{k:10s}: {v}")
    print('\n-- j -> i terms --')
    for k,v in dbg['j_to_i'].items():
        if isinstance(v, float):
            print(f"{k:10s}: {v:.10e}")
        else:
            print(f"{k:10s}: {v}")

    # Optional: write gcp64 stdout to a file for deeper inspection
    out_txt = Path('tmp_gcp_debug')/f'{name}_gcp64.txt'
    out_txt.write_text(ref['stdout'])
    print('Saved gcp64 output to', out_txt)


if __name__ == '__main__':
    main()
