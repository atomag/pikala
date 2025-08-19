#!/usr/bin/env python
"""
Analyze and benchmark two rigid bond scans (Skala vs B3LYP).

Inputs: CSVs with columns r_ang,E_Ha,E_d3_Ha,E_total_Ha.
Outputs:
  - Combined CSV with relative energies (kcal/mol) and deltas
  - Optional PNG plot
  - Console summary: RMSE/MAE of relative energies, equilibrium bond lengths

Example:
  .venv/bin/python scripts/analyze_scan.py \
    --skala-csv work_scan_on.csv --b3lyp-csv work_scan_on_b3lyp.csv \
    --out-csv work_scan_on_compare.csv --plot work_scan_on.png
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

EH2KCAL = 627.5094740631


def load_scan_csv(path: str):
    rows = []
    with open(path) as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append({
                'r': float(r['r_ang']),
                'E': float(r['E_total_Ha']),
            })
    rows.sort(key=lambda x: x['r'])
    return rows


def intersect_by_r(a, b):
    # Return aligned arrays on common r values
    ra = np.array([x['r'] for x in a])
    rb = np.array([x['r'] for x in b])
    common = sorted(set(ra).intersection(set(rb)))
    def pick(rows, rs):
        m = {x['r']: x['E'] for x in rows}
        return np.array([m[r] for r in rs], dtype=float)
    Ea = pick(a, common)
    Eb = pick(b, common)
    return np.array(common), Ea, Eb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skala-csv', required=True)
    ap.add_argument('--b3lyp-csv', required=True)
    ap.add_argument('--out-csv', default='scan_compare.csv')
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    A = load_scan_csv(args.skala_csv)
    B = load_scan_csv(args.b3lyp_csv)
    r, E_sk, E_b3 = intersect_by_r(A, B)
    if r.size == 0:
        raise RuntimeError('No overlapping r values between scans')

    # Relative energies (kcal/mol) w.r.t each method's minimum
    Erel_sk = (E_sk - E_sk.min()) * EH2KCAL
    Erel_b3 = (E_b3 - E_b3.min()) * EH2KCAL
    dErel = Erel_sk - Erel_b3

    # Metrics
    rmse = float(np.sqrt(np.mean(dErel**2)))
    mae = float(np.mean(np.abs(dErel)))
    rmin_sk = float(r[np.argmin(E_sk)])
    rmin_b3 = float(r[np.argmin(E_b3)])
    drmin = rmin_sk - rmin_b3

    print('Benchmark (relative energies wrt each minimum):')
    print(f'- Points: {len(r)}')
    print(f'- RMSE: {rmse:.3f} kcal/mol')
    print(f'- MAE:  {mae:.3f} kcal/mol')
    print(f'- r_min Skala: {rmin_sk:.3f} Å, B3LYP: {rmin_b3:.3f} Å, Δ: {drmin:+.3f} Å')

    # Write combined CSV
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['r_ang', 'E_skala_Ha', 'E_b3lyp_Ha', 'Erel_skala_kcal', 'Erel_b3lyp_kcal', 'delta_Erel_kcal'])
        for i in range(len(r)):
            w.writerow([f'{r[i]:.6f}', f'{E_sk[i]:.12f}', f'{E_b3[i]:.12f}', f'{Erel_sk[i]:.6f}', f'{Erel_b3[i]:.6f}', f'{dErel[i]:.6f}'])
    print(f'Wrote combined CSV to {args.out_csv}')

    # Optional plot
    if args.plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.figure(figsize=(5,4))
            plt.plot(r, Erel_sk, 'o-', label='Skala')
            plt.plot(r, Erel_b3, 's--', label='B3LYP')
            plt.xlabel('r (Å)')
            plt.ylabel('Relative energy (kcal/mol)')
            plt.legend()
            plt.tight_layout()
            plt.savefig(args.plot, dpi=150)
            print(f'Saved plot to {args.plot}')
        except Exception as e:
            print(f'[warn] failed to save plot: {e}')


if __name__ == '__main__':
    main()

