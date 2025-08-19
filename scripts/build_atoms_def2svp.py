#!/usr/bin/env python
"""
Build atomic shards (B3LYP/basis grids + features) for elements present
in a molecule dataset manifest. Includes D4 (preferred) or D3 energy, with
gCP=0 by definition for isolated atoms.

Defaults keep def2-SVP for backward compatibility but can be overridden.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
from pyscf import gto, dft

try:
    from dftd3.interface import DispersionModel as D3DispersionModel, ModifiedRationalDampingParam
    _HAVE_D3 = True
except Exception:
    _HAVE_D3 = False
try:
    import tad_dftd4 as _D4
    _HAVE_D4 = True
except Exception:
    try:
        import dftd4 as _D4
        _HAVE_D4 = True
    except Exception:
        _HAVE_D4 = False


# Ground-state atomic spins (multiplicity-1). Values cover common main-group elements.
ATOMIC_SPIN = {
    'H': 1, 'He': 0,
    'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2, 'F': 1, 'Ne': 0,
    'Na': 1, 'Mg': 0, 'Al': 1, 'Si': 2, 'P': 3, 'S': 2, 'Cl': 1, 'Ar': 0,
}


def collect_symbols(manifest_path: str) -> Set[str]:
    man = json.load(open(manifest_path))
    symbols: Set[str] = set()
    for row in man:
        meta = row.get('meta', {})
        src = meta.get('path')
        if not src:
            continue
        d = json.load(open(src))
        for sym in d['symbols']:
            symbols.add(sym)
    return symbols


def compute_atom(symbol: str, basis: str = 'def2-svp', grid_level: int = 3) -> Dict[str, np.ndarray | float | str | int]:
    mol = gto.Mole()
    mol.atom = [(symbol, (0.0, 0.0, 0.0))]
    mol.spin = ATOMIC_SPIN.get(symbol, 0)
    mol.charge = 0
    mol.basis = basis
    mol.build()

    if mol.spin == 0:
        mf = dft.RKS(mol)
    else:
        mf = dft.UKS(mol)
    mf.xc = 'B3LYP'
    mf.grids.level = grid_level
    mf.conv_tol = 1e-9
    e_tot = mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge for atom {symbol}")

    exc = float(mf.scf_summary.get('exc', 0.0)) if hasattr(mf, 'scf_summary') else 0.0
    # dispersion (atoms have zero interatomic pairs; keep for consistency, usually ~0)
    e_disp = 0.0
    try:
        Z = mol.atom_charges().astype(int)
        bohr_to_ang = 0.529177210903
        posA = mol.atom_coords() * bohr_to_ang
        if _HAVE_D4:
            if hasattr(_D4, 'get_dispersion'):
                e_disp = float(_D4.get_dispersion(numbers=Z, positions=posA, functional='b3lyp')['energy'])
            elif hasattr(_D4, 'calculate'):
                e_disp = float(_D4.calculate(numbers=Z, positions=posA, functional='b3lyp')['energy'])
        elif _HAVE_D3:
            dm = D3DispersionModel(numbers=Z, positions=posA)
            param = ModifiedRationalDampingParam(method='b3lyp')
            e_disp = float(dm.get_dispersion(param, grad=False)['energy'])
    except Exception:
        e_disp = 0.0

    ni = mf._numint
    coords = mf.grids.coords
    weights = mf.grids.weights
    ao = ni.eval_ao(mol, coords, deriv=2)
    dm1 = mf.make_rdm1()
    rho = ni.eval_rho(mol, ao, dm1, xctype='MGGA')

    # Handle both RKS and UKS eval_rho outputs
    if rho.shape[0] == 6:  # total quantities
        den = rho[0]
        gx, gy, gz = rho[1], rho[2], rho[3]
        tau = rho[5]
        mask = den >= 1e-8
        rho_u = 0.5 * den[mask]
        rho_d = rho_u.copy()
        g_u = np.stack([0.5 * gx[mask], 0.5 * gy[mask], 0.5 * gz[mask]], axis=-1)
        g_d = g_u.copy()
        tau_u = 0.5 * tau[mask]
        tau_d = tau_u.copy()
        coords = coords[mask]
        weights = weights[mask]
    else:  # expected shape (2,6,N)
        den_u, den_d = rho[0, 0], rho[1, 0]
        gux, guy, guz = rho[0, 1], rho[0, 2], rho[0, 3]
        gdx, gdy, gdz = rho[1, 1], rho[1, 2], rho[1, 3]
        tau_u, tau_d = rho[0, 5], rho[1, 5]
        den = den_u + den_d
        mask = den >= 1e-8
        rho_u, rho_d = den_u[mask], den_d[mask]
        g_u = np.stack([gux[mask], guy[mask], guz[mask]], axis=-1)
        g_d = np.stack([gdx[mask], gdy[mask], gdz[mask]], axis=-1)
        tau_u = tau_u[mask]
        tau_d = tau_d[mask]
        coords = coords[mask]
        weights = weights[mask]

    # gCP for isolated atom is 0 by definition (no pairs)
    e_gcp = 0.0

    return dict(
        symbol=symbol,
        Z=int(mol.atom_charges()[0]),
        coords=coords,
        weights=weights,
        atoms=mol.atom_coords(),
        rho_u=rho_u, rho_d=rho_d,
        g_u=g_u, g_d=g_d,
        tau_u=tau_u, tau_d=tau_d,
        etot=float(e_tot), exc=float(exc), e_disp=float(e_disp), e_gcp=float(e_gcp),
        etot_minus_exc=float(e_tot - exc + e_disp + e_gcp),
        spin=int(mol.spin),
    )


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Build atomic shards for a dataset (basis configurable)')
    ap.add_argument('--mol-manifest', required=True, help='path to molecules manifest.json')
    ap.add_argument('--out', required=True, help='output directory for atom shards')
    ap.add_argument('--basis', default='def2-svp', help='atomic basis (e.g., def2-svp, def2-tzvp)')
    ap.add_argument('--grid-level', type=int, default=3)
    ap.add_argument('--symbols', nargs='*', default=None, help='limit to these symbols')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.symbols:
        symbols = set(args.symbols)
    else:
        symbols = collect_symbols(args.mol_manifest)
    manifest = []
    for sym in sorted(symbols):
        try:
            rec = compute_atom(sym, basis=args.basis, grid_level=args.grid_level)
        except Exception as e:
            print(f"[skip] {sym}: {e}")
            continue
        npz_name = f"{sym}.npz"
        np.savez_compressed(out / npz_name,
                            coords=rec['coords'], weights=rec['weights'], atoms=rec['atoms'],
                            rho_u=rec['rho_u'], rho_d=rec['rho_d'], g_u=rec['g_u'], g_d=rec['g_d'],
                            tau_u=rec['tau_u'], tau_d=rec['tau_d'])
        manifest.append(dict(shard=npz_name, symbol=sym, Z=rec['Z'], spin=rec['spin'], scalars=dict(
            etot=rec['etot'], exc=rec['exc'], e_disp=rec.get('e_disp', 0.0), etot_minus_exc=rec['etot_minus_exc']
        )))
        print(f"[ok] {sym}: E={rec['etot']:.6f} e_disp={rec.get('e_disp',0.0):.6f}")

    with open(out / 'manifest.json', 'w') as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Wrote {len(manifest)} atoms to {out}")


if __name__ == '__main__':
    main()
