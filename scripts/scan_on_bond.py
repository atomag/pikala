#!/usr/bin/env python
"""
Rigid scan of a diatomic bond with the trained Skala XC in PySCF.

Example (scan O–N from 0.7 to 1.5 Å with D4):
  .venv/bin/python scripts/scan_on_bond.py \
    --atoms N O --start 0.7 --stop 1.5 --step 0.1 \
    --checkpoint work_tae_ddp_scf_e10/latest.pt --out work_scan_on.csv \
    --use-gpu4pyscf --amp --disp d4
"""

import argparse
import os
from typing import Tuple

import numpy as np
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import SkalaModel, SkalaConfig, attach_skala_xc


def build_diatomic(sym1: str, sym2: str, r_ang: float, mult: int = 2, basis: str = 'def2-svp'):
    from pyscf import gto
    mol = gto.Mole()
    mol.unit = 'Angstrom'
    mol.atom = f"{sym1} 0 0 0; {sym2} 0 0 {r_ang}"
    mol.basis = basis
    mol.charge = 0
    mol.spin = mult - 1
    mol.build()
    return mol


def _compute_dispersion(mol, disp: str = 'd4') -> float:
    """Compute dispersion energy (Hartree) using D4 (preferred) or D3.

    Strict for explicit choices: if disp=='d4' or 'd3' and not available, raises.
    """
    bohr_to_ang = 0.529177210903
    if disp == 'none':
        return 0.0
    Z = mol.atom_charges().astype(int)
    posA = mol.atom_coords() * bohr_to_ang
    func = 'b3lyp'
    # D4 via tad-dftd4
    if disp in ('auto','d4'):
        try:
            import torch
            from tad_dftd4 import damping as _tad_damping  # type: ignore
            from tad_dftd4.dispersion.d4 import DispD4  # type: ignore
            Zt = torch.as_tensor(Z, dtype=torch.int64)
            Xt = torch.as_tensor(posA, dtype=torch.float64)
            param = dict(_tad_damping.get_params(method='d4', functional=func))
            param.setdefault('s6', 1.0)
            param.setdefault('s9', 1.0)
            calc = DispD4(model='d4', dtype=torch.float64)
            e_atom = calc.calculate(numbers=Zt, positions=Xt, charge=torch.tensor(0.0, dtype=torch.float64), param=param)
            return float(e_atom.sum().cpu().item())
        except Exception:
            # dftd4.interface
            try:
                from dftd4.interface import DispersionModel as _D4Model, DampingParam as _D4Param  # type: ignore
                from tad_dftd4 import damping as _tad_damping  # type: ignore
                params = dict(_tad_damping.get_params(method='d4', functional=func))
                dp = _D4Param.new_param(
                    s6=float(params.get('s6', 1.0)),
                    s8=float(params.get('s8', 1.0)),
                    s9=float(params.get('s9', 1.0)),
                    a1=float(params.get('a1', 3.0)),
                    a2=float(params.get('a2', 5.0)),
                    alp=16.0,
                )
                dm = _D4Model(numbers=Z, positions=posA)
                out = dm.get_dispersion(dp, grad=False)
                return float(out['energy'])
            except Exception:
                if disp == 'd4':
                    raise RuntimeError('D4 requested but not available or failed')
                # else, continue to D3 if auto
                pass
    # D3 fallback (auto or explicit)
    if disp in ('auto','d3'):
        try:
            from dftd3.interface import DispersionModel, ModifiedRationalDampingParam
            dm = DispersionModel(numbers=Z, positions=posA)
            param = ModifiedRationalDampingParam(method=func)
            return float(dm.get_dispersion(param, grad=False)['energy'])
        except Exception:
            if disp == 'd3':
                raise RuntimeError('D3 requested but not available or failed')
            return 0.0
    return 0.0


def run_scf_energy(sym1: str, sym2: str, r: float, method: str, model: SkalaModel | None, device: torch.device,
                   grid_level: int, scf_max_cycle: int, use_gpu4pyscf: bool, amp: bool, disp: str,
                   chunk_size: int = 200_000) -> Tuple[float, float, float]:
    from pyscf import dft
    mol = build_diatomic(sym1, sym2, r)
    mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
    if use_gpu4pyscf:
        try:
            import gpu4pyscf  # noqa: F401
            if hasattr(mf, 'to_gpu'):
                mf = mf.to_gpu()
            else:
                try:
                    from gpu4pyscf.dft import rks as grks, uks as guks
                    mf = grks.RKS(mol) if mol.spin == 0 else guks.UKS(mol)
                except Exception:
                    pass
        except Exception:
            pass
    mf.grids.level = grid_level
    mf.conv_tol = 1e-9
    mf.max_cycle = scf_max_cycle
    if method.lower() == 'skala':
        assert model is not None, 'Skala method requires a loaded model'
        attach_skala_xc(mf, model, device=('cuda' if device.type == 'cuda' else 'cpu'), chunk_size=chunk_size)
        with torch.inference_mode(), torch.amp.autocast('cuda', enabled=amp):
            e = mf.kernel()
    else:
        mf.xc = 'B3LYP'
        with torch.inference_mode():
            e = mf.kernel()
    e_disp = _compute_dispersion(mol, disp=disp)
    return float(e), float(e_disp), float(e + e_disp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--atoms', nargs=2, default=['N', 'O'], help='two atoms, e.g., N O for N–O')
    ap.add_argument('--start', type=float, default=0.7)
    ap.add_argument('--stop', type=float, default=1.5)
    ap.add_argument('--step', type=float, default=0.1)
    ap.add_argument('--basis', default='def2-svp')
    ap.add_argument('--multiplicity', type=int, default=2)
    ap.add_argument('--grid-level', type=int, default=3)
    ap.add_argument('--scf-max-cycle', type=int, default=50)
    ap.add_argument('--method', choices=['skala','b3lyp'], default='skala')
    ap.add_argument('--checkpoint', default=None, help='Skala model checkpoint (.pt). For method=skala, if omitted, use --save-dir/latest.pt')
    ap.add_argument('--save-dir', default='work_tae_ddp_scf_e10')
    ap.add_argument('--out', default='work_scan_on.csv')
    ap.add_argument('--use-gpu4pyscf', action='store_true')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--disp', default='d4', choices=['auto','d4','d3','none'], help='dispersion model (default d4)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = None
    if args.method == 'skala':
        ck = args.checkpoint
        if ck is None:
            ck = os.path.join(args.save_dir, 'latest.pt')
        if not os.path.isfile(ck):
            raise FileNotFoundError(f'checkpoint not found: {ck}')
        model = SkalaModel(SkalaConfig(d_hid=256, d_nonl=16, l_max=3)).to(device)
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state.get('model', state))
        model.eval()

    sym1, sym2 = args.atoms
    rs = np.arange(args.start, args.stop + 1e-12, args.step)
    recs = []
    for r in rs:
        e, e_disp, e_tot = run_scf_energy(sym1, sym2, float(r), args.method, model, device,
                                          args.grid_level, args.scf_max_cycle,
                                          args.use_gpu4pyscf, args.amp, args.disp)
        recs.append((r, e, e_disp, e_tot))
        print(f"[{args.method}] r={r:.3f} A | E={e:.8f} Eh | Disp={e_disp:.8f} | E+Disp={e_tot:.8f}")

    # Save CSV
    with open(args.out, 'w') as f:
        # Keep column name E_d3_Ha for compatibility with existing analyzers
        f.write('r_ang,E_Ha,E_d3_Ha,E_total_Ha\n')
        for r, e, ed3, et in recs:
            f.write(f"{r:.6f},{e:.12f},{ed3:.12f},{et:.12f}\n")
    print(f"Wrote scan to {args.out}")


if __name__ == '__main__':
    main()
