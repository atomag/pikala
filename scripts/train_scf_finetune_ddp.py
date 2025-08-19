#!/usr/bin/env python
"""
DDP SCF fine-tuning on TAE reactions using envelope-theorem training.

Key idea:
- Run PySCF SCF with Skala model (via attach_skala_xc) to get self-consistent densities.
- Use envelope theorem: dE_tot/dθ at SCF ≈ dE_xc[ρ*]/dθ evaluated at converged density ρ*.
- For loss, use reaction energy built from SCF total energies (optionally + D3).
- For gradients, substitute ΔE_pred by a surrogate with the same value but gradient
  equal to the gradient of ΔE_xc part only: y = (ΔE_val - ΔE_xc.detach()) + ΔE_xc.

Launch (example):
  torchrun --standalone --nproc_per_node=4 .venv/bin/python scripts/train_scf_finetune_ddp.py \
    --data data/msracc_s100_def2svp --atoms data/msracc_s100_def2svp_atoms --epochs 5 --amp \
    --save-dir work_tae_ddp_mgpu_scf
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import SkalaConfig, SkalaModel, attach_skala_xc


# Ground-state atomic spins (multiplicity-1) used for atomic SCF runs
ATOMIC_SPIN = {
    'H': 1, 'He': 0,
    'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2, 'F': 1, 'Ne': 0,
    'Na': 1, 'Mg': 0, 'Al': 1, 'Si': 2, 'P': 3, 'S': 2, 'Cl': 1, 'Ar': 0,
}


try:
    from dftd3.interface import DispersionModel, ModifiedRationalDampingParam
    _HAVE_D3 = True
except Exception:
    _HAVE_D3 = False

# Prefer D4 if available (tad-dftd4 or dftd4)
try:
    import tad_dftd4 as _D4
    _HAVE_D4 = True
except Exception:
    try:
        import dftd4 as _D4
        _HAVE_D4 = True
    except Exception:
        _HAVE_D4 = False


@dataclass
class Reaction:
    molecule_shard: str
    stoich: List[Dict]
    target_delta_e: float
    weight: float


def iter_microbatches(G: int, micro: int) -> Iterator[slice]:
    i = 0
    while i < G:
        j = min(G, i + micro)
        yield slice(i, j)
        i = j


def build_mol_from_json(json_path: str, basis: str = 'def2-svp'):
    from pyscf import gto
    d = json.load(open(json_path))
    symbols = d['symbols']
    geom = np.array(d['geometry'], dtype=float).reshape(-1, 3)
    units = d.get('units') or 'Angstrom'
    charge = int(round(float(d.get('molecular_charge', 0.0))))
    mult = int(d.get('molecular_multiplicity', 1))
    mol = gto.Mole()
    mol.unit = units
    mol.atom = [(sym, tuple(xyz)) for sym, xyz in zip(symbols, geom)]
    mol.charge = charge
    mol.spin = mult - 1
    mol.basis = basis
    mol.build()
    return mol


def build_atom_mol(symbol: str, basis: str = 'def2-svp'):
    from pyscf import gto
    mol = gto.Mole()
    mol.atom = [(symbol, (0.0, 0.0, 0.0))]
    mol.spin = ATOMIC_SPIN.get(symbol, 0)
    mol.charge = 0
    mol.basis = basis
    mol.build()
    return mol


def _compute_dispersion(mol, disp: str = 'auto') -> float:
    """Compute dispersion energy (Hartree) using D4 (preferred) or D3.

    Uses tad-dftd4 DispD4 with internal EEQ charges when available; otherwise
    attempts dftd4.interface. D3(BJ) via dftd3.interface. Explicit requests
    are strict (no silent fallback).

    disp: 'auto'|'d4'|'d3'|'none'
    """
    bohr_to_ang = 0.529177210903
    if disp == 'none':
        return 0.0
    try:
        Z = mol.atom_charges().astype(int)
        posA = mol.atom_coords() * bohr_to_ang
    except Exception:
        return 0.0
    func = 'b3lyp'

    # D4 via tad-dftd4 (preferred)
    if disp in ('auto', 'd4'):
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
            # try classic dftd4 interface with parameter mapping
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
                    raise RuntimeError('D4 dispersion requested but not available or failed to compute')
                # else, continue to D3 path if auto
                pass

    # D3 as fallback only when disp == 'auto'
    if disp in ('auto', 'd3'):
        try:
            dm = DispersionModel(numbers=Z, positions=posA)
            param = ModifiedRationalDampingParam(method=func)
            return float(dm.get_dispersion(param, grad=False)['energy'])
        except Exception:
            if disp == 'd3':
                raise RuntimeError('D3 dispersion requested but not available or failed to compute')
            return 0.0

    return 0.0


def eval_mgga_features(mf) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute MGGA features at the current SCF density on mf.grids.
    Returns (coords, weights, atoms, rho_u, rho_d, g_u, g_d, tau_u, tau_d)

    Uses CPU NumInt for robustness, even if SCF ran on GPU (gpu4pyscf).
    """
    from pyscf.dft import numint as _numint
    ni_cpu = _numint.NumInt()
    mol = mf.mol
    # Pull coords/weights/DM to CPU numpy if they live on GPU
    coords = mf.grids.coords
    weights = mf.grids.weights
    if hasattr(coords, 'get'):
        coords = coords.get()
    if hasattr(weights, 'get'):
        weights = weights.get()
    dm = mf.make_rdm1()
    if hasattr(dm, 'get'):
        dm = dm.get()
    ao = ni_cpu.eval_ao(mol, coords, deriv=2)
    rho = ni_cpu.eval_rho(mol, ao, dm, xctype='MGGA')
    rho_arr = np.asarray(rho)
    if rho_arr.shape[0] == 6:
        # Total (spin-summed) quantities
        den = rho_arr[0]
        gx, gy, gz = rho_arr[1], rho_arr[2], rho_arr[3]
        tau = rho_arr[5]
        mask = den >= 1e-8
        coords = coords[mask]
        weights = weights[mask]
        rho_u = 0.5 * den[mask]
        rho_d = rho_u.copy()
        g_u = np.stack([0.5 * gx[mask], 0.5 * gy[mask], 0.5 * gz[mask]], axis=-1)
        g_d = g_u.copy()
        tau_u = 0.5 * tau[mask]
        tau_d = tau_u.copy()
    else:
        # Expected shape (2,6,N)
        den_u, den_d = rho_arr[0, 0], rho_arr[1, 0]
        gux, guy, guz = rho_arr[0, 1], rho_arr[0, 2], rho_arr[0, 3]
        gdx, gdy, gdz = rho_arr[1, 1], rho_arr[1, 2], rho_arr[1, 3]
        tau_u, tau_d = rho_arr[0, 5], rho_arr[1, 5]
        den = den_u + den_d
        mask = den >= 1e-8
        coords = coords[mask]
        weights = weights[mask]
        rho_u = den_u[mask]
        rho_d = den_d[mask]
        g_u = np.stack([gux[mask], guy[mask], guz[mask]], axis=-1)
        g_d = np.stack([gdx[mask], gdy[mask], gdz[mask]], axis=-1)
        tau_u = tau_u[mask]
        tau_d = tau_d[mask]
    atoms = mol.atom_coords()
    return coords, weights, atoms, rho_u, rho_d, g_u, g_d, tau_u, tau_d


def E_xc_from_features(model: SkalaModel, arrays: Dict[str, np.ndarray], device: torch.device, micro: int) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    atoms = torch.as_tensor(arrays['atoms'], dtype=dtype, device=device)
    coords = arrays['coords']
    weights = arrays['weights']
    rho_u = arrays['rho_u']
    rho_d = arrays['rho_d']
    g_u = arrays['g_u']
    g_d = arrays['g_d']
    tau_u = arrays['tau_u']
    tau_d = arrays['tau_d']
    E = torch.zeros((), dtype=dtype, device=device)
    G = coords.shape[0]
    for sl in iter_microbatches(G, micro):
        t_coords = torch.as_tensor(coords[sl], dtype=dtype, device=device)
        t_weights = torch.as_tensor(weights[sl], dtype=dtype, device=device)
        t_rho_u = torch.as_tensor(rho_u[sl], dtype=dtype, device=device)
        t_rho_d = torch.as_tensor(rho_d[sl], dtype=dtype, device=device)
        t_g_u = torch.as_tensor(g_u[sl], dtype=dtype, device=device)
        t_g_d = torch.as_tensor(g_d[sl], dtype=dtype, device=device)
        t_tau_u = torch.as_tensor(tau_u[sl], dtype=dtype, device=device)
        t_tau_d = torch.as_tensor(tau_d[sl], dtype=dtype, device=device)
        _, e_xc = model(t_rho_u, t_rho_d, t_g_u, t_g_d, t_tau_u, t_tau_d, t_coords, atoms, t_weights)
        E = E + (e_xc * t_weights).sum()
    return E


class TAEReactions(Dataset):
    def __init__(self, data_dir: str, atom_dir: str, index_file: str = 'tae_index.json'):
        self.data_dir = Path(data_dir)
        self.atom_dir = Path(atom_dir)
        self.reactions: List[Reaction] = []
        idx = json.load(open(self.data_dir / index_file))
        for r in idx:
            self.reactions.append(Reaction(
                molecule_shard=r['molecule_shard'],
                stoich=r['stoich'],
                target_delta_e=float(r['target_delta_e']),
                weight=float(r['weight']),
            ))

    def __len__(self) -> int:
        return len(self.reactions)

    def __getitem__(self, i: int) -> Reaction:
        return self.reactions[i]


def collate_keep(batch):
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join('data', 'msracc_s100_def2svp'))
    ap.add_argument('--atoms', default=os.path.join('data', 'msracc_s100_def2svp_atoms'))
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--micro-grids', type=int, default=200_000)
    ap.add_argument('--save-dir', default='work_tae_ddp_scf')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--index-file', default='tae_index.json', help='reaction index file in data dir')
    ap.add_argument('--grid-level', type=int, default=3)
    ap.add_argument('--scf-max-cycle', type=int, default=128)
    ap.add_argument('--scf-conv-tol', type=float, default=1e-7)
    ap.add_argument('--xc-chunk', type=int, default=200_000, help='chunk for PySCF eval_xc bridge')
    # SCF loop policy
    ap.add_argument('--scf-warm-cycles', type=int, default=8, help='warm-up SCF cycles with heuristics before final clean pass')
    ap.add_argument('--scf-warm-grid-level', type=int, default=1, help='grid level for warm-up phase')
    ap.add_argument('--scf-level-shift', type=float, default=0.5, help='level shift (Eh) during warm-up phase (set 0 to disable)')
    ap.add_argument('--scf-damp', type=float, default=0.3, help='density mixing damping during warm-up phase (0..1)')
    ap.add_argument('--scf-ediis-warm', dest='scf_ediis_warm', action='store_true', help='use EDIIS during warm-up phase, then DIIS in final')
    ap.add_argument('--no-scf-ediis-warm', dest='scf_ediis_warm', action='store_false', help='disable EDIIS in warm-up phase')
    ap.add_argument('--scf-diis-space', type=int, default=14, help='DIIS subspace size for final phase')
    ap.add_argument('--scf-diis-start', type=int, default=4, help='DIIS start cycle for final phase')
    ap.add_argument('--scf-smearing-mha', type=float, default=1.0, help='Fermi smearing in mHa during warm-up (0 disables)')
    ap.add_argument('--scf-newton-fallback', dest='scf_newton_fallback', action='store_true', help='if final phase fails, try a short Newton solve as fallback')
    ap.add_argument('--no-scf-newton-fallback', dest='scf_newton_fallback', action='store_false', help='disable Newton fallback')
    ap.set_defaults(scf_ediis_warm=True, scf_newton_fallback=True)
    ap.add_argument('--disp', default='auto', choices=['auto','d4','d3','none'], help='dispersion model at runtime (D4 preferred, D3 fallback)')
    ap.add_argument('--use-gpu4pyscf', action='store_true', help='accelerate SCF with gpu4pyscf if available')
    ap.add_argument('--refresh-scf-steps', type=int, default=0, help='reuse cached SCF features/energies for this many steps before refreshing (0=always refresh)')
    ap.add_argument('--resume', action='store_true', help='auto-resume from latest checkpoint in save-dir')
    ap.add_argument('--resume-from', default=None, help='path to checkpoint .pt to resume from')
    # Cache/status handling
    ap.add_argument('--skip-failed-cache', dest='skip_failed_cache', action='store_true', help='skip molecules marked failed in data/_status cache')
    ap.add_argument('--no-skip-failed-cache', dest='skip_failed_cache', action='store_false', help='do not skip failed cache entries')
    ap.add_argument('--status-dir', default=None, help='path to status cache dir (default: <data>/_status)')
    ap.set_defaults(skip_failed_cache=True)
    # SCF policy presets
    ap.add_argument('--scf-policy', default='default', choices=['default','stable','fast'], help='SCF preset: stable (more robust), fast (more aggressive)')
    args = ap.parse_args()

    use_ddp = 'RANK' in os.environ or 'LOCAL_RANK' in os.environ
    rank = 0
    world = 1
    if use_ddp and not dist.is_initialized():
        dist.init_process_group('nccl')
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local)
        # Align CuPy device with local rank when using gpu4pyscf
        if '--use-gpu4pyscf' in sys.argv:
            try:
                import cupy as cp
                cp.cuda.Device(local).use()
            except Exception as e:
                if rank == 0:
                    print(f"[gpu4pyscf] CuPy device select failed: {e}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Apply SCF policy presets
    if args.scf_policy == 'stable':
        args.scf_warm_cycles = 0
        args.scf_level_shift = 0.0
        args.scf_damp = 0.0
        args.scf_conv_tol = 1e-9
        args.scf_max_cycle = max(args.scf_max_cycle, 200)
        args.scf_diis_space = max(args.scf_diis_space, 20)
        args.scf_diis_start = 1
        args.scf_warm_grid_level = args.grid_level
        args.scf_newton_fallback = True
    elif args.scf_policy == 'fast':
        args.scf_warm_cycles = 8
        args.scf_warm_grid_level = 1
        args.scf_level_shift = 0.5
        args.scf_damp = 0.3
        args.scf_conv_tol = 1e-7
        args.scf_max_cycle = 128
        args.scf_diis_space = 14
        args.scf_diis_start = 4

    # Load manifests to map shards to source JSONs
    mol_manifest = json.load(open(Path(args.data) / 'manifest.json'))
    mol_map = {row['shard']: row for row in mol_manifest}

    ds_full = TAEReactions(args.data, args.atoms, index_file=args.index_file)
    # Optional: filter out failed molecules per status cache
    status_dir = Path(args.status_dir) if args.status_dir else (Path(args.data) / '_status')
    if args.skip_failed_cache and status_dir.exists():
        try:
            # Build accepted indices by checking status files for each reaction's molecule
            mol_manifest = json.load(open(Path(args.data) / 'manifest.json'))
            shard_to_row = {row['shard']: row for row in mol_manifest}
            idx_all = []
            orig_total = len(ds_full)
            for i, r in enumerate(ds_full.reactions):
                mrow = shard_to_row.get(r.molecule_shard)
                if not mrow:
                    # If the molecule shard is not in manifest, skip this reaction
                    continue
                shard = mrow['shard']
                try:
                    idx_prefix = shard.split('_', 1)[0]
                    idx_int = int(idx_prefix)
                except Exception:
                    idx_int = i
                name = mrow.get('meta', {}).get('name') or Path(mrow.get('meta', {}).get('path','')).stem
                st_path = status_dir / f"{idx_int:04d}_{name}.json"
                status = None
                if st_path.exists():
                    try:
                        st = json.load(open(st_path))
                        status = st.get('status')
                    except Exception:
                        status = None
                # Skip reactions whose source molecule was marked failed by the builder
                if status == 'failed':
                    continue
                idx_all.append(i)
            # Reduce dataset to accepted indices
            if len(idx_all) < orig_total:
                class _SubDS(Dataset):
                    def __init__(self, base, ids):
                        self.base, self.ids = base, ids
                    def __len__(self):
                        return len(self.ids)
                    def __getitem__(self, i):
                        return self.base[int(self.ids[i])]
                ds_full = _SubDS(ds_full, idx_all)
                if rank == 0:
                    print(f"[status-skip] using {len(idx_all)}/{orig_total} reactions after skipping cached failures")
        except Exception as e:
            if rank == 0:
                print(f"[status-skip] failed to apply status cache filter: {e}")
    N = len(ds_full)
    n_val = max(1, int(N * args.val_frac))
    idx = np.arange(N)
    train_idx, val_idx = idx[n_val:], idx[:n_val]

    class _Sub(Dataset):
        def __init__(self, base, ids):
            self.base, self.ids = base, ids
        def __len__(self):
            return len(self.ids)
        def __getitem__(self, i):
            return self.base[int(self.ids[i])]

    train_ds = _Sub(ds_full, train_idx)
    val_ds = _Sub(ds_full, val_idx)

    ts = DistributedSampler(train_ds, shuffle=True) if world > 1 else None
    vs = DistributedSampler(val_ds, shuffle=False) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1, sampler=ts, shuffle=(ts is None), collate_fn=collate_keep)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=vs, shuffle=False, collate_fn=collate_keep)

    # Model & optimizer
    model = SkalaModel(SkalaConfig(d_hid=256, d_nonl=16, l_max=3)).to(device)
    try:
        from transformers.optimization import Adafactor as HFAdafactor
        opt = HFAdafactor(model.parameters(), lr=args.lr, scale_parameter=True, relative_step=False)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    os.makedirs(args.save_dir, exist_ok=True)

    # Resume helper (align with other trainers)
    def _find_ckpt_for_resume() -> str | None:
        if args.resume_from and os.path.isfile(args.resume_from):
            return args.resume_from
        latest = os.path.join(args.save_dir, 'latest.pt')
        if os.path.isfile(latest):
            return latest
        try:
            eps = [f for f in os.listdir(args.save_dir) if f.startswith('model_ep') and f.endswith('.pt')]
            if not eps:
                return None
            eps.sort(reverse=True)
            return os.path.join(args.save_dir, eps[0])
        except Exception:
            return None

    # LR schedule (cosine with warmup ~10% of total steps)
    global_step = 0
    def lr_for_step(step: int) -> float:
        warmup = max(1, int(0.1 * len(train_loader) * max(1, args.epochs)))
        maxlr = args.lr
        if step <= warmup:
            return maxlr * step / warmup
        total_steps = max(1, len(train_loader) * args.epochs)
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * maxlr * (1.0 + math.cos(math.pi * t))

    avg_buf = deque(maxlen=200)
    def snapshot_params():
        return [p.detach().float().cpu().clone() for p in model.parameters() if p.requires_grad]

    # Cache previous density matrices for faster SCF
    dm_cache: Dict[str, np.ndarray] = {}
    # SCF cache for features and values across steps/epochs
    scf_cache: Dict[str, Dict] = {}
    cache_stats = {'hits': 0, 'misses': 0}

    def _build_mf(mol, use_gpu: bool):
        from pyscf import dft
        mf0 = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
        if use_gpu:
            try:
                import gpu4pyscf  # noqa: F401
                if hasattr(mf0, 'to_gpu'):
                    mf0 = mf0.to_gpu()
                else:
                    try:
                        from gpu4pyscf.dft import rks as grks, uks as guks
                        mf0 = grks.RKS(mol) if mol.spin == 0 else guks.UKS(mol)
                    except Exception:
                        pass
            except Exception:
                pass
        return mf0

    def _scf_two_stage(mol, model: SkalaModel, dm0, use_gpu: bool):
        """Two-stage SCF: warm-up with heuristics, then final clean pass.

        Returns (mf_final, e_tot)
        """
        from pyscf import dft, scf as _scf
        # Warm-up
        mf_w = _build_mf(mol, use_gpu)
        mf_w.grids.level = max(0, int(args.scf_warm_grid_level))
        mf_w.max_cycle = max(0, int(args.scf_warm_cycles))
        mf_w.conv_tol = args.scf_conv_tol
        try:
            mf_w.diis_space = args.scf_diis_space
        except Exception:
            pass
        if args.scf_ediis_warm:
            try:
                mf_w.diis = _scf.diis.EDIIS(mf_w)
            except Exception:
                pass
        if args.scf_level_shift and args.scf_level_shift > 0:
            mf_w.level_shift = float(args.scf_level_shift)
        if args.scf_damp and args.scf_damp > 0:
            mf_w.damp = float(args.scf_damp)
        if (not use_gpu) and args.scf_smearing_mha and args.scf_smearing_mha > 0:
            try:
                sigma = float(args.scf_smearing_mha) * 1e-3  # mHa -> Ha
                mf_w = _scf.addons.smearing_(mf_w, sigma=sigma)
            except Exception:
                pass
        attach_skala_xc(mf_w, model, device=('cuda' if device.type == 'cuda' else 'cpu'), chunk_size=args.xc_chunk)
        with torch.inference_mode():
            e_w = mf_w.kernel(dm0=dm0)
        dm_w = None
        try:
            dm_w = mf_w.make_rdm1()
        except Exception:
            pass

        # Final clean pass
        mf = _build_mf(mol, use_gpu)
        mf.grids.level = args.grid_level
        mf.max_cycle = args.scf_max_cycle
        mf.conv_tol = args.scf_conv_tol
        # Ensure no damping/shift
        if hasattr(mf, 'level_shift'):
            mf.level_shift = 0.0
        if hasattr(mf, 'damp'):
            mf.damp = 0.0
        # Hybrid EDIIS -> DIIS switching in the final pass
        try:
            mf.diis_space = args.scf_diis_space
            mf.diis_start_cycle = 1
            mf.diis = _scf.diis.EDIIS(mf)
        except Exception:
            pass
        # Switch criteria: after >=4 cycles and residual drops by x10
        _final_switch_min_cycles = 4
        _final_switch_factor = 10.0
        _ft_state = {'ddm0': None, 'switched': False}
        def _final_cb(envs):
            try:
                c = envs.get('cycle', None)
                ddm = envs.get('norm_ddm', None)
                if ddm is None:
                    ddm = envs.get('drho', None)
                if _ft_state['ddm0'] is None and ddm is not None:
                    _ft_state['ddm0'] = float(ddm)
                if (not _ft_state['switched']) and (c is not None) and (int(c) + 1 >= _final_switch_min_cycles):
                    ok_drop = False
                    if (_ft_state['ddm0'] is not None) and (ddm is not None) and (_ft_state['ddm0'] > 0):
                        try:
                            ok_drop = (float(ddm) <= (float(_ft_state['ddm0']) / _final_switch_factor))
                        except Exception:
                            ok_drop = False
                    if ok_drop or (int(c) + 1 >= _final_switch_min_cycles):
                        try:
                            mf.diis = _scf.diis.DIIS(mf)
                            mf.diis_start_cycle = 1
                            _ft_state['switched'] = True
                        except Exception:
                            pass
            except Exception:
                pass
        try:
            mf.callback = _final_cb
        except Exception:
            pass
        attach_skala_xc(mf, model, device=('cuda' if device.type == 'cuda' else 'cpu'), chunk_size=args.xc_chunk)
        with torch.inference_mode():
            e_tot = mf.kernel(dm0=dm_w if dm_w is not None else dm0)
        if (not getattr(mf, 'converged', False)) and args.scf_newton_fallback:
            try:
                mfN = mf.newton()
                with torch.inference_mode():
                    e_tot = mfN.kernel(dm0=mf.make_rdm1())
                mf = mfN
            except Exception:
                pass
        return mf, e_tot

    def run_scf_and_excterms_for_mol(json_path: str) -> Tuple[float, float, torch.Tensor]:
        """Run SCF (or reuse cached) for a molecule and return (E_tot, E_disp, E_xc).
        E_xc carries gradients; E_tot/E_disp are floats.
        """
        from pyscf import dft
        key = f"mol:{json_path}"
        rec = scf_cache.get(key)
        refresh_needed = True
        if rec is not None and args.refresh_scf_steps > 0:
            if global_step - int(rec.get('step', -10**9)) < args.refresh_scf_steps:
                refresh_needed = False
        if not refresh_needed and rec is not None:
            cache_stats['hits'] += 1
            e_tot = rec['E_tot']
            e_disp = rec['E_disp']
            arrays = rec['arrays']
        else:
            cache_stats['misses'] += 1
            mol = build_mol_from_json(json_path)
            dm0 = dm_cache.get(json_path)
            mf, e_tot = _scf_two_stage(mol, model, dm0, args.use_gpu4pyscf)
            if getattr(mf, 'converged', False):
                try:
                    dm_cache[json_path] = mf.make_rdm1()
                except Exception:
                    pass
            e_disp = _compute_dispersion(mol, disp=args.disp)
            coords, weights, atoms, rho_u, rho_d, g_u, g_d, tau_u, tau_d = eval_mgga_features(mf)
            arrays = dict(coords=coords, weights=weights, atoms=atoms, rho_u=rho_u, rho_d=rho_d, g_u=g_u, g_d=g_d, tau_u=tau_u, tau_d=tau_d)
            scf_cache[key] = {'E_tot': float(e_tot), 'E_disp': float(e_disp), 'arrays': arrays, 'step': int(global_step)}
        with torch.amp.autocast('cuda', enabled=args.amp):
            E_xc = E_xc_from_features(model, arrays, device, args.micro_grids)
        return float(e_tot), float(e_disp), E_xc

    def run_scf_and_excterms_for_atom(symbol: str) -> Tuple[float, float, torch.Tensor]:
        from pyscf import dft
        key = f"atom:{symbol}"
        rec = scf_cache.get(key)
        refresh_needed = True
        if rec is not None and args.refresh_scf_steps > 0:
            if global_step - int(rec.get('step', -10**9)) < args.refresh_scf_steps:
                refresh_needed = False
        if not refresh_needed and rec is not None:
            cache_stats['hits'] += 1
            e_tot = rec['E_tot']
            e_disp = rec['E_disp']
            arrays = rec['arrays']
        else:
            cache_stats['misses'] += 1
            mol = build_atom_mol(symbol)
            dm0 = dm_cache.get(key)
            mf, e_tot = _scf_two_stage(mol, model, dm0, args.use_gpu4pyscf)
            if getattr(mf, 'converged', False):
                try:
                    dm_cache[key] = mf.make_rdm1()
                except Exception:
                    pass
            e_disp = 0.0
            coords, weights, atoms, rho_u, rho_d, g_u, g_d, tau_u, tau_d = eval_mgga_features(mf)
            arrays = dict(coords=coords, weights=weights, atoms=atoms, rho_u=rho_u, rho_d=rho_d, g_u=g_u, g_d=g_d, tau_u=tau_u, tau_d=tau_d)
            scf_cache[key] = {'E_tot': float(e_tot), 'E_disp': float(e_disp), 'arrays': arrays, 'step': int(global_step)}
        with torch.amp.autocast('cuda', enabled=args.amp):
            E_xc = E_xc_from_features(model, arrays, device, args.micro_grids)
        return float(e_tot), float(e_disp), E_xc

    # Auto-resume
    best = float('inf')
    start_epoch = 1
    global_step = 0
    if args.resume:
        ck = _find_ckpt_for_resume()
        if ck:
            try:
                ckpt = torch.load(ck, map_location=device)
                model.load_state_dict(ckpt.get('model', ckpt))
                if 'opt' in ckpt:
                    try:
                        opt.load_state_dict(ckpt['opt'])
                    except Exception:
                        pass
                if 'scaler' in ckpt:
                    try:
                        scaler.load_state_dict(ckpt['scaler'])
                    except Exception:
                        pass
                start_epoch = int(ckpt.get('epoch', start_epoch))
                global_step = int(ckpt.get('global_step', global_step))
                best = float(ckpt.get('best_mae', best))
                if rank == 0:
                    print(f"[resume] loaded {ck} epoch={start_epoch} global_step={global_step} best_mae={best}")
            except Exception as e:
                if rank == 0:
                    print(f"[resume] failed to load {ck}: {e}")

    def run_epoch(loader: DataLoader, train_mode: bool) -> Dict[str, float]:
        model.train(train_mode)
        sum_loss = torch.zeros((), device=device)
        sum_mae = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        nonlocal global_step
        for batch in loader:
            r: Reaction = batch[0]
            mrow = mol_map[r.molecule_shard]
            json_path = mrow['meta']['path']

            # Run SCF and E_xc on molecule
            E_mol, E_disp_mol, E_xc_mol = run_scf_and_excterms_for_mol(json_path)
            # Accumulate atoms
            E_atoms_val = 0.0
            E_xc_atoms = None
            for term in r.stoich:
                sym = term['symbol']
                cnt = int(term['count'])
                E_atom, E_disp_atom, E_xc_atom = run_scf_and_excterms_for_atom(sym)
                E_atoms_val += cnt * (E_atom + E_disp_atom)
                E_xc_atoms = (E_xc_atoms + cnt * E_xc_atom) if (E_xc_atoms is not None) else (cnt * E_xc_atom)

            # Predicted and target
            dE_pred_val = E_atoms_val - (E_mol + E_disp_mol)
            dE_tgt = torch.as_tensor(r.target_delta_e, dtype=E_xc_mol.dtype, device=device)
            w = torch.as_tensor(r.weight, dtype=E_xc_mol.dtype, device=device)

            # Envelope-theorem surrogate: value from SCF totals; gradient from E_xc terms
            dE_grad = E_xc_atoms - E_xc_mol
            dE_pred = (torch.as_tensor(dE_pred_val, dtype=dE_grad.dtype, device=device) - dE_grad.detach()) + dE_grad

            loss = w * (dE_pred - dE_tgt) ** 2

            if train_mode:
                lr_val = lr_for_step(global_step)
                for g in opt.param_groups:
                    g['lr'] = lr_val
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                avg_buf.append(snapshot_params())
                global_step += 1

            sum_loss += loss.detach()
            sum_mae += torch.abs(torch.as_tensor(dE_pred_val, dtype=E_xc_mol.dtype, device=device) - dE_tgt).detach()
            count += torch.ones((), device=device)

        if world > 1:
            for t in (sum_loss, sum_mae, count):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return {'loss': (sum_loss / count).item(), 'mae': (sum_mae / count).item()}

    for ep in range(start_epoch, args.epochs + 1):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        if rank == 0:
            print(f"epoch {ep:03d} | train loss {tr['loss']:.6e} mae {tr['mae']:.6e} | val loss {va['loss']:.6e} mae {va['mae']:.6e}")
            if cache_stats['hits'] + cache_stats['misses'] > 0:
                total = cache_stats['hits'] + cache_stats['misses']
                hit_rate = cache_stats['hits'] / total
                print(f"cache hits {cache_stats['hits']} misses {cache_stats['misses']} (hit-rate {hit_rate:.2%})")
            cache_stats['hits'] = cache_stats['misses'] = 0
            full_state = {
                'model': model.state_dict(),
                'epoch': ep,
                'opt': opt.state_dict(),
                'global_step': global_step,
                'scaler': scaler.state_dict(),
                'best_mae': best,
            }
            torch.save(full_state, os.path.join(args.save_dir, f'model_ep{ep:03d}.pt'))
            torch.save(full_state, os.path.join(args.save_dir, 'latest.pt'))
            if va['mae'] < best:
                best = va['mae']
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'model_best.pt'))
            if len(avg_buf) > 0:
                avg = [torch.stack([snap[i] for snap in list(avg_buf)], dim=0).mean(dim=0) for i,_ in enumerate(avg_buf[0])]
                state = model.state_dict()
                i = 0
                for name, param in model.named_parameters():
                    state[name].copy_(avg[i].to(param.device).to(param.dtype))
                    i += 1
                torch.save(state, os.path.join(args.save_dir, 'model_avg.pt'))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
