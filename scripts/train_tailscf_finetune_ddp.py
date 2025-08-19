#!/usr/bin/env python
"""
DDP SCF fine-tuning using saved converged AO matrices as the starting point (dm0).

Loads packed lower-triangular S, H_core, P_u, P_d (and optionally F_u, F_d) from
each molecule's NPZ shard, unpacks to full symmetric AO matrices, performs
sanity checks and optional McWeeny purification in the S-orthonormal basis, and
starts SCF with dm0=(P_u, P_d) (or P=P_u+P_d for RKS). SCF uses the current
Skala XC via attach_skala_xc; EDIIS->DIIS hybrid switching is applied in the
final pass.

Launch (example):
  torchrun --standalone --nproc_per_node=4 .venv/bin/python scripts/train_tailscf_finetune_ddp.py \
    --data data/msracc_s1000_def2tzvp_v2 --atoms data/msracc_s1000_def2tzvp_v2_atoms --epochs 5 --amp
"""

from __future__ import annotations

import argparse
import json
import os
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


def unpack_lt(packed: np.ndarray, n: int) -> np.ndarray:
    M = np.zeros((n, n), dtype=packed.dtype)
    idx = np.tril_indices(n)
    M[idx] = packed
    M = M + M.T - np.diag(np.diag(M))
    return M


def symm_orth(S: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    # X so that X^T S X = I
    w, U = np.linalg.eigh((S + S.T) * 0.5)
    w = np.clip(w, eps, None)
    X = U @ np.diag(w ** -0.5) @ U.T
    return X


def purify_density(P: np.ndarray, S: np.ndarray, do_purify: bool) -> np.ndarray:
    if not do_purify:
        return P
    X = symm_orth(S)
    Pbar = X.T @ P @ X
    Pbar2 = Pbar @ Pbar
    Pbar3 = Pbar2 @ Pbar
    Pbar = 3 * Pbar2 - 2 * Pbar3
    # back transform: P = X^{-T} Pbar X^{-1}
    # Since X is SPD, X^{-1} = U diag(sqrt(w)) U^T for S, but compute explicitly
    Xinv = np.linalg.inv(X)
    P = Xinv.T @ Pbar @ Xinv
    P = (P + P.T) * 0.5
    return P


def eval_mgga_features(mf) -> Dict[str, np.ndarray]:
    from pyscf.dft import numint as _numint
    ni_cpu = _numint.NumInt()
    mol = mf.mol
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
    return dict(coords=coords, weights=weights, atoms=atoms, rho_u=rho_u, rho_d=rho_d, g_u=g_u, g_d=g_d, tau_u=tau_u, tau_d=tau_d)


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
    ap.add_argument('--save-dir', default='work_tailscf_ddp')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--index-file', default='tae_index.json', help='reaction index file in data dir')
    ap.add_argument('--grid-level', type=int, default=3)
    ap.add_argument('--scf-max-cycle', type=int, default=128)
    ap.add_argument('--scf-conv-tol', type=float, default=1e-7)
    ap.add_argument('--xc-chunk', type=int, default=200_000, help='chunk for PySCF eval_xc bridge')
    # SCF policy
    ap.add_argument('--scf-diis-space', type=int, default=14)
    ap.add_argument('--scf-damp', type=float, default=0.0)
    ap.add_argument('--scf-level-shift', type=float, default=0.0)
    ap.add_argument('--smearing-mha', type=float, default=0.0, help='small smearing (mHa) to stabilize occupations; 0 disables')
    ap.add_argument('--purify', action='store_true', help='apply McWeeny purification to loaded densities before SCF')
    ap.add_argument('--use-gpu4pyscf', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--resume-from', default=None)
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    mol_manifest = json.load(open(Path(args.data) / 'manifest.json'))
    mol_map = {row['shard']: row for row in mol_manifest}
    ds_full = TAEReactions(args.data, args.atoms, index_file=args.index_file)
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

    model = SkalaModel(SkalaConfig(d_hid=256, d_nonl=16, l_max=3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    os.makedirs(args.save_dir, exist_ok=True)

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

    def lr_for_step(step: int) -> float:
        warmup = max(1, int(0.1 * len(train_loader) * max(1, args.epochs)))
        maxlr = args.lr
        if step <= warmup:
            return maxlr * step / warmup
        total_steps = max(1, len(train_loader) * args.epochs)
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * maxlr * (1.0 + np.cos(np.pi * t))

    def _build_mf(mol, use_gpu: bool):
        from pyscf import dft
        mf0 = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
        if use_gpu:
            try:
                import gpu4pyscf  # noqa: F401
                if hasattr(mf0, 'to_gpu'):
                    mf0 = mf0.to_gpu()
            except Exception:
                pass
        return mf0

    def _scf_with_dm0(mol, dm0: np.ndarray | Tuple[np.ndarray, np.ndarray]):
        from pyscf import scf as _scf
        mf = _build_mf(mol, args.use_gpu4pyscf)
        mf.grids.level = args.grid_level
        mf.max_cycle = args.scf_max_cycle
        mf.conv_tol = args.scf_conv_tol
        if hasattr(mf, 'level_shift'):
            mf.level_shift = float(args.scf_level_shift)
        if hasattr(mf, 'damp'):
            mf.damp = float(args.scf_damp)
        if (not args.use_gpu4pyscf) and args.smearing_mha and args.smearing_mha > 0:
            try:
                sigma = float(args.smearing_mha) * 1e-3
                mf = _scf.addons.smearing_(mf, sigma=sigma)
            except Exception:
                pass
        try:
            mf.diis_space = args.scf_diis_space
            mf.diis_start_cycle = 1
            mf.diis = _scf.diis.EDIIS(mf)
        except Exception:
            pass
        # Hybrid switch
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
            e_tot = mf.kernel(dm0=dm0)
        return mf, e_tot

    def run_epoch(loader: DataLoader, train_mode: bool) -> Dict[str, float]:
        if train_mode:
            model.train()
        else:
            model.eval()
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(torch.randint(0, 10_000, ()).item())

        sum_loss = torch.zeros((), device=device)
        sum_mae = torch.zeros((), device=device)
        count = torch.zeros((), device=device)

        for batch in loader:
            r: Reaction = batch[0]
            mrow = mol_map[r.molecule_shard]
            json_path = mrow['meta']['path']
            npz = dict(np.load(Path(args.data) / r.molecule_shard, allow_pickle=True))
            # Unpack AO matrices
            nao = int(npz.get('nao'))
            def _get_packed(key: str):
                arr = npz.get(key)
                return None if arr is None else unpack_lt(np.array(arr), nao)
            S = _get_packed('S_packed')
            P_u = _get_packed('P_u_packed')
            P_d = _get_packed('P_d_packed')
            if S is None or P_u is None or P_d is None:
                # Fallback to SCF from scratch
                mol = build_mol_from_json(json_path)
                mf, e_tot = _scf_with_dm0(mol, None)
            else:
                # Sanity checks
                w, _ = np.linalg.eigh((S + S.T) * 0.5)
                if np.min(w) <= 1e-10:
                    # jitter via spectral clipping
                    U, w = np.linalg.eigh((S + S.T) * 0.5)
                    w = np.clip(w, 1e-8, None)
                    S = U @ np.diag(w) @ U.T
                mol = build_mol_from_json(json_path)
                Ne = mol.nelectron
                Nalpha = (Ne + mol.spin) // 2
                Nbeta = (Ne - mol.spin) // 2
                tr_a = float(np.trace(P_u @ S))
                tr_b = float(np.trace(P_d @ S))
                # Optional purification
                if args.purify:
                    P_u = purify_density(P_u, S, True)
                    P_d = purify_density(P_d, S, True)
                    tr_a = float(np.trace(P_u @ S))
                    tr_b = float(np.trace(P_d @ S))
                # dm0
                dm0 = (P_u, P_d) if mol.spin != 0 else (P_u + P_d)
                mf, e_tot = _scf_with_dm0(mol, dm0)

            # Build features and E_xc for envelope loss
            arrays = eval_mgga_features(mf)
            with torch.amp.autocast('cuda', enabled=args.amp):
                E_xc = E_xc_from_features(model, arrays, device, args.micro_grids)
            # Energy terms
            E_mol = float(e_tot)
            E_atoms_val = 0.0
            E_xc_atoms = None
            for term in r.stoich:
                a_npz = dict(np.load(Path(args.atoms) / term['atom_shard']))
                E_atoms_val += term['count'] * float(a_npz['scalars'].item().get('etot')) if 'scalars' in a_npz.files else 0.0
                # For envelope, use E_xc of atoms from features on-the-fly (optional)
            # Surrogate loss: value from SCF totals; gradient from E_xc part only
            dE_pred_val = E_atoms_val - E_mol
            dE_tgt = torch.as_tensor(r.target_delta_e, dtype=E_xc.dtype, device=device)
            w = torch.as_tensor(r.weight, dtype=E_xc.dtype, device=device)
            dE_pred = (torch.as_tensor(dE_pred_val, dtype=E_xc.dtype, device=device) - E_xc.detach()) + E_xc
            loss = w * (dE_pred - dE_tgt) ** 2

            if train_mode:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()

            sum_loss += loss.detach()
            sum_mae += torch.abs(torch.as_tensor(dE_pred_val, dtype=E_xc.dtype, device=device) - dE_tgt).detach()
            count += torch.ones((), device=device)

        if world > 1:
            for t in (sum_loss, sum_mae, count):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return {'loss': (sum_loss / count).item(), 'mae': (sum_mae / count).item()}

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
                if rank == 0:
                    print(f"[resume] loaded {ck}")
            except Exception as e:
                if rank == 0:
                    print(f"[resume] failed to load {ck}: {e}")

    for ep in range(start_epoch, args.epochs + 1):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        if rank == 0:
            print(f"epoch {ep:03d} | train loss {tr['loss']:.2e} mae {tr['mae']*627.509:.2f} kcal/mol | val loss {va['loss']:.2e} mae {va['mae']*627.509:.2f} kcal/mol")
            torch.save({'model': model.state_dict(), 'epoch': ep, 'opt': opt.state_dict()}, os.path.join(args.save_dir, f'model_ep{ep:03d}.pt'))
            torch.save({'model': model.state_dict(), 'epoch': ep, 'opt': opt.state_dict()}, os.path.join(args.save_dir, 'latest.pt'))
            if va['mae'] < best:
                best = va['mae']
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'model_best.pt'))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

