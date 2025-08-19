#!/usr/bin/env python
"""
DDP reaction pretraining on TAE: ΔE = sum_atoms E - E_mol.

Prediction uses model XC:
  F(sys) = etot_minus_exc(sys) + E_xc^θ(sys)
  ΔE_pred = sum_atoms F(atom) - F(mol)

Target (B3LYP+D3 teacher for now):
  ΔE_tgt = sum_atoms (etot + e_d3) - (etot + e_d3)_mol

Weighted MSE per paper:
  weight = 1/(0.001 + |ΔE_tgt|)

Launch:
  torchrun --standalone --nproc_per_node=4 .venv/bin/python scripts/train_tae_ddp.py \
    --data data/msracc_s100_def2svp --atoms data/msracc_s100_def2svp_atoms --epochs 20 --amp
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import SkalaModel, SkalaConfig
import math
from collections import deque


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


def E_model_total(model: SkalaModel, npz: dict, device: torch.device, micro: int) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    atoms = torch.as_tensor(npz['atoms'], dtype=dtype, device=device)
    E = torch.zeros((), dtype=dtype, device=device)
    G = npz['coords'].shape[0]
    for sl in iter_microbatches(G, micro):
        coords = torch.as_tensor(npz['coords'][sl], dtype=dtype, device=device)
        weights = torch.as_tensor(npz['weights'][sl], dtype=dtype, device=device)
        rho_u = torch.as_tensor(npz['rho_u'][sl], dtype=dtype, device=device)
        rho_d = torch.as_tensor(npz['rho_d'][sl], dtype=dtype, device=device)
        g_u = torch.as_tensor(npz['g_u'][sl], dtype=dtype, device=device)
        g_d = torch.as_tensor(npz['g_d'][sl], dtype=dtype, device=device)
        tau_u = torch.as_tensor(npz['tau_u'][sl], dtype=dtype, device=device)
        tau_d = torch.as_tensor(npz['tau_d'][sl], dtype=dtype, device=device)
        _, e_xc = model(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights)
        E = E + (e_xc * weights).sum()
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
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--micro-grids', type=int, default=200_000)
    ap.add_argument('--save-dir', default='work_tae_ddp')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--index-file', default='tae_index.json', help='reaction index file in data dir')
    ap.add_argument('--resume', action='store_true', help='auto-resume from latest checkpoint in save-dir')
    ap.add_argument('--resume-from', default=None, help='path to checkpoint .pt to resume from')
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
    atom_manifest = json.load(open(Path(args.atoms) / 'manifest.json'))
    mol_map = {row['shard']: row for row in mol_manifest}
    atom_map = {row['shard']: row for row in atom_manifest}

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
    try:
        from transformers.optimization import Adafactor as HFAdafactor
        opt = HFAdafactor(model.parameters(), lr=args.lr, scale_parameter=True, relative_step=False)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)

    os.makedirs(args.save_dir, exist_ok=True)

    # Resume helper (reuse logic from pretrain script)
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

    # Cosine LR schedule + uniform averaging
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

    def run_epoch(loader: DataLoader, train_mode: bool) -> Dict[str, float]:
        model.train(train_mode)
        sum_loss = torch.zeros((), device=device)
        sum_mae = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        nonlocal global_step
        for batch in loader:
            r: Reaction = batch[0]
            mol_npz = dict(np.load(Path(args.data) / r.molecule_shard))
            with torch.amp.autocast('cuda', enabled=args.amp):
                E_mol = E_model_total(model, mol_npz, device, args.micro_grids)
                F_mol = E_mol + torch.as_tensor(mol_map[r.molecule_shard]['scalars']['etot_minus_exc'], dtype=E_mol.dtype, device=device)
                F_atoms = torch.zeros_like(F_mol)
                for term in r.stoich:
                    a_npz = dict(np.load(Path(args.atoms) / term['atom_shard']))
                    E_atom = E_model_total(model, a_npz, device, args.micro_grids)
                    F_atom = E_atom + torch.as_tensor(atom_map[term['atom_shard']]['scalars']['etot_minus_exc'], dtype=E_atom.dtype, device=device)
                    F_atoms = F_atoms + term['count'] * F_atom
                dE_pred = F_atoms - F_mol
                dE_tgt = torch.as_tensor(r.target_delta_e, dtype=dE_pred.dtype, device=device)
                w = torch.as_tensor(r.weight, dtype=dE_pred.dtype, device=device)
                loss = w * (dE_pred - dE_tgt) ** 2

            if train_mode:
                lr_val = lr_for_step(global_step)
                for g in opt.param_groups:
                    g['lr'] = lr_val
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                avg_buf.append(snapshot_params())
                global_step += 1

            sum_loss += loss.detach()
            sum_mae += torch.abs(dE_pred - dE_tgt).detach()
            count += torch.ones((), device=device)

        if world > 1:
            for t in (sum_loss, sum_mae, count):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return {'loss': (sum_loss / count).item(), 'mae': (sum_mae / count).item()}

    best = float('inf')
    start_epoch = 1
    global_step = 0

    # Auto-resume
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

    for ep in range(start_epoch, args.epochs + 1):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        if rank == 0:
            print(f"epoch {ep:03d} | train loss {tr['loss']:.6e} mae {tr['mae']:.6e} | val loss {va['loss']:.6e} mae {va['mae']:.6e}")
            # Save checkpoints (full state for latest + per-epoch)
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
