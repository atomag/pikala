from __future__ import annotations

"""Distributed training scaffold for SkalaModel on massive datasets.

This stub outlines a scalable approach:
- Sharded, memory-mapped datasets of grid primitives and labels.
- Bucketing by grid size; micro-batching of grids within a system.
- PyTorch DDP, mixed precision, gradient accumulation, and checkpointing.

Note: You will need to implement your data reading/writing specifics. This file
serves as a robust starting point for large-scale training without imposing a
format.
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from .model import SkalaModel, SkalaConfig


@dataclass
class TrainConfig:
    data_root: str
    batch_grids: int = 1_000_000   # grids per step across micro-batches
    micro_grids: int = 200_000     # grids per micro batch (fits in GPU memory)
    lr: float = 1e-3
    epochs: int = 10
    amp: bool = True
    grad_accum: int = 1
    save_every: int = 1000
    workdir: str = "./work_skala"


class GridSystem:
    """In-memory view of one system’s grid primitives and targets.

    Required arrays:
    - coords: (G,3), weights: (G,), atoms: (A,3)
    - rho_u,rho_d: (G,), g_u,g_d: (G,3), tau_u,tau_d: (G,)
    - target: scalar or per-grid labels depending on objective.
    """

    def __init__(self, data: Dict[str, np.ndarray]):
        self.coords = data["coords"].astype(np.float64)
        self.weights = data["weights"].astype(np.float64)
        self.atoms = data["atoms"].astype(np.float64)
        self.rho_u = data["rho_u"].astype(np.float64)
        self.rho_d = data["rho_d"].astype(np.float64)
        self.g_u = data["g_u"].astype(np.float64)
        self.g_d = data["g_d"].astype(np.float64)
        self.tau_u = data["tau_u"].astype(np.float64)
        self.tau_d = data["tau_d"].astype(np.float64)
        self.target = data["target"].astype(np.float64)

    @property
    def G(self) -> int:
        return self.coords.shape[0]


class ShardedGridDataset(Dataset):
    """Dataset that indexes sharded npz files, streaming per-system.

    Expects under data_root: many files like shard_*.npz with dict-of-arrays for one system.
    Replace with your format/reader as needed (HDF5/Zarr recommended for very large data).
    """

    def __init__(self, root: str):
        self.root = Path(root)
        self.files = sorted(str(p) for p in self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz shards under {root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> GridSystem:
        f = self.files[idx]
        data = dict(np.load(f, allow_pickle=False))
        return GridSystem(data)


def _system_loss(model: SkalaModel, sys: GridSystem, device: torch.device, micro_grids: int) -> Tuple[Tensor, Dict[str, float]]:
    # Move static arrays once
    t_atoms = torch.from_numpy(sys.atoms).to(device)
    # Micro-batch over grid points
    total_loss = torch.zeros((), device=device)
    metrics = {"G": float(sys.G)}
    t_weight_sum = 0.0

    for i in range(0, sys.G, micro_grids):
        sl = slice(i, min(sys.G, i + micro_grids))
        coords = torch.from_numpy(sys.coords[sl]).to(device)
        weights = torch.from_numpy(sys.weights[sl]).to(device)
        rho_u = torch.from_numpy(sys.rho_u[sl]).to(device)
        rho_d = torch.from_numpy(sys.rho_d[sl]).to(device)
        g_u = torch.from_numpy(sys.g_u[sl]).to(device)
        g_d = torch.from_numpy(sys.g_d[sl]).to(device)
        tau_u = torch.from_numpy(sys.tau_u[sl]).to(device)
        tau_d = torch.from_numpy(sys.tau_d[sl]).to(device)

        _, e_xc = model(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, t_atoms, weights)

        # Example objective: match per-system scalar target via weighted sum of e_xc
        E_pred = (e_xc * weights).sum()
        # Replace with your target—e.g., delta to reference energy component
        E_tgt = torch.as_tensor(float(sys.target), device=device)
        loss = (E_pred - E_tgt) ** 2

        total_loss = total_loss + loss
        t_weight_sum += 1.0

    total_loss = total_loss / max(t_weight_sum, 1.0)
    return total_loss, metrics


def train_ddp(rank: int, world_size: int, cfg: TrainConfig, model_cfg: SkalaConfig) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

    ds = ShardedGridDataset(cfg.data_root)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(ds, batch_size=1, sampler=sampler, num_workers=2, pin_memory=True)

    model = SkalaModel(model_cfg).to(device)
    ddp = DDP(model, device_ids=[rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(ddp.parameters(), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    step = 0
    Path(cfg.workdir).mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            sys: GridSystem = batch  # type: ignore[assignment]
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.amp):
                loss, metrics = _system_loss(ddp, sys, device, cfg.micro_grids)
                loss = loss / cfg.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % cfg.grad_accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            if rank == 0 and step % cfg.save_every == 0:
                ckpt = {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "epoch": epoch,
                }
                torch.save(ckpt, os.path.join(cfg.workdir, f"ckpt_{step:08d}.pt"))

            step += 1

    torch.distributed.destroy_process_group()

