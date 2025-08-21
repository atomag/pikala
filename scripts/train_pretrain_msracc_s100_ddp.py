#!/usr/bin/env python
"""
DDP pretraining on msracc_s100_def2svp: distill B3LYP + D3(BJ).

Launch with torchrun, e.g.:
  torchrun --standalone --nproc_per_node=4 .venv/bin/python scripts/train_pretrain_msracc_s100_ddp.py \
      --data data/msracc_s100_def2svp --epochs 20 --max-lr 1e-3 --micro-grids 200000

Each rank processes 1 molecule per step (global batch size = world size). Grids
are handled in micro-batches on GPU to cap memory.
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple, Optional
import math
from collections import deque

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import SkalaModel, SkalaConfig


@dataclass
class System:
    shard: str
    etot: float
    e_disp: float
    etot_minus_exc: float


class MsraS100Dataset(Dataset):
    def __init__(self, data_dir: str, skip_failed_cache: bool = True, status_dir: Optional[str] = None):
        self.data_dir = data_dir
        man_path = Path(data_dir) / "manifest.json"
        if not man_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {data_dir}")
        j = json.load(open(man_path))
        self.items: List[System] = []
        # Optional status cache filtering
        st_dir = Path(status_dir) if status_dir else (Path(data_dir) / "_status")
        total = 0
        kept = 0
        for row in j:
            total += 1
            # Skip if marked failed in status cache
            if skip_failed_cache and st_dir.exists():
                shard = row.get("shard", "")
                meta = row.get("meta", {})
                name = meta.get("name") or (shard.split("_", 1)[1].rsplit(".", 1)[0] if "_" in shard else shard)
                try:
                    idx_prefix = shard.split("_", 1)[0]
                    idx = int(idx_prefix)
                except Exception:
                    idx = 0
                st_path = st_dir / f"{idx:04d}_{name}.json"
                if st_path.exists():
                    try:
                        st = json.load(open(st_path))
                        if st.get("status") == "failed":
                            continue
                    except Exception:
                        pass
            scal = row["scalars"]
            self.items.append(
                System(
                    shard=row["shard"],
                    etot=float(scal["etot"]),
                    e_disp=float(scal.get("e_disp", scal.get("e_d3", 0.0))),
                    etot_minus_exc=float(scal["etot_minus_exc"]),
                )
            )
            kept += 1
        if skip_failed_cache and st_dir.exists() and kept != total:
            print(f"[status-skip] using {kept}/{total} molecules after skipping cached failures")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> System:
        return self.items[idx]


def iter_microbatches(G: int, micro: int) -> Iterator[slice]:
    i = 0
    while i < G:
        j = min(G, i + micro)
        yield slice(i, j)
        i = j


def _tensor(np_arr, device, dtype):
    return torch.as_tensor(np_arr, dtype=dtype, device=device)

def compute_E_xc0_total(npz: dict, device: torch.device) -> torch.Tensor:
    # Prefer precomputed baseline if present
    if 'E_xc0_total' in npz:
        val = npz['E_xc0_total']
        try:
            return torch.as_tensor(val, dtype=torch.float64, device=device)
        except Exception:
            return torch.tensor(float(val), dtype=torch.float64, device=device)
    # Fallback: compute on the fly (LDA-x)
    import math as _m
    rho_u = torch.as_tensor(npz["rho_u"], dtype=torch.float64, device=device)
    rho_d = torch.as_tensor(npz["rho_d"], dtype=torch.float64, device=device)
    weights = torch.as_tensor(npz["weights"], dtype=torch.float64, device=device)
    c = -0.75 * (6.0 / _m.pi) ** (1.0 / 3.0)
    e_x_lda = c * (rho_u.clamp_min(0.0) ** (4.0 / 3.0) + rho_d.clamp_min(0.0) ** (4.0 / 3.0))
    return (e_x_lda * weights).sum(dtype=torch.float64)

def compute_E_xc_model(model: SkalaModel, npz: dict, device: torch.device, micro: int) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    coords = _tensor(npz["coords"], device, dtype)
    weights = _tensor(npz["weights"], device, dtype)
    atoms = _tensor(npz["atoms"], device, dtype)
    rho_u = _tensor(npz["rho_u"], device, dtype)
    rho_d = _tensor(npz["rho_d"], device, dtype)
    g_u = _tensor(npz["g_u"], device, dtype)
    g_d = _tensor(npz["g_d"], device, dtype)
    tau_u = _tensor(npz["tau_u"], device, dtype)
    tau_d = _tensor(npz["tau_d"], device, dtype)
    # Build Hs once (two-pass) with checkpointing
    Hs = model.build_coarse_Hs_streaming_ckpt(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, micro_grids=micro)
    # Accumulate in float64 for numerical stability
    E = torch.zeros((), dtype=torch.float64, device=device)
    G = coords.shape[0]
    for sl in iter_microbatches(G, micro):
        idx = torch.arange(sl.start, sl.stop, device=device, dtype=torch.long)
        _, e_xc_idx = model.forward_subset_from_Hs(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, Hs, idx)
        E = E + (e_xc_idx.to(torch.float64) * weights.index_select(0, idx).to(torch.float64)).sum(dtype=torch.float64)
    return E


def compute_E_xc_subset(model: SkalaModel, npz: dict, device: torch.device, K: int, micro_build: int = 200_000) -> torch.Tensor:
    """Unbiased E_xc estimator from a random subset of grid points of size K.

    Sampling probabilities p_i ∝ weights_i.
    """
    dtype = next(model.parameters()).dtype
    coords = torch.as_tensor(npz["coords"], dtype=dtype, device=device)
    weights = torch.as_tensor(npz["weights"], dtype=dtype, device=device)
    rho_u = torch.as_tensor(npz["rho_u"], dtype=dtype, device=device)
    rho_d = torch.as_tensor(npz["rho_d"], dtype=dtype, device=device)
    g_u = torch.as_tensor(npz["g_u"], dtype=dtype, device=device)
    g_d = torch.as_tensor(npz["g_d"], dtype=dtype, device=device)
    tau_u = torch.as_tensor(npz["tau_u"], dtype=dtype, device=device)
    tau_d = torch.as_tensor(npz["tau_d"], dtype=dtype, device=device)
    atoms = torch.as_tensor(npz["atoms"], dtype=dtype, device=device)
    # Warm bins cache once per call
    try:
        model._get_bins_vec(coords, model.cfg.bin_size or model.cfg.r_max)
    except Exception:
        pass
    wsum = weights.sum()
    p = (weights / wsum).clamp_min(1e-12)
    K = min(int(K), int(coords.shape[0]))
    idx = torch.multinomial(p, K, replacement=False)
    # Build Hs once, then evaluate only on idx
    Hs = model.build_coarse_Hs_streaming_ckpt(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, micro_grids=micro_build)
    _, e_xc_idx = model.forward_subset_from_Hs(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, Hs, idx)
    inv_p = (1.0 / p.index_select(0, idx)).to(torch.float64)
    w_idx = weights.index_select(0, idx).to(torch.float64)
    e_xc_idx = e_xc_idx.to(torch.float64)
    return (w_idx * inv_p * e_xc_idx).sum(dtype=torch.float64) / float(K)


def compute_E_xc_subset_idx(
    model: SkalaModel,
    npz: dict,
    device: torch.device,
    idx: torch.Tensor,
    micro_build: int = 200_000,
) -> torch.Tensor:
    """Compute E_xc over a fixed set of grid indices (unbiased if sampled with p ∝ w)."""
    dtype = next(model.parameters()).dtype
    coords = torch.as_tensor(npz["coords"], dtype=dtype, device=device)
    weights = torch.as_tensor(npz["weights"], dtype=dtype, device=device)
    rho_u = torch.as_tensor(npz["rho_u"], dtype=dtype, device=device)
    rho_d = torch.as_tensor(npz["rho_d"], dtype=dtype, device=device)
    g_u = torch.as_tensor(npz["g_u"], dtype=dtype, device=device)
    g_d = torch.as_tensor(npz["g_d"], dtype=dtype, device=device)
    tau_u = torch.as_tensor(npz["tau_u"], dtype=dtype, device=device)
    tau_d = torch.as_tensor(npz["tau_d"], dtype=dtype, device=device)
    atoms = torch.as_tensor(npz["atoms"], dtype=dtype, device=device)
    Hs = model.build_coarse_Hs_streaming_ckpt(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, micro_grids=micro_build)
    _, e_xc_idx = model.forward_subset_from_Hs(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, Hs, idx)
    return (e_xc_idx.to(torch.float64) * weights.index_select(0, idx).to(torch.float64)).sum(dtype=torch.float64)


def compute_gate_body_subset_idx(
    model: SkalaModel,
    npz: dict,
    device: torch.device,
    idx: torch.Tensor,
    micro_build: int = 200_000,
) -> torch.Tensor:
    """Return gate-body features (post head_norm/head_body) for selected grid indices.

    Shape: (K, d_hid). Used for prototype-initialized gating.
    """
    dtype = next(model.parameters()).dtype
    coords = torch.as_tensor(npz["coords"], dtype=dtype, device=device)
    weights = torch.as_tensor(npz["weights"], dtype=dtype, device=device)
    rho_u = torch.as_tensor(npz["rho_u"], dtype=dtype, device=device)
    rho_d = torch.as_tensor(npz["rho_d"], dtype=dtype, device=device)
    g_u = torch.as_tensor(npz["g_u"], dtype=dtype, device=device)
    g_d = torch.as_tensor(npz["g_d"], dtype=dtype, device=device)
    tau_u = torch.as_tensor(npz["tau_u"], dtype=dtype, device=device)
    tau_d = torch.as_tensor(npz["tau_d"], dtype=dtype, device=device)
    atoms = torch.as_tensor(npz["atoms"], dtype=dtype, device=device)
    # Build Hs once, then upsample only on idx
    Hs = model.build_coarse_Hs_streaming_ckpt(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights, micro_grids=micro_build, use_checkpoint=False)
    # Recompute local features on full grid to index
    x_ud = model._build_local_features(rho_u, rho_d, g_u, g_d, tau_u, tau_d)
    x_du = model._build_local_features(rho_d, rho_u, g_d, g_u, tau_d, tau_u)
    h_ud = model.repr(x_ud)
    h_du = model.repr(x_du)
    h_local = 0.5 * (h_ud + h_du)
    h_nonl_idx = model._upsample_subset(coords, atoms, Hs, idx)
    h_local_idx = h_local.index_select(0, idx)
    fused = torch.cat([h_local_idx, h_nonl_idx], dim=-1)
    fused = model.head_norm(fused)
    body = model.head_body(fused)
    return body.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "msracc_s100_def2svp"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-lr", type=float, default=1e-3)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--micro-grids", type=int, default=200_000)
    ap.add_argument("--save-dir", default="work_pretrain_s100_ddp")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--avg-window", type=int, default=200)
    ap.add_argument("--subset-frac", type=float, default=0.0, help="fraction of grid points per step (0=full grid)")
    ap.add_argument("--subset-K", type=int, default=0, help="fixed number of grid points per step (overrides --subset-frac if >0)")
    ap.add_argument("--resume", action="store_true", help="auto-resume from latest checkpoint in save-dir")
    ap.add_argument("--compile", action="store_true", help="enable torch.compile for the model (PyTorch >= 2.1)")
    ap.add_argument("--resume-from", default=None, help="path to checkpoint .pt to resume from")
    # MoLE head options
    ap.add_argument("--moe-k", type=int, default=0, help="number of MoE experts in head (0 disables MoE)")
    ap.add_argument("--moe-temp-start", type=float, default=2.0, help="initial gate temperature")
    ap.add_argument("--moe-temp-end", type=float, default=0.8, help="final gate temperature (after moe-temp-epochs)")
    ap.add_argument("--moe-temp-epochs", type=int, default=10, help="epochs over which to anneal temperature")
    ap.add_argument("--moe-balance", type=float, default=0.0, help="lambda for gate balance regularizer (0 to disable)")
    ap.add_argument("--moe-ortho", type=float, default=0.0, help="lambda for expert weight orthogonality penalty (0 to disable)")
    ap.add_argument("--moe-noise-start", type=float, default=0.5, help="initial std of Gaussian noise on gate logits")
    ap.add_argument("--moe-noise-end", type=float, default=0.05, help="final std of Gaussian noise on gate logits")
    ap.add_argument("--moe-noise-epochs", type=int, default=10, help="epochs over which to anneal noise std")
    ap.add_argument("--moe-balance-beta", type=float, default=0.02, help="EMA beta for global gate usage target")
    ap.add_argument("--moe-balance-warm-epochs", type=int, default=0, help="epochs to disable balance regularizer at start")
    # Replay buffer for hop stability
    ap.add_argument("--replay-cap", type=int, default=64, help="capacity of replay ring buffer (number of microbatches)")
    ap.add_argument("--replay-prob", type=float, default=0.25, help="probability to insert a replayed microbatch each step")
    # Gate-bias calibration after resume/hop
    ap.add_argument("--calibrate-gate-bias", action="store_true", help="adjust gate biases after resume to match EMA p_target")
    ap.add_argument("--calib-mols", type=int, default=2, help="number of molecules to estimate gate usage for calibration")
    ap.add_argument("--calib-K", type=int, default=65536, help="subset K points per molecule for calibration")
    # Prototype-initialized gating (k-means) at start of training
    ap.add_argument("--gate-init-prototypes", action="store_true", help="initialize MoE gate from k-means prototypes at start (when not --resume)")
    ap.add_argument("--gate-init-mols", type=int, default=8, help="number of molecules to draw features from for gate init")
    ap.add_argument("--gate-init-K", type=int, default=65536, help="number of grid points per molecule for gate init")
    ap.add_argument("--gate-init-iters", type=int, default=10, help="k-means iterations for gate init")
    ap.add_argument("--gate-init-samples", type=int, default=200_000, help="target total number of feature samples for k-means (cap)")
    ap.add_argument("--gate-init-seed", type=int, default=17, help="seed for k-means init")
    ap.add_argument("--gate-init-alpha", type=float, default=1.0, help="scale factor α for gate weight = α·centroid")
    # Cache/status handling
    ap.add_argument('--skip-failed-cache', dest='skip_failed_cache', action='store_true', help='skip molecules marked failed in data/_status cache')
    ap.add_argument('--no-skip-failed-cache', dest='skip_failed_cache', action='store_false', help='do not skip failed cache entries')
    ap.add_argument('--status-dir', default=None, help='path to status cache dir (default: <data>/_status)')
    ap.set_defaults(skip_failed_cache=True)
    args = ap.parse_args()

    # DDP init (works with torchrun), fallback to single process if not initialized
    use_ddp = "RANK" in os.environ or "LOCAL_RANK" in os.environ
    rank = 0
    world = 1
    if use_ddp and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rank)
    # Shared run log file (once per process at start time)
    from datetime import datetime, timezone
    run_id = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    logs_dir = Path(args.data) / "_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = logs_dir / f"train_{run_id}.csv"

    # Data
    full = MsraS100Dataset(args.data, skip_failed_cache=args.skip_failed_cache, status_dir=args.status_dir)
    N = len(full)
    n_val = max(1, int(N * args.val_frac))
    indices = np.arange(N)
    # same split across ranks
    train_idx = indices[n_val:]
    val_idx = indices[:n_val]

    class _Subset(Dataset):
        def __init__(self, base: MsraS100Dataset, idx: np.ndarray):
            self.base = base
            self.idx = idx
        def __len__(self):
            return len(self.idx)
        def __getitem__(self, i):
            return self.base[int(self.idx[i])]

    train_ds = _Subset(full, train_idx)
    val_ds = _Subset(full, val_idx)

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world > 1 else None

    def _collate(batch):
        # Return a list of System objects as-is
        return batch

    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, shuffle=(train_sampler is None), collate_fn=_collate, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, shuffle=False, collate_fn=_collate, pin_memory=True)

    # Model/opt
    model = SkalaModel(SkalaConfig(d_hid=256, d_nonl=16, l_max=3, moe_k=args.moe_k, moe_temp=args.moe_temp_start)).to(device)
    if args.compile:
        try:
            model = torch.compile(model, mode="max-autotune")
        except Exception as e:
            if rank == 0:
                print(f"[compile] disabled: {e}")

    # Optional prototype-initialized gating (k-means) at start (not on resume)
    def _maybe_gate_init_prototypes():
        if args.moe_k <= 0 or not args.gate_init_prototypes or args.resume:
            return
        if rank == 0:
            print(f"[gate-init] collecting ~{args.gate_init_samples} features from {args.gate_init_mols} mols...")
        import random
        rng = random.Random(args.gate_init_seed)
        # Sample molecule indices from train set
        mol_indices = list(range(len(train_ds)))
        rng.shuffle(mol_indices)
        mol_indices = mol_indices[: max(1, int(args.gate_init_mols))]
        X_list = []
        total = 0
        for ii in mol_indices:
            sys = train_ds[ii]
            npz = dict(np.load(Path(args.data) / sys.shard))
            G = npz["coords"].shape[0]
            K = min(int(args.gate_init_K), int(G))
            # sample K with p ∝ w
            weights_t = torch.as_tensor(npz['weights'], dtype=next(model.parameters()).dtype, device=device)
            p = (weights_t / weights_t.sum()).clamp_min(1e-12)
            idx = torch.multinomial(p, K, replacement=False)
            body = compute_gate_body_subset_idx(model, npz, device, idx, micro_build=args.micro_grids)
            X_list.append(body.detach().to('cpu'))
            total += body.shape[0]
            if total >= int(args.gate_init_samples):
                break
        if not X_list:
            return
        import torch as _t
        X = _t.cat(X_list, dim=0).float()  # (N,D) on CPU
        N, D = X.shape
        Kexp = int(args.moe_k)
        # k-means init: sample K rows
        perm = _t.randperm(N)[:Kexp]
        C = X[perm].clone()
        iters = max(1, int(args.gate_init_iters))
        chunk = 10000
        for it in range(iters):
            # Assign
            labels = _t.empty(N, dtype=_t.long)
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                Xc = X[s0:s1]
                # squared distances to centroids
                d2 = ((Xc[:, None, :] - C[None, :, :]) ** 2).sum(dim=-1)
                labels[s0:s1] = d2.argmin(dim=1)
            # Recompute centroids
            C_new = _t.zeros_like(C)
            counts = _t.zeros(Kexp, dtype=_t.long)
            for k in range(Kexp):
                mask = (labels == k)
                if mask.any():
                    C_new[k] = X[mask].mean(dim=0)
                    counts[k] = int(mask.sum())
                else:
                    # re-seed empty cluster
                    ridx = _t.randint(0, N, (1,)).item()
                    C_new[k] = X[ridx]
                    counts[k] = 1
            # Check movement
            shift = (C_new - C).pow(2).sum().sqrt().item()
            C = C_new
            if rank == 0:
                print(f"[gate-init] k-means iter {it+1}/{iters} shift={shift:.4f}")
            if shift < 1e-4:
                break
        # Set gate weights/biases from centroids
        alpha = float(args.gate_init_alpha)
        Wg = (alpha * C).to(next(model.parameters()).dtype).to(device)  # (K,D)
        bg = (-0.5 * alpha * (C.pow(2).sum(dim=1))).to(next(model.parameters()).dtype).to(device)  # (K,)
        # Only rank 0 writes params, then broadcast
        if rank == 0:
            try:
                if getattr(model, 'moe_x', None) is not None:
                    model.moe_x.gate.weight.data.copy_(Wg)
                    model.moe_x.gate.bias.data.copy_(bg)
                if getattr(model, 'moe_c', None) is not None:
                    model.moe_c.gate.weight.data.copy_(Wg)
                    model.moe_c.gate.bias.data.copy_(bg)
                print("[gate-init] gate weights/biases initialized from prototypes")
            except Exception as e:
                print(f"[gate-init] skipped param copy: {e}")
        # Broadcast to all ranks
        if world > 1:
            for g in (getattr(getattr(model,'moe_x',None),'gate',None), getattr(getattr(model,'moe_c',None),'gate',None)):
                if g is None:
                    continue
                try:
                    _w = g.weight.data
                    _b = g.bias.data
                    dist.broadcast(_w, src=0)
                    dist.broadcast(_b, src=0)
                except Exception:
                    pass
    _maybe_gate_init_prototypes()
    try:
        from torch.optim.swa_utils import AveragedModel
        ema = AveragedModel(model, avg_fn=lambda a, p, n: 0.999 * a + 0.001 * p)
    except Exception:
        ema = None
    # Exponential moving average of parameters (optional)
    try:
        from torch.optim.swa_utils import AveragedModel
        ema = AveragedModel(model, avg_fn=lambda a, p, n: 0.999 * a + 0.001 * p)
    except Exception:
        ema = None
    try:
        from transformers.optimization import Adafactor as HFAdafactor
        opt = HFAdafactor(model.parameters(), lr=args.max_lr, scale_parameter=True, relative_step=False)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr)
    # Use new torch.amp API for autocast and GradScaler
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    os.makedirs(args.save_dir, exist_ok=True)

    # Resume helper
    def _find_ckpt_for_resume() -> str | None:
        if args.resume_from and os.path.isfile(args.resume_from):
            return args.resume_from
        latest = os.path.join(args.save_dir, "latest.pt")
        if os.path.isfile(latest):
            return latest
        try:
            eps = [f for f in os.listdir(args.save_dir) if f.startswith("model_ep") and f.endswith(".pt")]
            if not eps:
                return None
            eps.sort(reverse=True)
            return os.path.join(args.save_dir, eps[0])
        except Exception:
            return None

    def reduce_mean(x: torch.Tensor) -> float:
        if world == 1:
            return float(x.item())
        y = x.detach().clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        y /= world
        return float(y.item())

    # Cosine LR schedule
    global_step = 0
    def lr_for_step(step: int) -> float:
        if step <= args.warmup_steps:
            return args.max_lr * step / max(1, args.warmup_steps)
        # Approximate total steps
        total_steps = max(1, int(len(train_loader) * args.epochs))
        t = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * args.max_lr * (1.0 + math.cos(math.pi * t))

    # Uniform weight averaging buffer
    avg_buf = deque(maxlen=args.avg_window)
    def snapshot_params():
        return [p.detach().float().cpu().clone() for p in model.parameters() if p.requires_grad]

    def run_epoch(loader: DataLoader, train_mode: bool, epoch_idx: int) -> Tuple[float, float, float, dict]:
        if train_mode:
            model.train()
        else:
            model.eval()
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(torch.randint(0, 10_000, ()).item())

        sum_loss = torch.zeros((), device=device)
        sum_mae = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        last_lr_val = torch.tensor(0.0, device=device)
        gate_stats_sum = {k: 0.0 for k in (['perplex_x','maxp_x','perplex_c','maxp_c'])}
        gate_stats_cnt = 0

        nonlocal global_step, ema_gate_x, ema_gate_c, replay, run_log_path
        
        # Simple replay buffer (ring)
        class _Replay:
            def __init__(self, cap:int):
                self.cap=cap; self.buf=[]; self.pos=0
            def push(self, item):
                if self.cap<=0: return
                if len(self.buf)<self.cap: self.buf.append(item)
                else:
                    self.buf[self.pos]=item
                    self.pos=(self.pos+1)%self.cap
            def sample(self, prob:float):
                import random
                if self.cap<=0 or len(self.buf)==0: return None
                if random.random()<prob:
                    return random.choice(self.buf)
                return None
        if 'replay' not in globals() or replay is None:
            replay = _Replay(args.replay_cap)
        for step, batch in enumerate(loader):
            sys = batch[0]
            shard_path = Path(args.data) / sys.shard
            npz = dict(np.load(shard_path))
            # If baseline missing, compute and persist for future runs (rank 0 only to avoid contention)
            if 'E_xc0_total' not in npz:
                try:
                    E_xc0 = compute_E_xc0_total(npz, device)
                    if (not dist.is_initialized()) or dist.get_rank() == 0:
                        tmp_path = shard_path.with_suffix(shard_path.suffix + '.tmp')
                        npz2 = dict(npz)
                        npz2['E_xc0_total'] = np.array(float(E_xc0), dtype=np.float64)
                        with open(tmp_path, 'wb') as f:
                            np.savez_compressed(f, **npz2)
                        os.replace(tmp_path, shard_path)
                        # Reload to reflect baseline presence
                        npz = dict(np.load(shard_path))
                except Exception:
                    pass
            # current LR for logging (set in train_mode block below)
            cur_lr = 0.0
            with torch.amp.autocast('cuda', enabled=args.amp):
                E_xc = None
                used_idx = None
                rb = replay.sample(args.replay_prob) if (args.subset_K>0 or args.subset_frac>0.0) else None
                if rb is not None:
                    rb_path, rb_idx_list = rb
                    try:
                        npz_rb = dict(np.load(Path(args.data) / rb_path))
                        idx_t = torch.as_tensor(rb_idx_list, dtype=torch.long, device=device)
                        E_xc_rb = compute_E_xc_subset_idx(model, npz_rb, device, idx_t, micro_build=args.micro_grids)
                        E_xc0_rb = compute_E_xc0_total(npz_rb, device)
                        E_xc_ref_rb = torch.as_tensor(float(npz_rb['E_xc_ref']), dtype=torch.float64, device=device)
                        d_pred_rb = E_xc_rb.to(torch.float64) - E_xc0_rb
                        d_tgt_rb = E_xc_ref_rb - E_xc0_rb
                        try:
                            wsum_rb = float(npz_rb['weights'].sum())
                        except Exception:
                            wsum_rb = 1.0
                        loss_rb = ((d_pred_rb - d_tgt_rb) ** 2 / max(1.0, wsum_rb)) / args.grad_accum
                    except Exception:
                        loss_rb = None
                else:
                    loss_rb = None

                if args.subset_K > 0 or args.subset_frac > 0.0:
                    G = npz['coords'].shape[0]
                    K = int(args.subset_K) if args.subset_K > 0 else max(1, int(float(G) * float(args.subset_frac)))
                    weights_t = torch.as_tensor(npz['weights'], dtype=next(model.parameters()).dtype, device=device)
                    p = (weights_t / weights_t.sum()).clamp_min(1e-12)
                    used_idx = torch.multinomial(p, min(K, int(G)), replacement=False)
                    E_xc = compute_E_xc_subset_idx(model, npz, device, used_idx, micro_build=args.micro_grids)
                else:
                    E_xc = compute_E_xc_model(model, npz, device, args.micro_grids)
                # Total energies for reporting
                E_pred = E_xc + sys.etot_minus_exc
                E_tgt = torch.as_tensor(sys.etot + sys.e_disp, dtype=E_pred.dtype, device=device)
                # Delta-learning against LDA-x baseline
                E_xc0 = compute_E_xc0_total(npz, device)
                E_xc_ref = torch.as_tensor(float(npz["E_xc_ref"]), dtype=torch.float64, device=device)
                d_pred = E_xc.to(torch.float64) - E_xc0
                d_tgt = E_xc_ref - E_xc0
                try:
                    wsum = float(npz["weights"].sum())
                except Exception:
                    wsum = 1.0
                denom = max(1.0, wsum)
                loss = ((d_pred - d_tgt) ** 2 / denom) / args.grad_accum
                if loss_rb is not None:
                    loss = loss + loss_rb
                # MoE gate balance regularizer towards EMA target (after warm-up)
                if args.moe_k > 0 and args.moe_balance > 0.0 and epoch_idx > args.moe_balance_warm_epochs:
                    # Build EMA targets lazily
                    nonlocal ema_gate_x, ema_gate_c
                    if ema_gate_x is None or ema_gate_c is None:
                        K = int(args.moe_k)
                        ema_gate_x = torch.full((K,), 1.0 / K, device=device, dtype=torch.float32)
                        ema_gate_c = torch.full((K,), 1.0 / K, device=device, dtype=torch.float32)
                    loss = loss + model.gate_balance_loss(args.moe_balance, p_target_x=ema_gate_x, p_target_c=ema_gate_c)
                # Orthogonality penalty on experts (optional)
                if args.moe_k > 0 and args.moe_ortho > 0.0:
                    try:
                        hx = getattr(getattr(model, 'moe_x', None), 'W', None)
                        hc = getattr(getattr(model, 'moe_c', None), 'W', None)
                        def _ortho(W):
                            if W is None:
                                return torch.zeros((), device=device)
                            G = W.t() @ W  # (K,K)
                            diag = torch.diag(G)
                            off = G - torch.diag(diag)
                            return (off * off).sum()
                        loss = loss + args.moe_ortho * (_ortho(hx) + _ortho(hc))
                    except Exception:
                        pass

            if train_mode:
                # LR schedule
                lr_val = lr_for_step(global_step)
                for g in opt.param_groups:
                    g['lr'] = lr_val
                cur_lr = float(lr_val)
                scaler.scale(loss).backward()
                if (step + 1) % args.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    try:
                        ema.update_parameters(model)
                    except Exception:
                        pass
                    # Add to averaging buffer
                    avg_buf.append(snapshot_params())
                    global_step += 1
                    last_lr_val = torch.as_tensor(lr_val, dtype=torch.float32, device=device)

            sum_loss += loss.detach()
            sum_mae += torch.abs(E_pred - E_tgt).detach()
            count += torch.ones((), device=device)
            # Per-sample step log to a shared run CSV (Polars; falls back to plain CSV)
            try:
                # run_log_path is created at start of main; include shard and rank columns
                log_path = run_log_path
                try:
                    import polars as pl
                    df = pl.DataFrame({
                        'epoch': [int(epoch_idx)],
                        'step': [int(step)],
                        'global_step': [int(global_step)],
                        'rank': [int(rank)],
                        'shard': [str(sys.shard)],
                        'lr': [float(cur_lr)],
                        'loss': [float(loss.detach().cpu().item())],
                        'mae_eh': [float(torch.abs(E_pred - E_tgt).detach().cpu().item())],
                    })
                    # Avoid duplicate headers in DDP: only rank 0 writes header on first write
                    include_header = (not log_path.exists() or log_path.stat().st_size == 0) and (rank == 0)
                    with open(log_path, 'a') as f:
                        df.write_csv(f, include_header=include_header)
                except Exception:
                    # Fallback: plain CSV append
                    header = "epoch,step,global_step,rank,shard,lr,loss,mae_eh\n"
                    line = f"{epoch_idx},{step},{int(global_step)},{rank},{sys.shard},{cur_lr:.6e},{float(loss.detach().cpu().item()):.6e},{float(torch.abs(E_pred - E_tgt).detach().cpu().item()):.6e}\n"
                    if (not log_path.exists() or log_path.stat().st_size == 0) and rank == 0:
                        with open(log_path, 'a') as f:
                            f.write(header)
                            f.write(line)
                    else:
                        with open(log_path, 'a') as f:
                            f.write(line)
            except Exception:
                pass
            if (args.subset_K > 0 or args.subset_frac > 0.0) and used_idx is not None:
                try:
                    replay.push((sys.shard, used_idx.detach().cpu().to(torch.int64).numpy()))
                except Exception:
                    pass
            if args.moe_k > 0:
                # Update gate stats
                gs = model.gate_stats()
                for k in gate_stats_sum:
                    if k in gs:
                        gate_stats_sum[k] += float(gs[k])
                gate_stats_cnt += 1
                # Update global EMA targets with current mean gate probabilities
                try:
                    Gx = getattr(model, '_last_gate_probs_x', None)
                    Gc = getattr(model, '_last_gate_probs_c', None)
                    if Gx is not None and Gx.numel() > 0 and Gc is not None and Gc.numel() > 0:
                        px = Gx.mean(dim=0).detach()
                        pc = Gc.mean(dim=0).detach()
                        if world > 1:
                            dist.all_reduce(px, op=dist.ReduceOp.SUM)
                            dist.all_reduce(pc, op=dist.ReduceOp.SUM)
                            px = px / float(world)
                            pc = pc / float(world)
                        # Lazy init EMA vectors
                        if ema_gate_x is None or ema_gate_c is None:
                            ema_gate_x = px.to(torch.float32)
                            ema_gate_c = pc.to(torch.float32)
                        else:
                            beta = float(args.moe_balance_beta)
                            ema_gate_x = (1.0 - beta) * ema_gate_x + beta * px.to(ema_gate_x)
                            ema_gate_c = (1.0 - beta) * ema_gate_c + beta * pc.to(ema_gate_c)
                except Exception:
                    pass

        # Reduce across ranks
        if world > 1:
            for t in (sum_loss, sum_mae, count):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            # broadcast last lr value from rank 0 if available
            dist.all_reduce(last_lr_val, op=dist.ReduceOp.MAX)
        avg_loss = (sum_loss / count).item()
        avg_mae = (sum_mae / count).item()
        stats = {}
        if args.moe_k > 0 and gate_stats_cnt > 0:
            stats = {k: (gate_stats_sum[k] / max(1, gate_stats_cnt)) for k in gate_stats_sum}
        return avg_loss, avg_mae, float(last_lr_val.item()), stats

    best_mae = float("inf")
    start_epoch = 1
    global_step = 0
    # Global EMA targets for MoE balance (initially None)
    ema_gate_x: torch.Tensor | None = None
    ema_gate_c: torch.Tensor | None = None
    replay = None
    if args.resume:
        ck = _find_ckpt_for_resume()
        if ck:
            try:
                # PyTorch 2.6 defaults to weights_only=True and a strict safe unpickler.
                # Older checkpoints may contain NumPy objects (e.g., numpy arrays in gate state),
                # so we first try a strict load, then allowlist NumPy reconstruct, then fall back
                # to weights_only=False for trusted local checkpoints.
                ckpt = None
                try:
                    ckpt = torch.load(ck, map_location=device)
                except Exception as e_strict:
                    # Try allowlisting NumPy reconstruct
                    try:
                        import numpy as _np
                        try:
                            from torch import serialization as _ser
                        except Exception:
                            _ser = torch.serialization
                        try:
                            _ser.add_safe_globals([_np.core.multiarray._reconstruct])
                        except Exception:
                            pass
                        ckpt = torch.load(ck, map_location=device)
                        if rank == 0:
                            print(f"[resume] loaded with safe_globals allowlist: {ck}")
                    except Exception as e_allow:
                        # Final fallback: trust local file and allow full unpickling
                        ckpt = torch.load(ck, map_location=device, weights_only=False)
                        if rank == 0:
                            print(f"[resume] loaded with weights_only=False (trusted): {ck}")
                # At this point ckpt should be loaded
                model.load_state_dict(ckpt.get("model", ckpt))
                if "opt" in ckpt:
                    try:
                        opt.load_state_dict(ckpt["opt"])
                    except Exception:
                        pass
                start_epoch = int(ckpt.get("epoch", start_epoch))
                global_step = int(ckpt.get("global_step", global_step))
                # Restore gate EMA targets and temperature/noise if present
                gate_state = ckpt.get('gate', {}) if isinstance(ckpt, dict) else {}
                try:
                    pt_x = gate_state.get('p_target_x', None)
                    pt_c = gate_state.get('p_target_c', None)
                    if pt_x is not None:
                        ema_gate_x = torch.as_tensor(pt_x, dtype=torch.float32, device=device)
                    if pt_c is not None:
                        ema_gate_c = torch.as_tensor(pt_c, dtype=torch.float32, device=device)
                    tau = gate_state.get('tau', None)
                    noise = gate_state.get('noise', None)
                    if tau is not None:
                        try: model.set_moe_temperature(float(tau))
                        except Exception: pass
                    if noise is not None:
                        try: model.set_moe_noise(float(noise))
                        except Exception: pass
                except Exception:
                    pass
                if rank == 0:
                    print(f"[resume] loaded {ck} epoch={start_epoch} global_step={global_step}")
            except Exception as e:
                if rank == 0:
                    print(f"[resume] failed to load {ck}: {e}")
    # One-shot gate-bias calibration against EMA p_target after resume (optional)
    if args.moe_k > 0 and args.calibrate_gate_bias and (ema_gate_x is not None or ema_gate_c is not None):
        try:
            # Build small estimation set from the start of val set (fallback to train)
            def _iter_estimate(ds, limit):
                for i in range(min(limit, len(ds))):
                    yield ds[i]
            est_items = list(_iter_estimate(val_ds, args.calib_mols)) or list(_iter_estimate(train_ds, args.calib_mols))
            px_sum = torch.zeros(args.moe_k, device=device)
            pc_sum = torch.zeros(args.moe_k, device=device)
            cnt = 0
            for sys in est_items:
                npz = dict(np.load(Path(args.data) / sys.shard))
                G = npz["coords"].shape[0]
                K = min(int(args.calib_K), int(G))
                weights_t = torch.as_tensor(npz["weights"], dtype=next(model.parameters()).dtype, device=device)
                p = (weights_t / weights_t.sum()).clamp_min(1e-12)
                idx = torch.multinomial(p, K, replacement=False)
                _ = compute_E_xc_subset_idx(model, npz, device, idx, micro_build=args.micro_grids)
                Gx = getattr(model, '_last_gate_probs_x', None)
                Gc = getattr(model, '_last_gate_probs_c', None)
                if Gx is not None:
                    px_sum += Gx.mean(dim=0).detach()
                if Gc is not None:
                    pc_sum += Gc.mean(dim=0).detach()
                cnt += 1
            if cnt > 0:
                if world > 1:
                    import torch as _t
                    _pxs = px_sum.clone(); _pcs = pc_sum.clone()
                    dist.all_reduce(_pxs, op=dist.ReduceOp.SUM)
                    dist.all_reduce(_pcs, op=dist.ReduceOp.SUM)
                    px_sum, pc_sum = _pxs, _pcs
                    cnt_t = _t.tensor(float(cnt), device=device)
                    dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
                    cnt = int(cnt_t.item())
                px_hat = px_sum / max(1, cnt)
                pc_hat = pc_sum / max(1, cnt)
                eps = 1e-6
                def _apply_bias(moe, p_tgt, p_hat):
                    if moe is None or p_tgt is None or p_hat is None: return
                    try:
                        db = (torch.log(p_tgt.to(device) + eps) - torch.log(p_hat.to(device) + eps)).to(moe.gate.bias)
                        with torch.no_grad(): moe.gate.bias.add_(db)
                    except Exception: pass
                _apply_bias(getattr(model,'moe_x',None), ema_gate_x, px_hat)
                _apply_bias(getattr(model,'moe_c',None), ema_gate_c, pc_hat)
                if rank == 0: print('[calib] gate biases adjusted to match EMA targets')
        except Exception as e:
            if rank == 0: print(f"[calib] skipped due to error: {e}")
    for ep in range(start_epoch, args.epochs + 1):
        # MoE temperature schedule per epoch (cosine anneal)
        if args.moe_k > 0:
            if ep <= args.moe_temp_epochs:
                t0, t1, Te = float(args.moe_temp_start), float(args.moe_temp_end), float(args.moe_temp_epochs)
                frac = (ep - 1) / max(1.0, Te)
                temp = t1 + 0.5 * (t0 - t1) * (1.0 + math.cos(math.pi * frac))
            else:
                temp = float(args.moe_temp_end)
            try:
                model.set_moe_temperature(temp)
            except Exception:
                pass
            # MoE logit-noise schedule per epoch (cosine anneal)
            if ep <= args.moe_noise_epochs:
                n0, n1, Ne = float(args.moe_noise_start), float(args.moe_noise_end), float(args.moe_noise_epochs)
                frac_n = (ep - 1) / max(1.0, Ne)
                noise = n1 + 0.5 * (n0 - n1) * (1.0 + math.cos(math.pi * frac_n))
            else:
                noise = float(args.moe_noise_end)
            try:
                model.set_moe_noise(noise)
            except Exception:
                pass
        tr_loss, tr_mae_eh, tr_lr, tr_stats = run_epoch(train_loader, True, ep)
        va_loss, va_mae_eh, _, va_stats = run_epoch(val_loader, False, ep)
        if rank == 0:
            # Convert MAE to kcal/mol for readability; clamp formatting to two decimals
            HARTREE_TO_KCAL = 627.509474
            tr_mae_kcal = tr_mae_eh * HARTREE_TO_KCAL
            va_mae_kcal = va_mae_eh * HARTREE_TO_KCAL
            moe_msg = ''
            if args.moe_k > 0:
                def _fmt(d):
                    return f"px={d.get('perplex_x',0):.2f} mx={d.get('maxp_x',0):.2f} pc={d.get('perplex_c',0):.2f} mc={d.get('maxp_c',0):.2f}"
                curT = getattr(getattr(model,'moe_x',None),'temp', getattr(args,'moe_temp_start',0.0))
                moe_msg = f" | moe[T={curT:.2f},N={getattr(model,'_moe_logit_noise_std',0.0):.2f}] tr({_fmt(tr_stats)}) va({_fmt(va_stats)})"
            print(
                f"epoch {ep:03d} | train loss {tr_loss:.2f} mae {tr_mae_kcal:.2f} kcal/mol | "
                f"val loss {va_loss:.2f} mae {va_mae_kcal:.2f} kcal/mol | lr {tr_lr:.2e}{moe_msg}"
            )
            gate_state = {}
            try:
                # Save EMA targets as Torch tensors (not NumPy) to keep torch.load weights_only-safe.
                gate_state = {
                    "p_target_x": (ema_gate_x.detach().cpu() if ema_gate_x is not None else None),
                    "p_target_c": (ema_gate_c.detach().cpu() if ema_gate_c is not None else None),
                    "tau": float(getattr(getattr(model,'moe_x',None),'temp', getattr(args,'moe_temp_end',0.0))),
                    "noise": float(getattr(model,'_moe_logit_noise_std', 0.0)),
                }
            except Exception:
                pass
            to_save = {"model": model.state_dict(), "epoch": ep, "opt": opt.state_dict(), "global_step": global_step, "gate": gate_state}
            torch.save(to_save, os.path.join(args.save_dir, f"model_ep{ep:03d}.pt"))
            torch.save(to_save, os.path.join(args.save_dir, "latest.pt"))
            if va_mae_eh < best_mae:
                best_mae = va_mae_eh
                torch.save(model.state_dict(), os.path.join(args.save_dir, "model_best.pt"))
                try:
                    torch.save(ema.module.state_dict(), os.path.join(args.save_dir, "model_best_ema.pt"))
                except Exception:
                    pass
            if len(avg_buf) > 0:
                # Compute uniform averaged parameters (by index) and copy by name for safety
                snaps = list(avg_buf)
                avg = [torch.stack([snap[i] for snap in snaps], dim=0).mean(dim=0) for i,_ in enumerate(snaps[0])]
                i = 0
                state = model.state_dict()
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if i >= len(avg):
                        break
                    state[name].copy_(avg[i].to(param.device).to(param.dtype))
                    i += 1
                torch.save(state, os.path.join(args.save_dir, "model_avg.pt"))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
