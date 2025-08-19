#!/usr/bin/env python
"""
Pretraining on msracc_s100_def2svp: distill B3LYP + D3(BJ).

Objective per molecule:
  E_pred_total = (etot_minus_exc) + E_xc_model  ~  E_target = etot + e_d3
This teaches the model to reproduce B3LYP XC energy while keeping D3 folded into
the non-XC side (matching the paper's pretraining split).

Features, grids, and scalars are produced by scripts/build_msracc_100.py with
--with-d3.
"""

import argparse
import sys
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple, Optional

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import SkalaModel, SkalaConfig


@dataclass
class System:
    shard: str
    etot: float
    e_disp: float
    etot_minus_exc: float


def load_manifest(data_dir: str, skip_failed_cache: bool = True, status_dir: Optional[str] = None) -> Tuple[List[System], str]:
    man_path = Path(data_dir) / "manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {data_dir}")
    j = json.load(open(man_path))
    systems: List[System] = []
    st_dir = Path(status_dir) if status_dir else (Path(data_dir) / "_status")
    total = 0
    kept = 0
    for row in j:
        total += 1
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
        systems.append(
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
    return systems, str(man_path)


def iter_microbatches(G: int, micro: int) -> Iterator[slice]:
    i = 0
    while i < G:
        j = min(G, i + micro)
        yield slice(i, j)
        i = j


def compute_E_xc_model(model: SkalaModel, npz: dict, device: torch.device, micro: int) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    atoms = torch.as_tensor(npz["atoms"], dtype=dtype, device=device)
    E = torch.zeros((), dtype=dtype, device=device)
    G = npz["coords"].shape[0]
    for sl in iter_microbatches(G, micro):
        coords = torch.as_tensor(npz["coords"][sl], dtype=dtype, device=device)
        weights = torch.as_tensor(npz["weights"][sl], dtype=dtype, device=device)
        rho_u = torch.as_tensor(npz["rho_u"][sl], dtype=dtype, device=device)
        rho_d = torch.as_tensor(npz["rho_d"][sl], dtype=dtype, device=device)
        g_u = torch.as_tensor(npz["g_u"][sl], dtype=dtype, device=device)
        g_d = torch.as_tensor(npz["g_d"][sl], dtype=dtype, device=device)
        tau_u = torch.as_tensor(npz["tau_u"][sl], dtype=dtype, device=device)
        tau_d = torch.as_tensor(npz["tau_d"][sl], dtype=dtype, device=device)
        _, e_xc = model(rho_u, rho_d, g_u, g_d, tau_u, tau_d, coords, atoms, weights)
        E = E + (e_xc * weights).sum()
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join("data", "msracc_s100_def2svp"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--micro-grids", type=int, default=200_000)
    ap.add_argument("--save-dir", default="work_pretrain_s100")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=17)
    # Cache/status handling
    ap.add_argument('--skip-failed-cache', dest='skip_failed_cache', action='store_true', help='skip molecules marked failed in data/_status cache')
    ap.add_argument('--no-skip-failed-cache', dest='skip_failed_cache', action='store_false', help='do not skip failed cache entries')
    ap.add_argument('--status-dir', default=None, help='path to status cache dir (default: <data>/_status)')
    ap.set_defaults(skip_failed_cache=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    systems, man_path = load_manifest(args.data, skip_failed_cache=args.skip_failed_cache, status_dir=args.status_dir)
    N = len(systems)
    n_val = max(1, int(N * args.val_frac))
    val = systems[:n_val]
    train = systems[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SkalaModel(SkalaConfig(d_hid=128, d_nonl=16, l_max=2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    def step_epoch(split: str, sys_list: List[System], train_mode: bool) -> Tuple[float, float]:
        if train_mode:
            model.train()
        else:
            model.eval()
        total_loss = 0.0
        total_mae = 0.0
        for s in sys_list:
            p = Path(args.data) / s.shard
            npz = dict(np.load(p))
            # Forward
            with torch.set_grad_enabled(train_mode):
                E_xc = compute_E_xc_model(model, npz, device, args.micro_grids)
                E_pred = E_xc + s.etot_minus_exc
                E_tgt = torch.as_tensor(s.etot + s.e_disp, dtype=torch.float64, device=device)
                loss = (E_pred - E_tgt) ** 2
            if train_mode:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            total_loss += float(loss.detach().cpu())
            total_mae += float(torch.abs(E_pred - E_tgt).detach().cpu())
        m = len(sys_list)
        return total_loss / m, total_mae / m

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_mae = step_epoch("train", train, True)
        va_loss, va_mae = step_epoch("val", val, False)
        print(f"epoch {ep:03d} | train loss {tr_loss:.6e} mae {tr_mae:.6e} | val loss {va_loss:.6e} mae {va_mae:.6e}")
        ckpt_path = os.path.join(args.save_dir, f"model_ep{ep:03d}.pt")
        torch.save({"model": model.state_dict(), "epoch": ep, "manifest": man_path}, ckpt_path)
        if va_mae < best_val:
            best_val = va_mae
            torch.save(model.state_dict(), os.path.join(args.save_dir, "model_best.pt"))


if __name__ == "__main__":
    main()
