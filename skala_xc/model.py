from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn, Tensor


@dataclass
class SkalaConfig:
    """Configuration for SkalaModel.

    - d_hid: hidden width used in the local MLPs.
    - d_nonl: channel width of the non-local representation h_nonl.
    - l_max: maximum spherical harmonic order in non-local layer (0..3 supported).
    - r_max: cutoff radius (Bohr) for non-local interactions.
    - n_rad: number of radial basis scales.
    - device: torch device for model parameters; forward can be on any device.
    """

    d_hid: int = 256
    d_nonl: int = 16
    l_max: int = 3  # up to 3 supported
    r_max: float = 5.0
    n_rad: int = 16
    device: Optional[torch.device] = None
    # Streaming and neighbor search
    stream_atoms: bool = True
    use_cell_list: bool = True
    bin_size: Optional[float] = None  # if None, defaults to r_max
    # Stream atom-by-atom to reduce memory footprint for large grids
    stream_atoms: bool = True
    # MoLE (Linear-MoE) head config
    moe_k: int = 0          # 0 disables MoE (use linear heads)
    moe_temp: float = 1.0   # initial gate temperature


def _ensure_device(t: Tensor, device: Optional[torch.device]) -> Tensor:
    return t.to(device) if (device is not None and t.device != device) else t


def _safe_log(x: Tensor, eps: float = 1e-5) -> Tensor:
    return torch.log(x.clamp_min(eps))


def _lda_exchange_density(rho_u: Tensor, rho_d: Tensor) -> Tensor:
    """LDA exchange energy density per grid point, summing spins.

    e_x^LDA = -3/4 (6/pi)^{1/3} [ rho_u^{4/3} + rho_d^{4/3} ]
    Returns shape (G,).
    """
    c = -0.75 * (6.0 / math.pi) ** (1.0 / 3.0)
    return c * (rho_u.clamp_min(0.0) ** (4.0 / 3.0) + rho_d.clamp_min(0.0) ** (4.0 / 3.0))


def _phi_env(r: Tensor, r_max: float, p: int = 8) -> Tensor:
    r = r / r_max
    r = r.clamp_min(0.0)
    # Piecewise polynomial envelope (Gasteiger et al.)
    # It smoothly decays to 0 at r=1 and is 1 at r=0
    # 1 - 0.5 * (r)^p * ((p+1)*(1-r) - 2p*(r-1) + 2)
    t1 = (r ** p)
    return 1.0 - 0.5 * t1 * ((p + 1) * (1 - r) - 2 * p * (r - 1) + 2)


def _radial_basis(r: Tensor, s: Tensor, r_max: float) -> Tensor:
    """Second-moment Gaussian radial basis with envelope.

    phi_c(r) = r^2 / (3 * (2 s_c^2)^{3/2}) * exp(-r^2/(2 s_c^2)) * phi_env(r)
    Returns shape (..., n_rad)
    """
    # shape broadcast: r [..., 1], s [n_rad]
    r2 = r[..., None] ** 2
    s2 = s[None, :] ** 2
    norm = 1.0 / (3.0 * (2.0 * s2) ** 1.5)
    base = r2 * norm * torch.exp(-r2 / (2.0 * s2))
    return base * _phi_env(r, r_max)[..., None]


def _real_sh_basis(vec: Tensor, l_max: int) -> Tuple[Tensor, ...]:
    """Real spherical-harmonic-like basis vectors up to l_max.

    Produces a tuple of tensors (Y_l) for l=0..l_max, where
    - Y_0 has shape (..., 1)
    - Y_1 has shape (..., 3) ~ [x/r, y/r, z/r]
    - Y_2 has shape (..., 5) ~ [xy, yz, (3z^2-r^2)/2, xz, (x^2-y^2)/2]/r^2

    Constants are not crucial (absorbed by learned weights). l_max up to 3.
    """
    x, y, z = vec.unbind(-1)
    r = torch.linalg.vector_norm(vec, dim=-1).clamp_min(1e-12)
    out = []
    # l=0
    out.append(torch.ones_like(r)[..., None])
    if l_max >= 1:
        out.append(torch.stack((x / r, y / r, z / r), dim=-1))
    if l_max >= 2:
        r2 = r * r
        xy = (x * y) / r2
        yz = (y * z) / r2
        xz = (x * z) / r2
        zz = z * z / r2
        xx = x * x / r2
        yy = y * y / r2
        # Order: [xy, yz, (3z^2 - r^2)/2r^2, xz, (x^2 - y^2)/2r^2]
        out.append(
            torch.stack(
                (
                    xy,
                    yz,
                    0.5 * (3.0 * zz - (xx + yy + zz)),
                    xz,
                    0.5 * (xx - yy),
                ),
                dim=-1,
            )
        )
    if l_max >= 3:
        # 7 real cubic harmonics (constants absorbed into learned weights)
        r2 = r * r
        r3 = r2 * r
        rr = (x * x + y * y + z * z)
        c0 = (x * (x * x - 3.0 * y * y)) / r3
        c1 = (y * (3.0 * x * x - y * y)) / r3
        c2 = (z * (x * x - y * y)) / r3
        c3 = (x * y * z) / r3
        c4 = (x * (5.0 * z * z - rr)) / r3
        c5 = (y * (5.0 * z * z - rr)) / r3
        c6 = (z * (5.0 * z * z - 3.0 * rr)) / r3
        out.append(torch.stack((c0, c1, c2, c3, c4, c5, c6), dim=-1))
    return tuple(out)


class LinearSwish(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.silu(self.lin(x))


class LinearMoEHead(nn.Module):
    """Linear Mixture-of-Linear-Experts (dense softmax gate).

    out_i = sum_k softmax(gate(h_i)/T)[k] * (h_i @ W[:,k] + b_k)
    Returns (out, G) where G are the gate probabilities.
    """
    def __init__(self, d_in: int, n_exp: int = 8, temp: float = 1.0, bias: bool = True):
        super().__init__()
        assert n_exp > 0
        self.W = nn.Parameter(torch.empty(d_in, n_exp))
        self.b = nn.Parameter(torch.zeros(n_exp)) if bias else None
        self.gate = nn.Linear(d_in, n_exp, bias=True)
        self.temp = float(temp)
        self.n_exp = int(n_exp)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if self.b is not None:
            nn.init.zeros_(self.b)

    def set_temperature(self, t: float):
        self.temp = float(t)

    def forward(
        self,
        h: Tensor,
        *,
        temp: float | None = None,
        logit_noise_std: float = 0.0,
        topk: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        T = float(self.temp if temp is None else temp)
        logits = self.gate(h)
        if logit_noise_std > 0:
            logits = logits + logit_noise_std * torch.randn_like(logits)
        if topk is not None and 0 < topk < logits.shape[-1]:
            vals, idx = torch.topk(logits, k=topk, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            logits = mask.scatter_(-1, idx, vals)
        G = torch.softmax(logits / max(T, 1e-6), dim=-1)  # (N,K)
        Y = h @ self.W  # (N,K)
        if self.b is not None:
            Y = Y + self.b
        out = (Y * G).sum(dim=-1)  # (N,)
        return out, G


class SkalaModel(nn.Module):
    """Skala-like enhancement-factor model with non-local coarse layer.

    Inputs are primitive per-grid quantities so autograd can provide derivatives
    wrt rho, gradient vectors, and tau:
    - rho_u, rho_d: (G,)
    - g_u, g_d: (G,3) gradient vectors
    - tau_u, tau_d: (G,)
    - grid_coords: (G,3)
    - atom_coords: (A,3) coarse points (atomic centers)
    - grid_weights: (G,)

    forward(...) returns enhancement factor h_enh (G,) and energy density
    e_xc = e_LDA_x * h_enh (G,).
    """

    def __init__(self, cfg: SkalaConfig = SkalaConfig()):
        super().__init__()
        self.cfg = cfg
        # Radial scales between min/max covalent radii (~0.3023 to 2.192 Bohr)
        s_min, s_max = 0.3023, 2.192
        s_vals = torch.linspace(s_min, s_max, cfg.n_rad)
        self.register_buffer("rbf_scales", s_vals)

        # Part one: local representation extractor f_repr using dimensionless invariants
        # Inputs: [log(rho), zeta, s, alpha] (4 features)
        self.repr = nn.Sequential(
            LinearSwish(4, cfg.d_hid),
            LinearSwish(cfg.d_hid, cfg.d_hid),
        )

        # Pre-downsample, upsample, post-upsample
        self.pre_down = LinearSwish(cfg.d_hid, cfg.d_nonl)
        # For each l in [0..l_max], a learnable mixing over channels c
        self.up_mix = nn.ModuleList(
            [nn.Linear(cfg.d_nonl, cfg.d_nonl, bias=True) for _ in range(cfg.l_max + 1)]
        )
        self.down_mix = nn.ModuleList(
            [nn.Linear(cfg.d_nonl, cfg.d_nonl, bias=True) for _ in range(cfg.l_max + 1)]
        )
        self.post_up = LinearSwish(cfg.d_nonl, cfg.d_nonl)

        # Radial mixing per-ℓ: project n_rad basis to d_nonl channel-wise weights
        self.rad_mix = nn.ModuleList(
            [nn.Linear(cfg.n_rad, cfg.d_nonl, bias=False) for _ in range(cfg.l_max + 1)]
        )

        # Part three: split heads (Fx cap and correlation head)
        self.head_norm = nn.LayerNorm(cfg.d_hid + cfg.d_nonl)
        self.head_body = nn.Sequential(
            LinearSwish(cfg.d_hid + cfg.d_nonl, cfg.d_hid),
            LinearSwish(cfg.d_hid, cfg.d_hid),
        )
        # Heads: either MoE or simple linear
        self.moe_k = int(getattr(cfg, 'moe_k', 0) or 0)
        if self.moe_k > 0:
            self.moe_x = LinearMoEHead(cfg.d_hid, n_exp=self.moe_k, temp=getattr(cfg, 'moe_temp', 1.0))
            self.moe_c = LinearMoEHead(cfg.d_hid, n_exp=self.moe_k, temp=getattr(cfg, 'moe_temp', 1.0))
            self.head_x = None
            self.head_c = None
        else:
            self.moe_x = None
            self.moe_c = None
            self.head_x = nn.Linear(cfg.d_hid, 1)
            self.head_c = nn.Linear(cfg.d_hid, 1)
        # Init for sensible start: Fx≈1.0, ec≈0⁻
        try:
            fx_cap = 1.8
            with torch.no_grad():
                if self.head_x is not None:
                    self.head_x.bias.fill_(-math.log(max(1e-6, fx_cap - 1.0)))
                if self.head_c is not None:
                    # make ec ≈ small negative via softplus(-10) ≈ 4.5e-5
                    self.head_c.weight.zero_()
                    self.head_c.bias.fill_(-10.0)
        except Exception:
            pass
        # Small cache for vectorized bins to avoid rebuilding per forward
        self._bins_key = None
        self._bins_vec = None
        # Gate caches for optional regularization/monitoring
        self._last_gate_probs_x: Tensor | None = None
        self._last_gate_probs_c: Tensor | None = None
        self._moe_logit_noise_std: float = 0.0

    def set_moe_temperature(self, t: float):
        if self.moe_x is not None:
            self.moe_x.set_temperature(t)
        if self.moe_c is not None:
            self.moe_c.set_temperature(t)

    def set_moe_noise(self, std: float):
        self._moe_logit_noise_std = float(std)

    def gate_balance_loss(self, lambda_lb: float = 0.0, p_target_x: Tensor | None = None, p_target_c: Tensor | None = None) -> Tensor:
        if lambda_lb <= 0 or self.moe_k <= 0:
            return torch.zeros((), device=self.head_body[0].lin.weight.device)
        reg = torch.zeros((), device=self.head_body[0].lin.weight.device)
        for G, pt in ((self._last_gate_probs_x, p_target_x), (self._last_gate_probs_c, p_target_c)):
            if G is None:
                continue
            p = G.mean(dim=0)  # (K,)
            K = G.shape[-1]
            if pt is None:
                target = torch.full_like(p, 1.0 / K)
            else:
                target = pt.to(p)
            reg = reg + lambda_lb * ((p - target) ** 2).sum()
        return reg

    def gate_stats(self) -> dict:
        out = {}
        for tag, G in (('x', self._last_gate_probs_x), ('c', self._last_gate_probs_c)):
            if G is None:
                continue
            p = G.mean(dim=0)
            # entropy and perplexity
            eps = 1e-12
            H = -(p * (p + eps).log()).sum()
            perp = (H.exp()).item()
            out[f'perplex_{tag}'] = perp
            out[f'maxp_{tag}'] = float(p.max().item())
        return out

    def _build_cell_list(self, grid_coords: torch.Tensor, bin_size: float):
        # Build simple 3D uniform grid bins on CPU; return (mins, inv, bin, dict)
        import math as _math
        gc = grid_coords.detach().cpu().numpy()
        mins = gc.min(axis=0)
        inv = 1.0 / float(bin_size)
        from collections import defaultdict
        bins = defaultdict(list)
        for i, (x, y, z) in enumerate(gc):
            bx = int(_math.floor((x - mins[0]) * inv))
            by = int(_math.floor((y - mins[1]) * inv))
            bz = int(_math.floor((z - mins[2]) * inv))
            bins[(bx, by, bz)].append(i)
        return (mins, inv, float(bin_size), bins)

    def _cell_neighbors(self, cl, atom_coord: torch.Tensor, r_max: float, device: torch.device) -> torch.Tensor:
        # Given cell list (mins, inv, bin, dict) and atom_coord, return candidate grid indices
        import math as _math
        mins, inv, bsize, bins = cl
        a = atom_coord.detach().cpu().numpy()
        bx = int(_math.floor((a[0] - mins[0]) * inv))
        by = int(_math.floor((a[1] - mins[1]) * inv))
        bz = int(_math.floor((a[2] - mins[2]) * inv))
        rng = int(_math.ceil(r_max / bsize))
        out = []
        for dx in range(-rng, rng + 1):
            for dy in range(-rng, rng + 1):
                for dz in range(-rng, rng + 1):
                    out.extend(bins.get((bx + dx, by + dy, bz + dz), ()))
        if not out:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.as_tensor(out, dtype=torch.long, device=device)

    def _build_local_features(self, rho_u: Tensor, rho_d: Tensor, g_u: Tensor, g_d: Tensor, tau_u: Tensor, tau_d: Tensor) -> Tensor:
        """Dimensionless, spin-aware invariants for stability and transfer.

        Returns stack of [log(rho), zeta, s, alpha] with safeguards.
        """
        tiny = 1e-20
        rho = (rho_u + rho_d).clamp_min(tiny)
        zeta = ((rho_u - rho_d) / rho).clamp(-1.0, 1.0)
        g = g_u + g_d
        g2 = (g * g).sum(-1)
        cF = 2.0 * (3.0 * math.pi ** 2) ** (1.0 / 3.0)
        s = (g2.clamp_min(0.0).sqrt() / (cF * rho ** (4.0 / 3.0))).clamp_max(1e3)
        tau = (tau_u + tau_d).clamp_min(0.0)
        tauW = g2 / (8.0 * rho).clamp_min(tiny)
        tauUEG = (3.0 / 10.0) * (3.0 * math.pi ** 2) ** (2.0 / 3.0) * rho ** (5.0 / 3.0)
        alpha = ((tau - tauW) / tauUEG.clamp_min(tiny)).clamp(0.0, 1e3)
        return torch.stack((torch.log(rho), zeta, s, alpha), dim=-1)

    def _coarse_points(self, grid_coords: Tensor, atom_coords: Tensor, w: Tensor, h_local: Tensor) -> Tuple[Tensor, ...]:
        """Downsample: aggregate messages onto coarse points.

        Returns a tuple H_l for l=0..l_max, each with shape (A, dim_l, d_nonl)
        where dim_l = [1,3,5,7] for l=0..3 respectively.
        """
        cfg = self.cfg
        # Shape helpers
        G = grid_coords.shape[-2]
        A = atom_coords.shape[-2]

        # Pre-down features (G, d_nonl)
        h_pre = self.pre_down(h_local)

        # Streaming atom-wise path to reduce memory
        if getattr(cfg, 'stream_atoms', False):
            # Optional vectorized binning to speed neighbor search
            bins_vec = None
            if getattr(cfg, 'use_cell_list', False):
                bins_vec = self._get_bins_vec(grid_coords, cfg.bin_size or cfg.r_max)
            dim_ls = [1, 3, 5, 7][: cfg.l_max + 1]
            Hs = [torch.zeros(A, dim_l, cfg.d_nonl, device=grid_coords.device, dtype=grid_coords.dtype) for dim_l in dim_ls]
            for j in range(A):
                # Gather candidate grid indices via vectorized bins if available
                if bins_vec is not None:
                    idx = self._neighbors_from_bins(bins_vec, atom_coords[j], cfg.r_max)
                    if idx.numel() == 0:
                        continue
                    r_j = grid_coords.index_select(0, idx) - atom_coords[j]
                    d_j = torch.linalg.vector_norm(r_j, dim=-1)
                    mloc = d_j <= cfg.r_max
                    if not mloc.any():
                        continue
                    idx = idx[mloc]
                    r_j = r_j[mloc]
                    d_j = d_j[mloc]
                    w_j = w.index_select(0, idx)
                    hp_pool = h_pre.index_select(0, idx)
                else:
                    r_j = grid_coords - atom_coords[j]
                    d_j = torch.linalg.vector_norm(r_j, dim=-1)
                    mloc = d_j <= cfg.r_max
                    if not mloc.any():
                        continue
                    r_j = r_j[mloc]
                    d_j = d_j[mloc]
                    w_j = w[mloc]
                    hp_pool = h_pre[mloc]
                phi_j = _radial_basis(d_j, self.rbf_scales, cfg.r_max)  # (Gj, C)
                Yls_j = _real_sh_basis(r_j, cfg.l_max)
                for l in range(cfg.l_max + 1):
                    hp = self.down_mix[l](hp_pool)
                    Y = Yls_j[l]
                    msg = Y[..., None] * hp[:, None, :]
                    # Radial mixing to per-channel weights (Gj, d_nonl)
                    rad_l = torch.einsum('gc,dc->gd', phi_j, self.rad_mix[l].weight)
                    scale = (rad_l * w_j[:, None]).type_as(msg)
                    Hs[l][j] = (msg * scale[:, None, :]).sum(dim=0)
            return tuple(Hs)

        # Vectorized fallback path
        r_ij = (grid_coords[None, :, :] - atom_coords[:, None, :])
        d_ij = torch.linalg.vector_norm(r_ij, dim=-1)
        mask = (d_ij <= cfg.r_max)
        phi = _radial_basis(d_ij, self.rbf_scales, cfg.r_max)  # (A,G,C)
        Yls = _real_sh_basis(r_ij, cfg.l_max)
        Hs = []
        for l, Y in enumerate(Yls):
            hp = self.down_mix[l](h_pre)
            Yexp = Y[..., None]
            hp_exp = hp[None, :, :].expand(A, G, -1)
            hp_exp = hp_exp[..., None, :]
            msg = Yexp * hp_exp
            # Radial mixing to per-channel weights (A,G,d_nonl)
            rad_l = torch.einsum('agc,dc->agd', phi, self.rad_mix[l].weight)
            # Apply mask and weights; broadcast to (A,G,1,d_nonl)
            scale = (rad_l * mask[..., None]).type_as(msg) * w[None, :, None]
            msg = msg * scale[..., None, :]
            H = msg.sum(dim=1)
            Hs.append(H)
        return tuple(Hs)

    def _upsample(self, grid_coords: Tensor, atom_coords: Tensor, Hs: Tuple[Tensor, ...]) -> Tensor:
        """Upsample coarse features back to grid points to produce h_nonl (G, d_nonl)."""
        cfg = self.cfg
        G = grid_coords.shape[-2]
        A = atom_coords.shape[-2]

        if getattr(cfg, 'stream_atoms', False):
            # Optional vectorized binning for neighbor set
            bins_vec = None
            if getattr(cfg, 'use_cell_list', False):
                bins_vec = self._get_bins_vec(grid_coords, cfg.bin_size or cfg.r_max)
            # Two-pass to form partition weights
            beta_sum = torch.zeros(G, device=grid_coords.device, dtype=grid_coords.dtype)
            rjs = []  # store (idx, rvec, dists, beta)
            for j in range(A):
                if bins_vec is not None:
                    idx = self._neighbors_from_bins(bins_vec, atom_coords[j], cfg.r_max)
                    if idx.numel() == 0:
                        rjs.append((None, None, None, None))
                        continue
                    r_j = grid_coords.index_select(0, idx) - atom_coords[j]
                    d_j = torch.linalg.vector_norm(r_j, dim=-1)
                    mloc = d_j <= cfg.r_max
                    if not mloc.any():
                        rjs.append((None, None, None, None))
                        continue
                    idx = idx[mloc]
                    r_j = r_j[mloc]
                    d_j = d_j[mloc]
                    rnorm = (d_j / cfg.r_max).clamp(0, 1)
                    beta_j = torch.where(rnorm < 0.5, 1.0 - 2.0 * (rnorm ** 2), 2.0 * (rnorm ** 2) - 4.0 * rnorm + 2.0)
                    beta_sum.index_add_(0, idx, beta_j)
                    rjs.append((idx, r_j, d_j, beta_j))
                else:
                    r_j = grid_coords - atom_coords[j]
                    d_j = torch.linalg.vector_norm(r_j, dim=-1)
                    m_j = d_j <= cfg.r_max
                    if not m_j.any():
                        rjs.append((None, None, None, None))
                        continue
                    r_j = r_j[m_j]
                    d_j = d_j[m_j]
                    rnorm = (d_j / cfg.r_max).clamp(0, 1)
                    beta_j = torch.where(rnorm < 0.5, 1.0 - 2.0 * (rnorm ** 2), 2.0 * (rnorm ** 2) - 4.0 * rnorm + 2.0)
                    beta_sum[m_j] += beta_j
                    idx = m_j.nonzero(as_tuple=False).squeeze(-1)
                    rjs.append((idx, r_j, d_j, beta_j))
            denom = beta_sum + 0.1
            h_prime = torch.zeros(G, self.cfg.d_nonl, device=grid_coords.device, dtype=grid_coords.dtype)
            for j in range(A):
                idx, rmask, djmask, beta_j = rjs[j]
                if rmask is None:
                    continue
                Yls_j = _real_sh_basis(rmask, cfg.l_max)
                Hmix_l = [self.up_mix[l](Hs[l][j]) for l in range(cfg.l_max + 1)]
                phi_j = _radial_basis(djmask, self.rbf_scales, cfg.r_max)
                pi_j = beta_j / denom.index_select(0, idx)
                for l in range(cfg.l_max + 1):
                    Y = Yls_j[l]
                    Hmix = Hmix_l[l]
                    YH = torch.matmul(Y, Hmix)  # (Gj, d_nonl)
                    rad_l = torch.einsum('gc,dc->gd', phi_j, self.rad_mix[l].weight)
                    contrib = YH * (rad_l * pi_j[:, None])
                    h_prime.index_add_(0, idx, contrib)
            return self.post_up(h_prime)

        # Vectorized fallback
        r_ij = (grid_coords[None, :, :] - atom_coords[:, None, :])  # (A,G,3)
        d_ij = torch.linalg.vector_norm(r_ij, dim=-1)  # (A,G)
        mask = (d_ij <= cfg.r_max)
        phi = _radial_basis(d_ij, self.rbf_scales, cfg.r_max)  # (A,G,C)
        Yls = _real_sh_basis(r_ij, cfg.l_max)  # per (A,G,dim_l)
        rnorm = (d_ij / cfg.r_max).clamp(0, 1)
        beta = torch.where(rnorm < 0.5, 1.0 - 2.0 * (rnorm ** 2), 2.0 * (rnorm ** 2) - 4.0 * rnorm + 2.0)
        denom = beta.sum(dim=0, keepdim=True) + 0.1
        pi = beta / denom
        h_prime = torch.zeros(G, self.cfg.d_nonl, device=grid_coords.device, dtype=grid_coords.dtype)
        for l, (Y, H) in enumerate(zip(Yls, Hs)):
            Hmix = self.up_mix[l](H)
            YH = torch.einsum("agd,adc->agc", Y, Hmix)
            rad_l = torch.einsum('agc,dc->agd', phi, self.rad_mix[l].weight)
            rad_l = (rad_l * mask[..., None]) * pi[..., None]
            contrib = (YH * rad_l).sum(dim=0)
            h_prime = h_prime + contrib
        return self.post_up(h_prime)

    def _upsample_subset(self, grid_coords: Tensor, atom_coords: Tensor, Hs: Tuple[Tensor, ...], sample_idx: Tensor) -> Tensor:
        """Upsample coarse features back to just the sampled grid points.

        sample_idx: (K,) long tensor of grid indices
        Returns h_nonl_subset (K, d_nonl)
        """
        cfg = self.cfg
        device = grid_coords.device
        dtype = grid_coords.dtype
        G = grid_coords.shape[-2]
        A = atom_coords.shape[-2]
        K = sample_idx.shape[0]

        # Mapping from global grid index -> [0..K-1] else -1
        pos = torch.full((G,), -1, dtype=torch.int64, device=device)
        pos.index_copy_(0, sample_idx, torch.arange(K, device=device, dtype=torch.int64))

        bins_vec = None
        if getattr(cfg, 'use_cell_list', False):
            bins_vec = self._get_bins_vec(grid_coords, cfg.bin_size or cfg.r_max)

        # First pass: compute partition weights beta_sum at sampled points
        beta_sum = torch.zeros(K, device=device, dtype=dtype)
        rjs = []  # store per-atom tuples for second pass
        r_max = cfg.r_max
        for j in range(A):
            if bins_vec is not None:
                idx = self._neighbors_from_bins(bins_vec, atom_coords[j], r_max)
            else:
                # fallback: consider all points (masked)
                d_all = torch.linalg.vector_norm(grid_coords - atom_coords[j], dim=-1)
                idx = (d_all <= r_max).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                rjs.append((None, None, None, None))
                continue
            # intersect with sample_idx via mapping
            pos_idx = pos.index_select(0, idx)
            m = pos_idx >= 0
            if not m.any():
                rjs.append((None, None, None, None))
                continue
            idx_sub = idx[m]
            pos_sub = pos_idx[m]
            r_j = grid_coords.index_select(0, idx_sub) - atom_coords[j]
            d_j = torch.linalg.vector_norm(r_j, dim=-1)
            rnorm = (d_j / r_max).clamp(0, 1)
            beta_j = torch.where(rnorm < 0.5, 1.0 - 2.0 * (rnorm ** 2), 2.0 * (rnorm ** 2) - 4.0 * rnorm + 2.0)
            beta_sum.index_add_(0, pos_sub, beta_j)
            rjs.append((pos_sub, r_j, d_j, beta_j))

        denom = beta_sum + 0.1
        h_prime = torch.zeros(K, self.cfg.d_nonl, device=device, dtype=dtype)
        for j in range(A):
            pos_sub, r_j, d_j, beta_j = rjs[j]
            if r_j is None:
                continue
            Yls_j = _real_sh_basis(r_j, cfg.l_max)
            Hmix_l = [self.up_mix[l](Hs[l][j]) for l in range(cfg.l_max + 1)]
            phi_j = _radial_basis(d_j, self.rbf_scales, r_max)
            pi_j = beta_j / denom.index_select(0, pos_sub)
            for l in range(cfg.l_max + 1):
                Y = Yls_j[l]
                Hmix = Hmix_l[l]
                YH = torch.matmul(Y, Hmix)  # (K_j, d_nonl)
                rad_l = torch.einsum('gc,dc->gd', phi_j, self.rad_mix[l].weight)
                contrib = YH * (rad_l * pi_j[:, None])
                h_prime.index_add_(0, pos_sub, contrib)
        return self.post_up(h_prime)

    def build_coarse_Hs_streaming_ckpt(
        self,
        rho_u: Tensor,
        rho_d: Tensor,
        g_u: Tensor,
        g_d: Tensor,
        tau_u: Tensor,
        tau_d: Tensor,
        grid_coords: Tensor,
        atom_coords: Tensor,
        grid_weights: Tensor,
        micro_grids: int = 200_000,
        use_checkpoint: bool = True,
    ) -> Tuple[Tensor, ...]:
        """Two-pass unbiased builder for coarse Hs with gradient checkpointing.

        Accumulates Hs over micro-grid slices so memory stays near O(micro_grids).
        """
        from torch.utils.checkpoint import checkpoint as _ckpt

        cfg = self.cfg
        device = grid_coords.device
        dtype = grid_coords.dtype
        A = atom_coords.shape[-2]
        dim_ls = [1, 3, 5, 7][: cfg.l_max + 1]
        Hs = [torch.zeros(A, dim_l, cfg.d_nonl, device=device, dtype=dtype) for dim_l in dim_ls]

        def slice_contrib(
            ru: Tensor, rd: Tensor, gu: Tensor, gd: Tensor, tu: Tensor, td: Tensor, coords: Tensor, weights: Tensor
        ) -> Tuple[Tensor, ...]:
            # Local features -> pre-down features for this slice
            x_ud = self._build_local_features(ru, rd, gu, gd, tu, td)
            x_du = self._build_local_features(rd, ru, gd, gu, td, tu)
            h_ud = self.repr(x_ud)
            h_du = self.repr(x_du)
            h_local = 0.5 * (h_ud + h_du)
            h_pre = self.pre_down(h_local)  # (Gs, d_nonl)
            Gs = coords.shape[0]
            out = [torch.zeros(A, dim_l, cfg.d_nonl, device=device, dtype=dtype) for dim_l in dim_ls]
            # Loop atoms and accumulate messages using only this slice's points
            for j in range(A):
                r_j = coords - atom_coords[j]
                d_j = torch.linalg.vector_norm(r_j, dim=-1)
                mloc = d_j <= cfg.r_max
                if not mloc.any():
                    continue
                rj = r_j[mloc]
                dj = d_j[mloc]
                wj = weights[mloc]
                hp_pool = h_pre[mloc]
                phi_j = _radial_basis(dj, self.rbf_scales, cfg.r_max)  # (Gj, C)
                Yls_j = _real_sh_basis(rj, cfg.l_max)
                for l in range(cfg.l_max + 1):
                    hp = self.down_mix[l](hp_pool)  # (Gj, d_nonl)
                    Y = Yls_j[l]  # (Gj, dim_l)
                    msg = Y[..., None] * hp[:, None, :]  # (Gj, dim_l, d_nonl)
                    rad_l = torch.einsum('gc,dc->gd', phi_j, self.rad_mix[l].weight)  # (Gj, d_nonl)
                    scale = (rad_l * wj[:, None]).type_as(msg)
                    out[l][j] = (msg * scale[:, None, :]).sum(dim=0)
            return tuple(out)

        G = grid_coords.shape[0]
        i = 0
        while i < G:
            j = min(G, i + int(micro_grids))
            sl = slice(i, j)
            args = (
                rho_u[sl],
                rho_d[sl],
                g_u[sl],
                g_d[sl],
                tau_u[sl],
                tau_d[sl],
                grid_coords[sl],
                grid_weights[sl],
            )
            # Only use checkpoint if enabled and there is something to backprop through inputs.
            if use_checkpoint:
                any_req = False
                for a in args:
                    try:
                        if isinstance(a, torch.Tensor) and a.requires_grad:
                            any_req = True
                            break
                    except Exception:
                        pass
                if any_req:
                    dHs = _ckpt(slice_contrib, *args, use_reentrant=False)
                else:
                    dHs = slice_contrib(*args)
            else:
                dHs = slice_contrib(*args)
            for l in range(len(Hs)):
                Hs[l] = Hs[l] + dHs[l]
            i = j
        return tuple(Hs)

    def forward_subset_from_Hs(
        self,
        rho_u: Tensor,
        rho_d: Tensor,
        g_u: Tensor,
        g_d: Tensor,
        tau_u: Tensor,
        tau_d: Tensor,
        grid_coords: Tensor,
        atom_coords: Tensor,
        grid_weights: Tensor,
        Hs: Tuple[Tensor, ...],
        sample_idx: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Evaluate only on sample_idx using prebuilt Hs (two-pass training)."""
        # Local features for the full grid then index, to match heads
        x_ud = self._build_local_features(rho_u, rho_d, g_u, g_d, tau_u, tau_d)
        x_du = self._build_local_features(rho_d, rho_u, g_d, g_u, tau_d, tau_u)
        h_ud = self.repr(x_ud)
        h_du = self.repr(x_du)
        h_local = 0.5 * (h_ud + h_du)
        h_nonl_idx = self._upsample_subset(grid_coords, atom_coords, Hs, sample_idx)
        h_local_idx = h_local.index_select(0, sample_idx)
        fused = torch.cat([h_local_idx, h_nonl_idx], dim=-1)
        fused = self.head_norm(fused)
        body = self.head_body(fused)
        fx_cap = 1.8
        if self.moe_x is not None:
            fx_raw, Gx = self.moe_x(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_x = Gx.detach()
        else:
            fx_raw = self.head_x(body).squeeze(-1)
            self._last_gate_probs_x = None
        F_x = fx_cap / (1.0 + torch.exp(-fx_raw))
        if self.moe_c is not None:
            ec_raw, Gc = self.moe_c(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_c = Gc.detach()
        else:
            ec_raw = self.head_c(body).squeeze(-1)
            self._last_gate_probs_c = None
        e_c = -torch.nn.functional.softplus(ec_raw)
        e_lda_x = _lda_exchange_density(rho_u.index_select(0, sample_idx), rho_d.index_select(0, sample_idx))
        e_xc = e_lda_x * F_x + e_c
        return F_x, e_xc

    def forward_subset(
        self,
        rho_u: Tensor,
        rho_d: Tensor,
        g_u: Tensor,
        g_d: Tensor,
        tau_u: Tensor,
        tau_d: Tensor,
        grid_coords: Tensor,
        atom_coords: Tensor,
        grid_weights: Tensor,
        sample_idx: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Evaluate only on a subset of grid indices (unbiased training).

        Returns (h_enh_idx, e_xc_idx) for the chosen sample_idx.
        """
        # Local features and representation (spin-ordering averaged)
        x_ud = self._build_local_features(rho_u, rho_d, g_u, g_d, tau_u, tau_d)
        x_du = self._build_local_features(rho_d, rho_u, g_d, g_u, tau_d, tau_u)
        h_ud = self.repr(x_ud)
        h_du = self.repr(x_du)
        h_local = 0.5 * (h_ud + h_du)
        # Non-local coarse aggregation
        Hs = self._coarse_points(grid_coords, atom_coords, grid_weights, h_local)
        h_nonl_idx = self._upsample_subset(grid_coords, atom_coords, Hs, sample_idx)
        h_local_idx = h_local.index_select(0, sample_idx)
        fused = torch.cat([h_local_idx, h_nonl_idx], dim=-1)
        fused = self.head_norm(fused)
        body = self.head_body(fused)
        fx_cap = 1.8
        if self.moe_x is not None:
            fx_raw, Gx = self.moe_x(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_x = Gx.detach()
        else:
            fx_raw = self.head_x(body).squeeze(-1)
            self._last_gate_probs_x = None
        F_x = fx_cap / (1.0 + torch.exp(-fx_raw))
        if self.moe_c is not None:
            ec_raw, Gc = self.moe_c(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_c = Gc.detach()
        else:
            ec_raw = self.head_c(body).squeeze(-1)
            self._last_gate_probs_c = None
        e_c = -torch.nn.functional.softplus(ec_raw)
        e_lda_x = _lda_exchange_density(rho_u.index_select(0, sample_idx), rho_d.index_select(0, sample_idx))
        e_xc = e_lda_x * F_x + e_c
        return F_x, e_xc

    def forward(
        self,
        rho_u: Tensor,
        rho_d: Tensor,
        g_u: Tensor,
        g_d: Tensor,
        tau_u: Tensor,
        tau_d: Tensor,
        grid_coords: Tensor,
        atom_coords: Tensor,
        grid_weights: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        # Local features and representation (spin-ordering averaged)
        x_ud = self._build_local_features(rho_u, rho_d, g_u, g_d, tau_u, tau_d)
        x_du = self._build_local_features(rho_d, rho_u, g_d, g_u, tau_d, tau_u)
        h_ud = self.repr(x_ud)
        h_du = self.repr(x_du)
        h_local = 0.5 * (h_ud + h_du)  # spin-order invariant

        # Non-local coarse aggregation
        Hs = self._coarse_points(grid_coords, atom_coords, grid_weights, h_local)
        h_nonl = self._upsample(grid_coords, atom_coords, Hs)

        # Heads: Fx in (0, cap), ec <= 0
        fused = torch.cat([h_local, h_nonl], dim=-1)
        fused = self.head_norm(fused)
        body = self.head_body(fused)
        fx_cap = 1.8
        if self.moe_x is not None:
            fx_raw, Gx = self.moe_x(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_x = Gx.detach()
        else:
            fx_raw = self.head_x(body).squeeze(-1)
            self._last_gate_probs_x = None
        F_x = fx_cap / (1.0 + torch.exp(-fx_raw))
        if self.moe_c is not None:
            ec_raw, Gc = self.moe_c(body, logit_noise_std=self._moe_logit_noise_std)
            self._last_gate_probs_c = Gc.detach()
        else:
            ec_raw = self.head_c(body).squeeze(-1)
            self._last_gate_probs_c = None
        e_c = -torch.nn.functional.softplus(ec_raw)
        # Combine with LDA exchange density
        e_lda_x = _lda_exchange_density(rho_u, rho_d)
        e_xc = e_lda_x * F_x + e_c
        return F_x, e_xc

    def _build_bins_vec(self, grid_coords: Tensor, bin_size: float):
        device = grid_coords.device
        dtype = grid_coords.dtype
        mins = grid_coords.min(dim=0).values
        inv = torch.tensor(1.0 / float(bin_size), device=device, dtype=dtype)
        bc = torch.floor((grid_coords - mins) * inv).to(torch.int64)
        bx, by, bz = bc[:, 0], bc[:, 1], bc[:, 2]
        key = (bx << 42) | (by << 21) | bz
        keys_sorted, perm = torch.sort(key)
        idx_sorted = perm
        uniq, counts = torch.unique_consecutive(keys_sorted, return_counts=True)
        starts = torch.empty_like(counts)
        starts[0] = 0
        if counts.numel() > 1:
            starts[1:] = torch.cumsum(counts[:-1], dim=0)
        return {
            'mins': mins,
            'inv': inv,
            'bin': float(bin_size),
            'keys_sorted': keys_sorted,
            'idx_sorted': idx_sorted,
            'uniq': uniq,
            'starts': starts,
            'counts': counts,
        }

    def _neighbors_from_bins(self, bins_vec, atom_coord: Tensor, r_max: float) -> Tensor:
        device = atom_coord.device
        mins = bins_vec['mins']
        inv = bins_vec['inv']
        uniq = bins_vec['uniq']
        starts = bins_vec['starts']
        counts = bins_vec['counts']
        idx_sorted = bins_vec['idx_sorted']
        bc0 = torch.floor((atom_coord - mins) * inv).to(torch.int64)
        bx0, by0, bz0 = bc0[0], bc0[1], bc0[2]
        rng = int((r_max / float(bins_vec['bin'])) + 1.0)
        offs = torch.arange(-rng, rng + 1, device=device, dtype=torch.int64)
        dx, dy, dz = torch.meshgrid(offs, offs, offs, indexing='ij')
        nbx = bx0 + dx.reshape(-1)
        nby = by0 + dy.reshape(-1)
        nbz = bz0 + dz.reshape(-1)
        nkeys = (nbx << 42) | (nby << 21) | nbz
        pos = torch.searchsorted(uniq, nkeys)
        valid = pos < uniq.numel()
        if valid.any():
            eq = uniq.index_select(0, pos[valid]) == nkeys[valid]
            mask = torch.zeros_like(valid, dtype=torch.bool)
            mask[valid] = eq
        else:
            mask = valid
        pos = pos[mask]
        if pos.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        starts_sel = starts.index_select(0, pos)
        counts_sel = counts.index_select(0, pos)
        idxs = []
        for s, c in zip(starts_sel.tolist(), counts_sel.tolist()):
            if c > 0:
                idxs.append(idx_sorted.narrow(0, s, c))
        if not idxs:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.cat(idxs, dim=0)

    def _get_bins_vec(self, grid_coords: Tensor, bin_size: float):
        # Return cached bins if grid identity and params match; otherwise rebuild
        try:
            ptr = int(grid_coords.data_ptr())
        except Exception:
            ptr = id(grid_coords)
        key = (ptr, int(grid_coords.shape[0]), float(bin_size), str(grid_coords.device))
        if getattr(self, '_bins_key', None) == key and getattr(self, '_bins_vec', None) is not None:
            return self._bins_vec
        bins_vec = self._build_bins_vec(grid_coords, bin_size)
        self._bins_key = key
        self._bins_vec = bins_vec
        return bins_vec
