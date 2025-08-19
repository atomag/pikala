from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import torch

from .model import SkalaModel, SkalaConfig


def _to_torch(x, device: torch.device, requires_grad: bool = False) -> torch.Tensor:
    """Robustly convert numpy-like (or cupy-like) arrays to torch on device.

    - If `x` is a CuPy array (has `.get()`), pull to host first.
    - Otherwise, try `np.asarray(x)`.
    """
    if not isinstance(x, np.ndarray):
        try:
            if hasattr(x, "get"):
                x = x.get()
            else:
                x = np.asarray(x)
        except Exception:
            x = np.array(x)
    t = torch.from_numpy(x).to(device)
    if t.dtype.is_floating_point:
        t.requires_grad_(requires_grad)
    return t


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _chunks(n: int, step: int):
    i = 0
    while i < n:
        j = min(n, i + step)
        yield i, j
        i = j


def _compute_vsigma_rks(g: torch.Tensor, dEdg: torch.Tensor, eps: float = 1e-14) -> torch.Tensor:
    # vsigma = (g · dE/dg) / (2 sigma)
    sigma = (g * g).sum(-1)
    num = (g * dEdg).sum(-1)
    return num / (2.0 * sigma.clamp_min(eps))


def _compute_vsigma_uks(
    g_u: torch.Tensor, g_d: torch.Tensor, dE_dgu: torch.Tensor, dE_dgd: torch.Tensor, eps: float = 1e-14
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Dot products
    suu = (g_u * g_u).sum(-1)
    sdd = (g_d * g_d).sum(-1)
    sud = (g_u * g_d).sum(-1)
    aEa = (g_u * dE_dgu).sum(-1)
    bEb = (g_d * dE_dgd).sum(-1)
    aEb = (g_u * dE_dgd).sum(-1)
    bEa = (g_d * dE_dgu).sum(-1)

    # General case: solve 2x2 for vs_uu, vs_ud then vs_dd from B1
    D = 2.0 * suu * sdd - 2.0 * sud * sud
    good = D.abs() > eps

    vs_uu = torch.zeros_like(suu)
    vs_ud = torch.zeros_like(suu)
    vs_dd = torch.zeros_like(suu)

    # Stable branch
    if good.any():
        Dg = D[good]
        vs_uu[good] = (aEa[good] * sdd[good] - bEa[good] * sud[good]) / Dg
        vs_ud[good] = (2.0 * suu[good] * bEa[good] - 2.0 * sud[good] * aEa[good]) / Dg
        vs_dd[good] = (bEb[good] - sud[good] * vs_ud[good]) / (2.0 * sdd[good].clamp_min(eps))

    # Degenerate branch (colinear or one zero): minimal coupling
    bad = ~good
    if bad.any():
        suu_b = suu[bad]
        sdd_b = sdd[bad]
        aEa_b = aEa[bad]
        bEb_b = bEb[bad]
        vs_ud[bad] = 0.0
        vs_uu[bad] = torch.where(suu_b > eps, aEa_b / (2.0 * suu_b.clamp_min(eps)), torch.zeros_like(suu_b))
        vs_dd[bad] = torch.where(sdd_b > eps, bEb_b / (2.0 * sdd_b.clamp_min(eps)), torch.zeros_like(sdd_b))

    return vs_uu, vs_ud, vs_dd


def attach_skala_xc(
    mf,
    model: Optional[SkalaModel] = None,
    *,
    device: Optional[str] = None,
    chunk_size: int = 200_000,
) -> None:
    """Attach Skala XC to a PySCF mean-field object.

    - Patches mf._numint.eval_xc to compute exc and vxc using the Skala model.
    - Supports RKS/UKS with MGGA-like inputs; higher derivatives (fxc/kxc) not provided.

    Args:
        mf: PySCF RKS/UKS object
        model: SkalaModel; if None, a default-config model is created
        device: torch device string; e.g., 'cuda' or 'cpu' (default auto)
        chunk_size: number of grid points per chunk during evaluation
    """

    import pyscf
    from pyscf.dft import numint as _numint

    if model is None:
        model = SkalaModel(SkalaConfig())

    dev = torch.device(device) if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model.to(dev)
    model.eval()

    ni = mf._numint

    def _ensure_grids():
        if getattr(ni, "grids", None) is None or ni.grids.coords is None:
            mf.grids.build()

    def _eval_xc(self, xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
        if deriv != 1:
            raise NotImplementedError("Skala XC bridge supports deriv=1 (vxc) only")

        _ensure_grids()
        coords = ni.grids.coords
        weights = ni.grids.weights
        atom_coords = mf.mol.atom_coords()

        # Torch tensors on device
        t_coords = _to_torch(coords.astype(np.float64), dev, requires_grad=False)
        t_weights = _to_torch(weights.astype(np.float64), dev, requires_grad=False)
        t_atoms = _to_torch(atom_coords.astype(np.float64), dev, requires_grad=False)

        # Prepare outputs
        if spin == 0:
            # rho shape: (6,N) for MGGA; (den, gx, gy, gz, lapl, tau)
            rho_arr = np.asarray(rho)
            if rho_arr.ndim != 2 or rho_arr.shape[0] < 6:
                raise ValueError("Expected rho shape (6,N) for restricted MGGA")
            N = rho_arr.shape[1]
            exc = np.empty(N, dtype=np.float64)
            vrho = np.empty(N, dtype=np.float64)
            vsigma = np.empty(N, dtype=np.float64)
            vtau = np.empty(N, dtype=np.float64)

            for i0, i1 in _chunks(N, chunk_size):
                sl = slice(i0, i1)
                den = _to_torch(rho_arr[0, sl], dev, requires_grad=True)
                gx = _to_torch(rho_arr[1, sl], dev, requires_grad=True)
                gy = _to_torch(rho_arr[2, sl], dev, requires_grad=True)
                gz = _to_torch(rho_arr[3, sl], dev, requires_grad=True)
                tau = _to_torch(rho_arr[5, sl], dev, requires_grad=True)

                g = torch.stack((gx, gy, gz), dim=-1)

                # Spin-symmetric primitives
                rho_u = 0.5 * den
                rho_d = 0.5 * den
                g_u = 0.5 * g
                g_d = 0.5 * g
                tau_u = 0.5 * tau
                tau_d = 0.5 * tau

                h_enh, e_xc = model(
                    rho_u,
                    rho_d,
                    g_u,
                    g_d,
                    tau_u,
                    tau_d,
                    t_coords[sl, :],
                    t_atoms,
                    t_weights[sl],
                )

                # Total weighted energy of the chunk
                E_chunk = (e_xc * t_weights[sl]).sum()

                # First derivatives wrt primitives den, g, tau
                dE_dvars = torch.autograd.grad(E_chunk, (den, g, tau), allow_unused=False)
                dE_drho, dE_dg, dE_dtau = dE_dvars

                # Map to vxc components
                exc[sl] = _to_numpy(e_xc)
                vrho[sl] = _to_numpy(0.5 * dE_drho + 0.5 * dE_drho)  # average over spins -> equals dE/drho
                vsigma[sl] = _to_numpy(_compute_vsigma_rks(g, dE_dg))
                vtau[sl] = _to_numpy(0.5 * dE_dtau + 0.5 * dE_dtau)

            vxc = [vrho, vsigma, None, vtau]
            return exc, vxc, None, None

        else:
            # Unrestricted: rho is ((6,N),(6,N))
            rho_u = np.asarray(rho[0])
            rho_d = np.asarray(rho[1])
            if rho_u.shape[0] < 6 or rho_d.shape[0] < 6:
                raise ValueError("Expected rho_u/rho_d shape (6,N) for unrestricted MGGA")
            N = rho_u.shape[1]
            exc = np.empty(N, dtype=np.float64)
            vrho = np.empty((N, 2), dtype=np.float64)
            vsigma = np.empty((N, 3), dtype=np.float64)
            vtau = np.empty((N, 2), dtype=np.float64)

            for i0, i1 in _chunks(N, chunk_size):
                sl = slice(i0, i1)
                den_u = _to_torch(rho_u[0, sl], dev, requires_grad=True)
                gux = _to_torch(rho_u[1, sl], dev, requires_grad=True)
                guy = _to_torch(rho_u[2, sl], dev, requires_grad=True)
                guz = _to_torch(rho_u[3, sl], dev, requires_grad=True)
                tau_u = _to_torch(rho_u[5, sl], dev, requires_grad=True)

                den_d = _to_torch(rho_d[0, sl], dev, requires_grad=True)
                gdx = _to_torch(rho_d[1, sl], dev, requires_grad=True)
                gdy = _to_torch(rho_d[2, sl], dev, requires_grad=True)
                gdz = _to_torch(rho_d[3, sl], dev, requires_grad=True)
                tau_d = _to_torch(rho_d[5, sl], dev, requires_grad=True)

                g_u = torch.stack((gux, guy, guz), dim=-1)
                g_d = torch.stack((gdx, gdy, gdz), dim=-1)

                _, e_xc = model(
                    den_u,
                    den_d,
                    g_u,
                    g_d,
                    tau_u,
                    tau_d,
                    t_coords[sl, :],
                    t_atoms,
                    t_weights[sl],
                )

                E_chunk = (e_xc * t_weights[sl]).sum()
                dE = torch.autograd.grad(E_chunk, (den_u, den_d, g_u, g_d, tau_u, tau_d), allow_unused=False)
                dE_drho_u, dE_drho_d, dE_dgu, dE_dgd, dE_dtau_u, dE_dtau_d = dE

                vs_uu, vs_ud, vs_dd = _compute_vsigma_uks(g_u, g_d, dE_dgu, dE_dgd)

                exc[sl] = _to_numpy(e_xc)
                vrho[sl, 0] = _to_numpy(dE_drho_u)
                vrho[sl, 1] = _to_numpy(dE_drho_d)
                vsigma[sl, 0] = _to_numpy(vs_uu)
                vsigma[sl, 1] = _to_numpy(vs_ud)
                vsigma[sl, 2] = _to_numpy(vs_dd)
                vtau[sl, 0] = _to_numpy(dE_dtau_u)
                vtau[sl, 1] = _to_numpy(dE_dtau_d)

            vxc = [vrho, vsigma, None, vtau]
            return exc, vxc, None, None

    # Bind the method to ni instance
    ni.eval_xc = _eval_xc.__get__(ni, type(ni))

    # Leave mf.xc untouched to avoid libxc parsing errors.
