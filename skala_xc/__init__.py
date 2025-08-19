"""Skala XC: PyTorch-based exchange-correlation functional with PySCF bridge.

This package provides:
- A PyTorch implementation of a Skala-like XC enhancement model.
- A non-local coarse-point layer (atoms as coarse nodes) with spherical features.
- A high-performance bridge to PySCF via a custom eval_xc, with autograd-based
  first derivatives (vxc) for RKS/UKS MGGA.

Notes
-----
- The implementation focuses on correctness and scalability. Heavy-weight parts
  are vectorized and chunked to handle large integration grids.
- The non-local layer uses real spherical-harmonic-like polynomial basis up to
  configurable l_max. Constants are absorbed by learned weights.
- Second/third derivatives (fxc/kxc) are not implemented.
"""

from .model import SkalaModel, SkalaConfig
from .pyscf_bridge import attach_skala_xc
from .gcp_torch import gcp_energy_numpy, gcp_energy_torch

__all__ = [
    "SkalaModel",
    "SkalaConfig",
    "attach_skala_xc",
    "gcp_energy_numpy",
    "gcp_energy_torch",
]
