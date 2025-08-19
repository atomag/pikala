"""GPU-accelerated Geometrical Counterpoise (gCP) correction (molecular only).

This module provides a PyTorch/Numpy implementation of the gCP energy for
common DFT/basis combinations (e.g., B3LYP/def2-SVP, def2-SV(P), def2-TZVP). It focuses
on the non-periodic, no-damping branch used for standard gCP corrections
as in Grimme's mctc-gcp for those methods.

Scope and notes:
- Implements energy only (no gradients); CPU reference path is faithful to
  the published formulas; a Torch backend is available but defaults to the
  CPU path for correctness when branching is heavy.
- Supported methods: 'b3lyp/def2svp', 'b3lyp/def2sv(p)', 'b3lyp/sv', 'b3lyp/def2tzvp'
  (synonyms 'dft/def2svp', 'dft/def2sv(p)', 'dft/sv', 'dft/def2tzvp', 'b3lyp/tz', 'dft/tz').
- Elements supported: Z = 1..36 (H..Kr), matching parameter tables here.
- Units: coordinates can be in 'Angstrom' or 'Bohr'; energy returned in Hartree.

If you need other methods/elements, extend the parameter tables as needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import math
import numpy as np

try:
    import torch
    _HAVE_TORCH = True
except Exception:  # pragma: no cover
    _HAVE_TORCH = False

try:  # optional CPU JIT acceleration
    from numba import njit
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False


# Constants
ANG2BOHR = 1.889726124565062  # 1 Angstrom = this many Bohr
EH2KCAL = 627.5094740631


# Parameter tables (Z=1..36). Values ported from gcp/src/gcp.f90 (HFsvp/BASsvp/HFsv/BASsv/HFtz/BAStz)
HFsv = np.array([
    0.009037, 0.008843,
    0.204189, 0.107747, 0.049530, 0.055482, 0.072823, 0.100847, 0.134029, 0.174222,
    0.315616, 0.261123, 0.168568, 0.152287, 0.146909, 0.168248, 0.187882, 0.211160,
    0.374252, 0.460972,
    0.444886, 0.404993, 0.378406, 0.373439, 0.361245, 0.360014, 0.362928, 0.243801, 0.405299, 0.396510,
    0.362671, 0.360457, 0.363355, 0.384170, 0.399698, 0.417307
], dtype=np.float64)

HFsvp = np.array([
    0.008107, 0.008045,
    0.113583, 0.028371, 0.049369, 0.055376, 0.072785, 0.100310, 0.133273, 0.173600,
    0.181140, 0.125558, 0.167188, 0.149843, 0.145396, 0.164308, 0.182990, 0.205668,
    0.200956, 0.299661,
    0.325995, 0.305488, 0.291723, 0.293801, 0.291790, 0.296729, 0.304603, 0.242041, 0.354186, 0.350715,
    0.350021, 0.345779, 0.349532, 0.367305, 0.382008, 0.399709
], dtype=np.float64)

# number of basis functions per element (1..36)
BASsv = np.array([
    2, 2, 3, 3, 9, 9, 9, 9, 9, 9, 7, 7, 13, 13, 13, 13, 13, 13,
    11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 24, 24, 24, 24, 24, 24
], dtype=np.int32)

# def2-TZVP emissivities (HFtz) and basis function counts (BAStz)
# Ported from gcp/src/gcp.f90 (data HFtz / ... / and data BAStz / ... /)
HFtz = np.array([
    0.007577, 0.003312,
    0.086763, 0.009962, 0.013964, 0.005997, 0.004731, 0.005687, 0.006367, 0.007511,
    0.077721, 0.050003, 0.068317, 0.041830, 0.025796, 0.025512, 0.023345, 0.022734,
    0.097241, 0.099167,
    0.219194, 0.189098, 0.164378, 0.147238, 0.137298, 0.127510, 0.118589, 0.0318653, 0.120985, 0.0568313,
    0.090996, 0.071820, 0.063562, 0.064241, 0.061848, 0.061021
], dtype=np.float64)

BAStz = np.array([
    6, 6,      # H, He
    14, 19,    # Li, Be
    31, 31, 31, 31, 31, 31,  # B..Ne
    32, 32,    # Na, Mg
    37, 37, 37, 37, 37, 37,  # Al..Ar
    33, 36,    # K, Ca
    45, 45, 45, 45, 45, 45, 45, 45, 45, 48,  # Sc..Zn (Zn has 48)
    48, 48, 48, 48, 48, 48   # Ga..Kr
], dtype=np.int32)

# Fortran: data BASsvp/2*5,9,9,6*14,15,18,6*18,24,24,10*31,6*32/
BASsvp = np.array([
    5, 5,   # H, He
    9, 9,   # Li, Be
    14, 14, 14, 14, 14, 14,  # B..Ne (6*14)
    15,     # Na
    18,     # Mg
    18, 18, 18, 18, 18, 18,  # Al..Ar (6*18)
    24, 24, # K, Ca
    31, 31, 31, 31, 31, 31, 31, 31, 31, 31,  # Sc..Zn (10*31)
    32, 32, 32, 32, 32, 32  # Ga..Kr (6*32)
], dtype=np.int32)


# Slater exponent base tables (ZA/ ZP/ ZD), Z=1..36 (from setzet)
ZS = np.array([
    1.2000, 1.6469, 0.6534, 1.0365, 1.3990, 1.7210, 2.0348, 2.2399, 2.5644, 2.8812,
    0.8675, 1.1935, 1.5143, 1.7580, 1.9860, 2.1362, 2.3617, 2.5796, 0.9362, 1.2112,
    1.2870, 1.3416, 1.3570, 1.3804, 1.4761, 1.5465, 1.5650, 1.5532, 1.5781, 1.7778,
    2.0675, 2.2702, 2.4546, 2.5680, 2.7523, 2.9299
], dtype=np.float64)

ZP = np.array([
    0.0000, 0.0000, 0.5305, 0.8994, 1.2685, 1.6105, 1.9398, 2.0477, 2.4022, 2.7421,
    0.6148, 0.8809, 1.1660, 1.4337, 1.6755, 1.7721, 2.0176, 2.2501, 0.6914, 0.9329,
    0.9828, 1.0104, 0.9947, 0.9784, 1.0641, 1.1114, 1.1001, 1.0594, 1.0527, 1.2448,
    1.5073, 1.7680, 1.9819, 2.0548, 2.2652, 2.4617
], dtype=np.float64)

ZD = np.array([
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    2.4341, 2.6439, 2.7809, 2.9775, 3.2208, 3.4537, 3.6023, 3.7017, 3.8962, 2.0477,
    2.4022, 2.7421, 0.6148, 0.8809, 1.1660, 1.4337
], dtype=np.float64)


# Shell mapping per element (1s, 2s, 3s treated as 1,2,3)
_SHELL = np.array([
    1, 1,                 # H, He
    2,2,2,2,2,2,2,2,       # Li-Ne
    3,3,3,3,3,3,3,3,       # Na-Ar
    # K-Rn treated as 3s in this model (no explicit 4s/5s here)
    *([3] * (36 - 18))
], dtype=np.int32)


@dataclass
class GCPParams:
    emiss: np.ndarray  # (36,) per-element emissivity
    nbas: np.ndarray   # (36,) per-element #basis functions
    p: Tuple[float, float, float, float]  # sigma, eta, alpha, beta


def _params_for_method(method: str) -> GCPParams:
    m = (method.lower()
         .replace('def2-sv(p)', 'def2sv(p)')
         .replace('def2-svp', 'def2svp')
         .replace('def2-tzvp', 'def2tzvp'))
    if m in ('b3lyp/def2svp', 'dft/def2svp', 'dft/svp', 'b3lyp/svp'):
        emiss = HFsvp.copy()
        nbas = BASsvp.copy()
        p = (0.2990, 1.2605, 0.6438, 1.3694)
        return GCPParams(emiss, nbas, p)
    if m in ('b3lyp/def2sv(p)', 'dft/def2sv(p)', 'dft/sv(p)', 'b3lyp/sv(p)'):
        emiss = HFsvp.copy()
        nbas = BASsvp.copy()
        emiss[0] = HFsv[0]  # H override
        nbas[0] = BASsv[0]
        p = (0.2424, 1.2371, 0.6076, 1.4078)
        return GCPParams(emiss, nbas, p)
    if m in ('b3lyp/sv', 'dft/sv'):
        emiss = HFsv.copy()
        nbas = BASsv.copy()
        p = (0.4048, 1.1626, 0.8652, 1.2375)
        return GCPParams(emiss, nbas, p)
    if m in ('b3lyp/def2tzvp', 'dft/def2tzvp', 'b3lyp/tz', 'dft/tz'):
        emiss = HFtz.copy()
        nbas = BAStz.copy()
        p = (0.2905, 2.2495, 0.8120, 1.4412)
        return GCPParams(emiss, nbas, p)
    raise ValueError(f'Unsupported gCP method: {method}')


def _setzet(eta: float, etaspec: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Slater exponents za, zb for Z=1..36.
    Matches Fortran setzet for etaspec=1.0 (no special r2scan-3c scaling).
    """
    za = np.empty(36, dtype=np.float64)
    for i in range(36):
        z = i + 1
        if z <= 2:
            base = ZS[i]
        elif 3 <= z <= 20 or z >= 31:
            base = 0.5 * (ZS[i] + ZP[i])
        else:  # 21..30
            base = (ZS[i] + ZP[i] + ZD[i]) / 3.0
        za[i] = base
    za[10:36] *= etaspec  # indices 11..36 in Fortran (0-based 10..35)
    za *= eta
    zb = za.copy()
    return za, zb


# Auxiliary integrals A_k(x) and B_k(x)
def _A0(x): return np.exp(-x) / x
def _A1(x): return ((1 + x) * np.exp(-x)) / (x ** 2)
def _A2(x): return ((2 + 2 * x + x * x) * np.exp(-x)) / (x ** 3)
def _A3(x):
    x2 = x * x; x3 = x2 * x
    return ((6 + 6 * x + 3 * x2 + x3) * np.exp(-x)) / (x ** 4)
def _A4(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x
    return ((24 + 24 * x + 12 * x2 + 4 * x3 + x4) * np.exp(-x)) / (x ** 5)
def _A5(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x
    return ((120 + 120 * x + 60 * x2 + 20 * x3 + 5 * x4 + x5) * np.exp(-x)) / (x ** 6)
def _A6(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x; x6 = x5 * x
    return ((720 + 720 * x + 360 * x2 + 120 * x3 + 30 * x4 + 6 * x5 + x6) * np.exp(-x)) / (x ** 7)

def _B0(x): return (np.exp(x) - np.exp(-x)) / x
def _B1(x): return (((1 - x) * np.exp(x)) - ((1 + x) * np.exp(-x))) / (x ** 2)
def _B2(x): return (((2 - 2 * x + x * x) * np.exp(x)) - ((2 + 2 * x + x * x) * np.exp(-x))) / (x ** 3)
def _B3(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x
    xx = (6 - 6 * x + 3 * x2 - x3) * np.exp(x) / x4
    yy = (6 + 6 * x + 3 * x2 + x3) * np.exp(-x) / x4
    return xx - yy
def _B4(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x
    xx = (24 - 24 * x + 12 * x2 - 4 * x3 + x4) * np.exp(x) / x5
    yy = (24 + 24 * x + 12 * x2 + 4 * x3 + x4) * np.exp(-x) / x5
    return xx - yy
def _B5(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x; x6 = x5 * x
    xx = (120 - 120 * x + 60 * x2 - 20 * x3 + 5 * x4 - x5) * np.exp(x) / x6
    yy = (120 + 120 * x + 60 * x2 + 20 * x3 + 5 * x4 + x5) * np.exp(-x) / x6
    return xx - yy
def _B6(x):
    x2 = x * x; x3 = x2 * x; x4 = x3 * x; x5 = x4 * x; x6 = x5 * x; x7 = x6 * x
    xx = (720 - 720 * x + 360 * x2 - 120 * x3 + 30 * x4 - 6 * x5 + x6) * np.exp(x) / x7
    yy = (720 + 720 * x + 360 * x2 + 120 * x3 + 30 * x4 + 6 * x5 + x6) * np.exp(-x) / x7
    return xx - yy


def _Bint_series(x: float, k: int) -> float:
    # Series definition used in Fortran bint for general k (0..6), 12 terms
    if abs(x) < 1e-6:
        s = 0.0
        for i in range(0, k + 1):
            s = (1.0 + ((-1.0) ** i)) / (i + 1.0)
        return s
    s = 0.0
    fact = 1.0
    for i in range(0, 13):
        if i > 0:
            fact *= i
        num = 1.0 - ((-1.0) ** (k + i + 1))
        den = fact * (k + i + 1.0)
        s += num / den * ((-x) ** i)
    return s


def _ssovl_one(r: float, shell_i: int, shell_j: int, za: float, zb: float) -> float:
    # s-type Slater overlap for 1s/2s/3s combos; mirrors Fortran ssovl
    R05 = 0.5 * r
    ax = (za + zb) * R05
    bx = (zb - za) * R05
    same = (za == zb) or (abs(za - zb) < 0.1)
    ii = shell_i * shell_j

    def A0(x): return _A0(x)
    def A1(x): return _A1(x)
    def A2(x): return _A2(x)
    def A3(x): return _A3(x)
    def A4(x): return _A4(x)
    def A5(x): return _A5(x)
    def A6(x): return _A6(x)

    def B0(x): return _B0(x)
    def B1(x): return _B1(x)
    def B2(x): return _B2(x)
    def B3(x): return _B3(x)
    def B4(x): return _B4(x)
    def B5(x): return _B5(x)
    def B6(x): return _B6(x)

    if same:
        if ii == 1:
            norm = 0.25 * math.sqrt((za * zb * r * r) ** 3)
            return norm * (A2(ax) * _Bint_series(bx, 0) - _Bint_series(bx, 2) * A0(ax))
        if ii == 2:
            # Ensure ordering corresponds to <1s|2s> vs <2s|1s> like Fortran
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 5)) * (r ** 4) * 0.125
            return math.sqrt(1.0 / 3.0) * norm * (A3(_ax) * _Bint_series(_bx, 0) - _Bint_series(_bx, 3) * A0(_ax) + A2(_ax) * _Bint_series(_bx, 1) - _Bint_series(_bx, 2) * A1(_ax))
        if ii == 4:
            norm = math.sqrt((za * zb) ** 5) * (r ** 5) * 0.0625
            return (norm / 3.0) * (A4(ax) * _Bint_series(bx, 0) + _Bint_series(bx, 4) * A0(ax) - 2.0 * A2(ax) * _Bint_series(bx, 2))
        if ii == 3:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 7) / 7.5) * (r ** 5) * 0.0625
            return (norm / math.sqrt(3.0)) * (A4(_ax) * _Bint_series(_bx, 0) - _Bint_series(_bx, 4) * A0(_ax) + 2.0 * (A3(_ax) * _Bint_series(_bx, 1) - _Bint_series(_bx, 3) * A1(_ax)))
        if ii == 6:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 5) * (_zb ** 7) / 7.5) * (r ** 6) * 0.03125
            return (norm / 3.0) * (A5(_ax) * _Bint_series(_bx, 0) + A4(_ax) * _Bint_series(_bx, 1) - 2.0 * (A3(_ax) * _Bint_series(_bx, 2) + A2(_ax) * _Bint_series(_bx, 3)) + A1(_ax) * _Bint_series(_bx, 4) + A0(_ax) * _Bint_series(_bx, 5))
        if ii == 9:
            norm = math.sqrt((za * zb * r * r) ** 7) / 480.0
            return (norm / 3.0) * (A6(ax) * _Bint_series(bx, 0) - 3.0 * (A4(ax) * _Bint_series(bx, 2) - A2(ax) * _Bint_series(bx, 4)) - A0(ax) * _Bint_series(bx, 6))
    else:
        if ii == 1:
            norm = 0.25 * math.sqrt((za * zb * r * r) ** 3)
            return norm * (A2(ax) * B0(bx) - B2(bx) * A0(ax))
        if ii == 2:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 5)) * (r ** 4) * 0.125
            return math.sqrt(1.0 / 3.0) * norm * (A3(_ax) * B0(_bx) - B3(_bx) * A0(_ax) + A2(_ax) * B1(_bx) - B2(_bx) * A1(_ax))
        if ii == 4:
            norm = math.sqrt((za * zb) ** 5) * (r ** 5) * 0.0625
            return (norm / 3.0) * (A4(ax) * B0(bx) + B4(bx) * A0(ax) - 2.0 * A2(ax) * B2(bx))
        if ii == 3:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 7) / 7.5) * (r ** 5) * 0.0625
            return (norm / math.sqrt(3.0)) * (A4(_ax) * B0(_bx) - B4(_bx) * A0(_ax) + 2.0 * (A3(_ax) * B1(_bx) - B3(_bx) * A1(_ax)))
        if ii == 6:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 5) * (_zb ** 7) / 7.5) * (r ** 6) * 0.03125
            return (norm / 3.0) * (A5(_ax) * B0(_bx) + A4(_ax) * B1(_bx) - 2.0 * (A3(_ax) * B2(_bx) + A2(_ax) * B3(_bx)) + A1(_ax) * B4(_bx) + A0(_ax) * B5(_bx))
        if ii == 9:
            norm = math.sqrt((za * zb * r * r) ** 7) / 1440.0
            return norm * (A6(ax) * B0(bx) - 3.0 * (A4(ax) * B2(bx) - A2(ax) * B4(bx)) - A0(ax) * B6(bx))
    # Fallback
    return 0.0


def gcp_energy_numpy(Z: np.ndarray, xyz: np.ndarray, method: str = 'b3lyp/def2svp', units: Literal['Angstrom','Bohr'] = 'Angstrom') -> float:
    """Compute gCP energy (Hartree) for a molecule using numpy reference implementation.

    Args:
      Z: (N,) atomic numbers (1..36)
      xyz: (N,3) coordinates in Angstrom or Bohr
      method: gCP parameterization (see supported above)
      units: 'Angstrom' or 'Bohr'
    """
    params = _params_for_method(method)
    emiss = params.emiss
    nbas = params.nbas
    p1, p2, p3, p4 = params.p
    if units.lower().startswith('ang'):
        xyz = xyz * ANG2BOHR
    N = int(Z.shape[0])
    # xva/xvb per atom
    xva = np.empty(N, dtype=np.float64)
    for i in range(N):
        zi = int(Z[i])
        if zi < 1 or zi > 36:
            raise ValueError('Element Z out of supported range [1..36]')
        nvirt = float(nbas[zi - 1]) - 0.5 * float(zi)  # approximate as Fortran
        xva[i] = nvirt
    xvb = xva.copy()
    # Slater exponents
    za_tab, zb_tab = _setzet(p2, 1.0)
    # Shells per element
    shell = _SHELL
    thrR = 60.0  # Bohr cutoff
    thrE = np.finfo(np.float64).eps

    ecp = 0.0
    for i in range(N):
        zi = int(Z[i])
        va = xva[i]
        if va < 0.5 or emiss[zi - 1] < 1e-7:
            continue
        ea = 0.0
        for j in range(N):
            if i == j:
                continue
            zj = int(Z[j])
            vb = xvb[j]
            if vb < 0.5:
                continue
            rij = xyz[i] - xyz[j]
            r = float(np.linalg.norm(rij))
            if r > thrR:
                continue
            sab = _ssovl_one(r, int(shell[zi - 1]), int(shell[zj - 1]), float(za_tab[zi - 1]), float(zb_tab[zj - 1]))
            if abs(sab) <= 0.0 or math.sqrt(abs(sab)) < thrE:
                continue
            ene_old = math.exp(-p3 * (r ** p4)) / math.sqrt(vb * sab)
            if abs(ene_old) < thrE:
                continue
            ea += emiss[zi - 1] * ene_old
        ecp += ea
    gcp = ecp * p1
    return float(gcp)


def gcp_energy_torch(Z: 'torch.Tensor', xyz: 'torch.Tensor', method: str = 'b3lyp/def2svp', units: Literal['Angstrom','Bohr'] = 'Angstrom') -> 'torch.Tensor':  # type: ignore
    """Torch front-end (delegates to numpy for correctness; returns torch scalar)."""
    if not _HAVE_TORCH:
        raise RuntimeError('PyTorch not available')
    Z_np = Z.detach().cpu().to(torch.int32).numpy()
    xyz_np = xyz.detach().cpu().double().numpy()
    e = gcp_energy_numpy(Z_np, xyz_np, method=method, units=units)
    return torch.as_tensor(e, dtype=xyz.dtype, device=xyz.device)


__all__ = ['gcp_energy_numpy', 'gcp_energy_torch']


def _ssovl_debug(r: float, shell_i: int, shell_j: int, za: float, zb: float) -> dict:
    R05 = 0.5 * r
    ax = (za + zb) * R05
    bx = (zb - za) * R05
    same = (za == zb) or (abs(za - zb) < 0.1)
    ii = shell_i * shell_j
    d = {'same': same, 'ii': ii, 'ax': ax, 'bx': bx}

    if same:
        if ii == 1:
            norm = 0.25 * math.sqrt((za * zb * r * r) ** 3)
            d.update({'norm': norm, 'A2': _A2(ax), 'Bint0': _Bint_series(bx, 0), 'Bint2': _Bint_series(bx, 2), 'A0': _A0(ax)})
            d['sab'] = norm * (d['A2'] * d['Bint0'] - d['Bint2'] * d['A0'])
            return d
        if ii == 2:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 5)) * (r ** 4) * 0.125
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A3': _A3(_ax), 'Bint0': _Bint_series(_bx, 0), 'Bint3': _Bint_series(_bx, 3), 'A0': _A0(_ax), 'A2': _A2(_ax), 'Bint1': _Bint_series(_bx, 1), 'Bint2': _Bint_series(_bx, 2), 'A1': _A1(_ax)})
            d['sab'] = math.sqrt(1.0 / 3.0) * norm * (d['A3'] * d['Bint0'] - d['Bint3'] * d['A0'] + d['A2'] * d['Bint1'] - d['Bint2'] * d['A1'])
            return d
        if ii == 4:
            norm = math.sqrt((za * zb) ** 5) * (r ** 5) * 0.0625
            d.update({'norm': norm, 'A4': _A4(ax), 'Bint0': _Bint_series(bx, 0), 'Bint4': _Bint_series(bx, 4), 'A0': _A0(ax), 'A2': _A2(ax), 'Bint2': _Bint_series(bx, 2)})
            d['sab'] = (norm / 3.0) * (d['A4'] * d['Bint0'] + d['Bint4'] * d['A0'] - 2.0 * d['A2'] * d['Bint2'])
            return d
        if ii == 3:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 7) / 7.5) * (r ** 5) * 0.0625
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A4': _A4(_ax), 'Bint0': _Bint_series(_bx, 0), 'Bint4': _Bint_series(_bx, 4), 'A0': _A0(_ax), 'A3': _A3(_ax), 'Bint1': _Bint_series(_bx, 1), 'Bint3': _Bint_series(_bx, 3), 'A1': _A1(_ax)})
            d['sab'] = (norm / math.sqrt(3.0)) * (d['A4'] * d['Bint0'] - d['Bint4'] * d['A0'] + 2.0 * (d['A3'] * d['Bint1'] - d['Bint3'] * d['A1']))
            return d
        if ii == 6:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 5) * (_zb ** 7) / 7.5) * (r ** 6) * 0.03125
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A5': _A5(_ax), 'Bint0': _Bint_series(_bx, 0), 'A4': _A4(_ax), 'Bint1': _Bint_series(_bx, 1), 'A3': _A3(_ax), 'Bint2': _Bint_series(_bx, 2), 'A2': _A2(_ax), 'Bint3': _Bint_series(_bx, 3), 'A1': _A1(_ax), 'Bint4': _Bint_series(_bx, 4), 'A0': _A0(_ax), 'Bint5': _Bint_series(_bx, 5)})
            d['sab'] = (norm / 3.0) * (d['A5'] * d['Bint0'] + d['A4'] * d['Bint1'] - 2.0 * (d['A3'] * d['Bint2'] + d['A2'] * d['Bint3']) + d['A1'] * d['Bint4'] + d['A0'] * d['Bint5'])
            return d
        if ii == 9:
            norm = math.sqrt((za * zb * r * r) ** 7) / 480.0
            d.update({'norm': norm, 'A6': _A6(ax), 'Bint0': _Bint_series(bx, 0), 'A4': _A4(ax), 'Bint2': _Bint_series(bx, 2), 'A2': _A2(ax), 'Bint4': _Bint_series(bx, 4), 'A0': _A0(ax), 'Bint6': _Bint_series(bx, 6)})
            d['sab'] = (norm / 3.0) * (d['A6'] * d['Bint0'] - 3.0 * (d['A4'] * d['Bint2'] - d['A2'] * d['Bint4']) - d['A0'] * d['Bint6'])
            return d
    else:
        if ii == 1:
            norm = 0.25 * math.sqrt((za * zb * r * r) ** 3)
            d.update({'norm': norm, 'A2': _A2(ax), 'B0': _B0(bx), 'B2': _B2(bx), 'A0': _A0(ax)})
            d['sab'] = norm * (d['A2'] * d['B0'] - d['B2'] * d['A0'])
            return d
        if ii == 2:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 5)) * (r ** 4) * 0.125
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A3': _A3(_ax), 'B0': _B0(_bx), 'B3': _B3(_bx), 'A0': _A0(_ax), 'A2': _A2(_ax), 'B1': _B1(_bx), 'B2': _B2(_bx), 'A1': _A1(_ax)})
            d['sab'] = math.sqrt(1.0 / 3.0) * norm * (d['A3'] * d['B0'] - d['B3'] * d['A0'] + d['A2'] * d['B1'] - d['B2'] * d['A1'])
            return d
        if ii == 4:
            norm = math.sqrt((za * zb) ** 5) * (r ** 5) * 0.0625
            d.update({'norm': norm, 'A4': _A4(ax), 'B0': _B0(bx), 'B4': _B4(bx), 'A0': _A0(ax), 'A2': _A2(ax), 'B2': _B2(bx)})
            d['sab'] = (norm / 3.0) * (d['A4'] * d['B0'] + d['B4'] * d['A0'] - 2.0 * d['A2'] * d['B2'])
            return d
        if ii == 3:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 3) * (_zb ** 7) / 7.5) * (r ** 5) * 0.0625
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A4': _A4(_ax), 'B0': _B0(_bx), 'B4': _B4(_bx), 'A0': _A0(_ax), 'A3': _A3(_ax), 'B1': _B1(_bx), 'B3': _B3(_bx), 'A1': _A1(_ax)})
            d['sab'] = (norm / math.sqrt(3.0)) * (d['A4'] * d['B0'] - d['B4'] * d['A0'] + 2.0 * (d['A3'] * d['B1'] - d['B3'] * d['A1']))
            return d
        if ii == 6:
            if shell_i < shell_j:
                _za, _zb = za, zb
            else:
                _za, _zb = zb, za
            _ax = (_za + _zb) * R05
            _bx = (_zb - _za) * R05
            norm = math.sqrt((_za ** 5) * (_zb ** 7) / 7.5) * (r ** 6) * 0.03125
            d.update({'swap': shell_i >= shell_j, 'norm': norm, 'A5': _A5(_ax), 'B0': _B0(_bx), 'A4': _A4(_ax), 'B1': _B1(_bx), 'A3': _A3(_ax), 'B2': _B2(_bx), 'A2': _A2(_ax), 'B3': _B3(_bx), 'A1': _A1(_ax), 'B4': _B4(_bx), 'A0': _A0(_ax), 'B5': _B5(_bx)})
            d['sab'] = (norm / 3.0) * (d['A5'] * d['B0'] + d['A4'] * d['B1'] - 2.0 * (d['A3'] * d['B2'] + d['A2'] * d['B3']) + d['A1'] * d['B4'] + d['A0'] * d['B5'])
            return d
        if ii == 9:
            norm = math.sqrt((za * zb * r * r) ** 7) / 1440.0
            d.update({'norm': norm, 'A6': _A6(ax), 'B0': _B0(bx), 'A4': _A4(ax), 'B2': _B2(bx), 'A2': _A2(ax), 'B4': _B4(bx), 'A0': _A0(ax), 'B6': _B6(bx)})
            d['sab'] = norm * (d['A6'] * d['B0'] - 3.0 * (d['A4'] * d['B2'] - d['A2'] * d['B4']) - d['A0'] * d['B6'])
            return d
    return d


def gcp_debug_two_atom(Z: np.ndarray, xyz: np.ndarray, method: str = 'b3lyp/def2svp', units: str = 'Angstrom') -> dict:
    assert Z.shape[0] == 2 and xyz.shape[0] == 2
    params = _params_for_method(method)
    emiss = params.emiss
    nbas = params.nbas
    p1, p2, p3, p4 = params.p
    if units.lower().startswith('ang'):
        xyz_bohr = xyz * ANG2BOHR
    else:
        xyz_bohr = xyz.copy()
    # va, vb
    xva = float(nbas[int(Z[0]) - 1]) - 0.5 * float(Z[0])
    xvb = float(nbas[int(Z[1]) - 1]) - 0.5 * float(Z[1])
    za_tab, zb_tab = _setzet(p2, 1.0)
    sh = _SHELL
    r = float(np.linalg.norm(xyz_bohr[0] - xyz_bohr[1]))
    # i->j term
    zi, zj = int(Z[0]), int(Z[1])
    di = _ssovl_debug(r, int(sh[zi - 1]), int(sh[zj - 1]), float(za_tab[zi - 1]), float(zb_tab[zj - 1]))
    dj = _ssovl_debug(r, int(sh[zj - 1]), int(sh[zi - 1]), float(za_tab[zj - 1]), float(zb_tab[zi - 1]))
    # ene_old and ea per atom
    ene_i = math.exp(-p3 * (r ** p4)) / math.sqrt(xvb * max(1e-300, di.get('sab', 0.0)))
    ene_j = math.exp(-p3 * (r ** p4)) / math.sqrt(xva * max(1e-300, dj.get('sab', 0.0)))
    ea_i = emiss[zi - 1] * ene_i
    ea_j = emiss[zj - 1] * ene_j
    Egcp = (ea_i + ea_j) * p1
    return {
        'Z': (int(Z[0]), int(Z[1])),
        'r_bohr': r,
        'p': (p1, p2, p3, p4),
        'shells': (int(sh[zi - 1]), int(sh[zj - 1])),
        'za': (float(za_tab[zi - 1]), float(za_tab[zj - 1])),
        'vbasis': (xva, xvb),
        'i_to_j': di,
        'j_to_i': dj,
        'ene_old': (ene_i, ene_j),
        'ea': (ea_i, ea_j),
        'Egcp': Egcp,
        'BSSE_kcal': (ea_i * p1 * EH2KCAL, ea_j * p1 * EH2KCAL),
    }
