#!/usr/bin/env python
"""
Build a small dataset (100 smallest molecules) from MSR-ACC/tae25 at def2-SVP.

For each molecule (closed-shell neutral), run B3LYP/def2-SVP, compute
meta-GGA grid features on PySCF grids, and save per-molecule shards:

Saved fields per shard (.npz):
- coords: (G,3) grid points [Bohr]
- weights: (G,) quadrature weights
- atoms: (A,3) atomic coordinates [Bohr]
- rho_u, rho_d: (G,)
- g_u, g_d: (G,3)
- tau_u, tau_d: (G,)
- etot: scalar total energy (Eh)
- exc: scalar exchange-correlation energy (Eh)
- etot_minus_exc: scalar E_tot - E_xc (Eh)
- meta: dict with name, natoms, source path, charge, multiplicity

Notes:
- Uses RKS for multiplicity = 1; others are skipped for this small set.
- Discards grid points with rho < 1e-8 for numerical stability.
- No dispersion correction; if desired, add a D3(BJ) term into etot_minus_exc.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pyscf import dft, gto
import torch
import sys as _sys
_sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from skala_xc import gcp_energy_numpy
try:
    import polars as pl  # optional, used when --registry is provided
    _HAVE_PL = True
except Exception:
    _HAVE_PL = False

try:
    # Optional D3(BJ) via dftd3 package
    from dftd3.interface import DispersionModel as D3DispersionModel, ModifiedRationalDampingParam
    _HAVE_D3 = True
except Exception:
    _HAVE_D3 = False
try:
    import tad_dftd4 as _D4  # preferred
    _HAVE_D4 = True
except Exception:
    try:
        import dftd4 as _D4  # alternative package name
        _HAVE_D4 = True
    except Exception:
        _HAVE_D4 = False


@dataclass
class MolMeta:
    name: str
    natoms: int
    path: str
    charge: float
    multiplicity: int


def list_smallest_molecules(root: str, k: int = 100) -> List[MolMeta]:
    files = sorted(Path(root).glob("*.json"))
    metas: List[MolMeta] = []
    for f in files:
        try:
            with open(f) as fh:
                d = json.load(fh)
            symbols = d["symbols"]
            natoms = len(symbols)
            name = d.get("name", f.stem)
            charge = float(d.get("molecular_charge", 0.0))
            mult = int(d.get("molecular_multiplicity", 1))
            metas.append(MolMeta(name=name, natoms=natoms, path=str(f), charge=charge, multiplicity=mult))
        except Exception:
            continue
    metas.sort(key=lambda m: (m.natoms, m.name))
    # Filter to closed-shell neutral first
    closed = [m for m in metas if m.charge == 0.0 and m.multiplicity == 1]
    if len(closed) >= k:
        return closed[:k]
    return metas[:k]


def load_sequence_from_registry(registry_csv: str, k: int | None, offset: int, id_start: int | None = None, id_end: int | None = None) -> List[MolMeta]:
    if not _HAVE_PL:
        raise RuntimeError('polars not available; install polars to use --registry')
    df = pl.read_csv(registry_csv)
    # Default: smallest first → sort by natoms (A) then by label (name)
    # If a registry id-range is provided, filter by that range and keep id order
    if id_start is not None or id_end is not None:
        if 'id' not in df.columns:
            df = df.with_row_index(name='id')
        lo = id_start if id_start is not None else int(df.select(pl.col('id').min()).item())
        hi = id_end if id_end is not None else int(df.select(pl.col('id').max()).item())
        df = df.filter((pl.col('id') >= lo) & (pl.col('id') <= hi)).sort('id')
    else:
        df = df.sort(['natoms', 'name'])
    # Build MolMeta list from rows
    def to_meta(row) -> MolMeta:
        return MolMeta(name=str(row['name']), natoms=int(row['natoms']), path=str(row['path']),
                       charge=int(row.get('charge', 0) or 0), multiplicity=int(row.get('multiplicity', 1) or 1))
    rows = df.iter_rows(named=True)
    metas_all = [to_meta(r) for r in rows]
    # Apply offset/k slice
    end = None if k is None else (offset + k)
    return metas_all[offset:end]


def build_pyscf_mol(d: Dict, basis: str = "def2-svp") -> gto.Mole:
    symbols = d["symbols"]
    geom = np.array(d["geometry"], dtype=float).reshape(-1, 3)
    units = d.get("units") or "Angstrom"
    charge = int(round(float(d.get("molecular_charge", 0.0))))
    mult = int(d.get("molecular_multiplicity", 1))
    spin = mult - 1

    mol = gto.Mole()
    mol.unit = units  # assume Angstrom if missing
    mol.atom = [(sym, tuple(xyz)) for sym, xyz in zip(symbols, geom)]
    mol.charge = charge
    mol.spin = spin
    mol.basis = basis
    mol.build()
    return mol


def _compute_dispersion(mol: gto.Mole, disp: str = 'auto') -> tuple[float, str]:
    # Returns (energy in Hartree, model_used) using D4 (preferred) or D3(BJ)
    bohr_to_ang = 0.529177210903
    Z = mol.atom_charges().astype(int)
    posA = mol.atom_coords() * bohr_to_ang
    func = 'b3lyp'
    if disp == 'none':
        return 0.0, 'none'
    if disp in ('auto', 'd4') and _HAVE_D4:
        # First attempt: tad-dftd4 programmatic API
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
            # Let library compute EEQ charges internally (do not pass q)
            e_atom = calc.calculate(numbers=Zt, positions=Xt, charge=torch.tensor(0.0, dtype=torch.float64), param=param)
            return float(e_atom.sum().cpu().item()), 'd4'
        except Exception:
            pass
        # Second attempt: dftd4.interface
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
            return float(out['energy']), 'd4'
        except Exception:
            pass
        # Fallthrough to D3 if allowed
    if disp in ('auto', 'd3') and _HAVE_D3:
        try:
            dm = D3DispersionModel(numbers=Z, positions=posA)
            param = ModifiedRationalDampingParam(method=func)
            return float(dm.get_dispersion(param, grad=False)['energy']), 'd3'
        except Exception:
            return 0.0, 'none'
    # Strict mode: if explicitly requested D4 or D3 but unavailable/failed, raise
    if disp == 'd4':
        raise RuntimeError('D4 dispersion requested but not available or failed to compute')
    if disp == 'd3':
        raise RuntimeError('D3 dispersion requested but not available or failed to compute')
    return 0.0, 'none'


def _compute_gcp_energy(mol: gto.Mole, method: str | None) -> float:
    """Compute gCP energy (Hartree).

    Tries internal NumPy implementation first; if the method is unsupported,
    falls back to calling the bundled gcp64 executable if available.
    """
    if not method:
        return 0.0
    try:
        Z = mol.atom_charges().astype(int)
        coords_bohr = mol.atom_coords()
        return float(gcp_energy_numpy(Z, coords_bohr, method=method, units='Bohr'))
    except Exception:
        # Fallback to external gcp64
        try:
            import tempfile, subprocess, re
            root = Path(__file__).resolve().parent.parent
            exe = root / 'gcp64'
            if not exe.exists():
                return 0.0
            bohr_to_ang = 0.529177210903
            Z = mol.atom_charges().astype(int)
            posA = mol.atom_coords() * bohr_to_ang
            # Build XYZ
            lines = [str(len(Z)), 'generated by build_msracc_100.py']
            for i in range(len(Z)):
                sym = mol.atom_symbol(i)
                x, y, z = posA[i]
                lines.append(f"{sym} {x:.10f} {y:.10f} {z:.10f}")
            with tempfile.TemporaryDirectory() as td:
                from pathlib import Path as _P
                xyzp = _P(td) / 'mol.xyz'
                xyzp.write_text("\n".join(lines))
                out = subprocess.run([str(exe), xyzp.name, '-l', method], cwd=td, capture_output=True, text=True)
                m = re.search(r"Egcp:\s*([0-9Ee+\-\.]+)\s*/\s*\(a\.u\.\)", out.stdout)
                if m:
                    return float(m.group(1))
        except Exception:
            return 0.0
    return 0.0


def compute_features(
    mol: gto.Mole,
    with_d3: bool = False,
    with_gcp: str | None = None,
    use_gpu4pyscf: bool = False,
    disp_kind: str = 'auto',
    use_df: bool = False,
    float32: bool = False,
    scf_warm_cycles: int = 8,
    scf_warm_grid_level: int = 1,
    scf_level_shift: float = 0.5,
    scf_damp: float = 0.3,
    scf_ediis_warm: bool = True,
    scf_diis_space: int = 14,
    scf_diis_start: int = 4,
    scf_smearing_mha: float = 1.0,
    scf_newton_fallback: bool = True,
    scf_max_cycle: int = 80,
    scf_final_grid_level: int = 3,
    scf_conv_tol: float = 1e-7,
    scf_max_delta_e: float | None = None,
    scf_large_step_after: int = 80,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    # Helper to count SCF iterations via PySCF callback
    def _attach_cycle_counter(mf_obj):
        counter = {'n': 0}
        try:
            def _cb(envs):
                c = envs.get('cycle', None)
                if c is not None:
                    counter['n'] = max(counter['n'], int(c) + 1)
            mf_obj.callback = _cb
        except Exception:
            pass
        return counter

    def _cycles_from_summary(mf_obj) -> int:
        try:
            summ = getattr(mf_obj, 'scf_summary', None)
            if isinstance(summ, dict):
                for k in ('num_cycle', 'cycle', 'iterations', 'niter', 'ncycle'):
                    v = summ.get(k, None)
                    if isinstance(v, (int, float)):
                        return int(v)
        except Exception:
            return 0
        return 0

    def _cycles_guess(mf_obj) -> int:
        try:
            import numpy as _np  # use local alias
            best = 0
            for name in dir(mf_obj):
                lname = name.lower()
                if any(s in lname for s in ('cycle', 'iter', 'niter', 'ncycle', 'iteration', 'steps', 'nsteps')):
                    try:
                        v = getattr(mf_obj, name)
                        if isinstance(v, (int, float)) or (hasattr(v, 'dtype') and str(getattr(v, 'dtype', ''))[:3] in ('int','flo')):
                            iv = int(v)
                            if iv > best:
                                best = iv
                    except Exception:
                        continue
            return int(best)
        except Exception:
            return 0
    def _cycles_from_log(txt: str) -> int:
        try:
            import re as _re
            mx = -1
            for ln in txt.splitlines():
                m = _re.match(r"\s*cycle=\s*(\d+)", ln)
                if m:
                    v = int(m.group(1))
                    if v > mx:
                        mx = v
            if mx >= 0:
                return int(mx)
            # Fallback: count SCF energy lines (exclude converged summary)
            c = 0
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith('SCF energy =') and ('converged' not in s):
                    c += 1
            return int(c)
        except Exception:
            return 0
    # Ensure numpy arrays when running on GPU (cupy)
    def _to_numpy(x):
        try:
            import cupy as _cp  # type: ignore
            if isinstance(x, _cp.ndarray):
                return _cp.asnumpy(x)
        except Exception:
            pass
        if hasattr(x, 'get'):
            try:
                return x.get()
            except Exception:
                pass
        try:
            return np.asarray(x)
        except Exception:
            return x
    def _parse_scf_log_metrics(txt: str) -> Tuple[List[int], List[float], List[float], List[float]]:
        import re as _re
        cyc_list: List[int] = []
        de_list: List[float] = []
        ddm_list: List[float] = []
        g_list: List[float] = []
        for ln in txt.splitlines():
            # Example: cycle= 36 E= -264.3987  delta_E= -0.0523  |g|= 0.175  |ddm|= 1.77
            mcy = _re.search(r"\bcycle=\s*(\d+)", ln)
            m = _re.search(r"delta_E=\s*([\-0-9Ee\+\.]+)", ln)
            if m:
                try:
                    de_list.append(float(m.group(1)))
                    cyc_list.append(int(mcy.group(1)) if mcy else (cyc_list[-1] + 1 if cyc_list else 1))
                except Exception:
                    pass
            m2 = _re.search(r"\|ddm\|=\s*([\-0-9Ee\+\.]+)", ln)
            if m2:
                try:
                    ddm_list.append(float(m2.group(1)))
                except Exception:
                    pass
            m3 = _re.search(r"\|g\|=\s*([\-0-9Ee\+\.]+)", ln)
            if m3:
                try:
                    g_list.append(float(m3.group(1)))
                except Exception:
                    pass
        return cyc_list, de_list, ddm_list, g_list
    # Choose RKS or UKS based on spin
    if mol.spin == 0:
        mf = dft.RKS(mol)
    else:
        mf = dft.UKS(mol)
    if use_gpu4pyscf:
        try:
            import gpu4pyscf  # noqa: F401
            if hasattr(mf, 'to_gpu'):
                mf = mf.to_gpu()
            else:
                try:
                    from gpu4pyscf.dft import rks as grks, uks as guks
                    mf = grks.RKS(mol) if mol.spin == 0 else guks.UKS(mol)
                except Exception:
                    pass
        except Exception:
            pass
    if use_df:
        try:
            mf = mf.density_fit()
        except Exception:
            pass
    from pyscf import scf as _scf
    # Warm-up phase
    mf.xc = "B3LYP"
    # Silence warm-up SCF logs to avoid confusion when warm-up does not converge
    try:
        mf.verbose = 0
    except Exception:
        pass
    mf.grids.level = int(scf_warm_grid_level)
    mf.conv_tol = float(scf_conv_tol)
    mf.max_cycle = int(scf_warm_cycles)
    try:
        mf.diis_space = scf_diis_space
    except Exception:
        pass
    if scf_ediis_warm:
        try:
            mf.diis = _scf.diis.EDIIS(mf)
        except Exception:
            pass
    if scf_level_shift and scf_level_shift > 0:
        mf.level_shift = float(scf_level_shift)
    if scf_damp and scf_damp > 0:
        mf.damp = float(scf_damp)
    if (not use_gpu4pyscf) and scf_smearing_mha and scf_smearing_mha > 0:
        try:
            sigma = float(scf_smearing_mha) * 1e-3
            mf = _scf.addons.smearing_(mf, sigma=sigma)
        except Exception:
            pass
    # Attach counter after any smearing wrapper
    warm_ctr = _attach_cycle_counter(mf)
    # Capture stdout to count GPU iterations reliably
    import io as _io, contextlib as _ctx
    _buf_w = _io.StringIO()
    _vb_old = getattr(mf, 'verbose', None)
    try:
        if _vb_old is not None and _vb_old < 4:
            mf.verbose = 4
    except Exception:
        pass
    from contextlib import redirect_stdout as _rso, redirect_stderr as _rse
    # Also redirect PySCF logger target if available
    _stdout_old = getattr(mf, 'stdout', None)
    try:
        mf.stdout = _buf_w
    except Exception:
        pass
    with _rso(_buf_w), _rse(_buf_w):
        e_w = mf.kernel()
    dm_w = mf.make_rdm1()
    # Resolve warm cycles (GPU fallback via captured log, then summary/guess)
    scf_cycles_warm = int(warm_ctr.get('n', 0))
    if scf_cycles_warm <= 0:
        try:
            _txt_w = _buf_w.getvalue()
            _cw = _cycles_from_log(_txt_w)
            if _cw > 0:
                scf_cycles_warm = _cw
        except Exception:
            pass
    if scf_cycles_warm <= 0:
        scf_cycles_warm = _cycles_from_summary(mf) or _cycles_guess(mf)
    try:
        if _vb_old is not None:
            mf.verbose = _vb_old
    except Exception:
        pass
    try:
        if _stdout_old is not None:
            mf.stdout = _stdout_old
    except Exception:
        pass

    # Final clean pass (new object, no smearing, no damping/shift)
    from pyscf import dft as _dft
    mf2 = _dft.RKS(mol) if mol.spin == 0 else _dft.UKS(mol)
    if use_gpu4pyscf:
        try:
            import gpu4pyscf  # noqa: F401
            if hasattr(mf2, 'to_gpu'):
                mf2 = mf2.to_gpu()
        except Exception:
            pass
    if use_df:
        try:
            mf2 = mf2.density_fit()
        except Exception:
            pass
    mf2.xc = "B3LYP"
    # Keep final SCF logs moderate; avoid overly verbose output
    try:
        if getattr(mf2, 'verbose', 4) > 4:
            mf2.verbose = 4
    except Exception:
        pass
    mf2.grids.level = int(scf_final_grid_level)
    mf2.conv_tol = float(scf_conv_tol)
    mf2.max_cycle = int(scf_max_cycle)
    # Hybrid EDIIS -> DIIS switching within the final pass
    final_switch_min_cycles = 4  # start with EDIIS for first 3-5 cycles
    final_switch_factor = 10.0   # or until residual drops by x10
    try:
        mf2.diis_space = scf_diis_space
        mf2.diis_start_cycle = 1
        mf2.diis = _scf.diis.EDIIS(mf2)
    except Exception:
        pass
    if hasattr(mf2, 'level_shift'):
        mf2.level_shift = 0.0
    if hasattr(mf2, 'damp'):
        mf2.damp = 0.0
    # Attach combined callback to count cycles and switch EDIIS->DIIS
    final_ctr = {'n': 0}
    _res0 = {'ddm0': None, 'switched': False}
    def _final_cb(envs):
        try:
            c = envs.get('cycle', None)
            if c is not None:
                final_ctr['n'] = max(final_ctr['n'], int(c) + 1)
            # Residual (density change) if available
            ddm = envs.get('norm_ddm', None)
            if ddm is None:
                ddm = envs.get('drho', None)
            if _res0['ddm0'] is None and ddm is not None:
                _res0['ddm0'] = float(ddm)
            # Switch condition: after min cycles, and residual reduced by factor
            if (not _res0['switched']) and (c is not None) and (int(c) + 1 >= final_switch_min_cycles):
                ok_drop = False
                if (_res0['ddm0'] is not None) and (ddm is not None) and (_res0['ddm0'] > 0):
                    try:
                        ok_drop = (float(ddm) <= (float(_res0['ddm0']) / final_switch_factor))
                    except Exception:
                        ok_drop = False
                if ok_drop or (int(c) + 1 >= final_switch_min_cycles):
                    try:
                        mf2.diis = _scf.diis.DIIS(mf2)
                        mf2.diis_start_cycle = 1
                        _res0['switched'] = True
                    except Exception:
                        pass
        except Exception:
            pass
    try:
        mf2.callback = _final_cb
    except Exception:
        pass
    _buf_f = _io.StringIO()
    _vb2_old = getattr(mf2, 'verbose', None)
    try:
        if _vb2_old is not None and _vb2_old < 4:
            mf2.verbose = 4
    except Exception:
        pass
    _stdout2_old = getattr(mf2, 'stdout', None)
    try:
        mf2.stdout = _buf_f
    except Exception:
        pass
    with _rso(_buf_f), _rse(_buf_f):
        e_tot = mf2.kernel(dm0=dm_w)
    if (not mf2.converged) and scf_newton_fallback:
        try:
            mfN = mf2.newton()
            try:
                if getattr(mfN, 'verbose', 4) > 4:
                    mfN.verbose = 4
            except Exception:
                pass
            newton_ctr = _attach_cycle_counter(mfN)
            _buf_n = _io.StringIO()
            _stdoutN_old = getattr(mfN, 'stdout', None)
            try:
                mfN.stdout = _buf_n
            except Exception:
                pass
            with _rso(_buf_n), _rse(_buf_n):
                e_tot = mfN.kernel(dm0=mf2.make_rdm1())
            mf2 = mfN
        except Exception:
            newton_ctr = {'n': 0}
            pass
    else:
        newton_ctr = {'n': 0}
    if not mf2.converged:
        raise RuntimeError("SCF did not converge in final pass")

    # Optional: guard against large per-step energy changes
    if scf_max_delta_e is not None and scf_max_delta_e > 0:
        txt_all = _buf_f.getvalue()
        try:
            if '_buf_n' in locals():
                txt_all += "\n" + _buf_n.getvalue()
        except Exception:
            pass
        cyc_list, de_list, ddm_list, g_list = _parse_scf_log_metrics(txt_all)
        def _exceeds(de_list: List[float], cyc_list: List[int]) -> bool:
            if not de_list:
                return False
            if scf_large_step_after is None or scf_large_step_after <= 0:
                return max(abs(x) for x in de_list) > float(scf_max_delta_e)
            vals = [abs(de_list[i]) for i in range(len(de_list)) if cyc_list[i] >= int(scf_large_step_after)]
            return (max(vals) > float(scf_max_delta_e)) if vals else False
        if _exceeds(de_list, cyc_list):
            # Retry with a more conservative final policy (EDIIS + damping + level_shift)
            from pyscf import dft as _dft
            mf3 = _dft.RKS(mol) if mol.spin == 0 else _dft.UKS(mol)
            if use_gpu4pyscf:
                try:
                    import gpu4pyscf  # noqa: F401
                    if hasattr(mf3, 'to_gpu'):
                        mf3 = mf3.to_gpu()
                except Exception:
                    pass
            if use_df:
                try:
                    mf3 = mf3.density_fit()
                except Exception:
                    pass
            mf3.xc = "B3LYP"
            mf3.grids.level = int(scf_final_grid_level)
            mf3.conv_tol = float(scf_conv_tol)
            mf3.max_cycle = int(max(200, scf_max_cycle))
            try:
                mf3.diis = _scf.diis.EDIIS(mf3)
                mf3.diis_space = max(20, scf_diis_space)
                mf3.diis_start_cycle = 1
            except Exception:
                pass
            try:
                mf3.level_shift = max(0.5, float(scf_level_shift) if scf_level_shift else 0.5)
            except Exception:
                pass
            try:
                mf3.damp = max(0.3, float(scf_damp) if scf_damp else 0.3)
            except Exception:
                pass
            _buf_f2 = _io.StringIO()
            _vb3_old = getattr(mf3, 'verbose', None)
            _stdout3_old = getattr(mf3, 'stdout', None)
            try:
                if _vb3_old is not None and _vb3_old < 4:
                    mf3.verbose = 4
            except Exception:
                pass
            try:
                mf3.stdout = _buf_f2
            except Exception:
                pass
            with _rso(_buf_f2), _rse(_buf_f2):
                e_tot3 = mf3.kernel(dm0=dm_w)
            # Parse again
            cyc2, de2, _, _ = _parse_scf_log_metrics(_buf_f2.getvalue())
            try:
                if _vb3_old is not None:
                    mf3.verbose = _vb3_old
            except Exception:
                pass
            try:
                if _stdout3_old is not None:
                    mf3.stdout = _stdout3_old
            except Exception:
                pass
            if (not getattr(mf3, 'converged', False)) or _exceeds(de2, cyc2):
                mval = 0.0
                try:
                    mval = max([abs(x) for x in (de2 or de_list)])
                except Exception:
                    mval = 0.0
                raise RuntimeError(f"SCF large step: max |delta_E|={mval:.3e} > {float(scf_max_delta_e):.3e}")
            else:
                # Accept the conservative result
                mf2 = mf3
                e_tot = e_tot3

    # Energies
    exc = float(mf2.scf_summary.get("exc", 0.0)) if hasattr(mf2, "scf_summary") else 0.0
    # dispersion: prefer D4 if available
    e_disp, disp_used = _compute_dispersion(mol, disp='d4' if disp_kind == 'd4' else ('d3' if disp_kind == 'd3' else 'auto'))
    # gCP correction (optional)
    e_gcp = _compute_gcp_energy(mol, with_gcp) if with_gcp else 0.0
    etot_minus_exc = float(e_tot - exc + e_disp + e_gcp)

    # Grids and DM
    from pyscf.dft import numint as _numint
    import time as _time
    ni = _numint.NumInt()  # use CPU NumInt for robustness
    grids = mf2.grids
    coords = grids.coords  # Bohr
    weights = grids.weights
    # Pull to CPU numpy if GPU arrays
    if hasattr(coords, 'get'):
        coords = coords.get()
    if hasattr(weights, 'get'):
        weights = weights.get()

    # AO and rho for MGGA on CPU
    ao = ni.eval_ao(mol, coords, deriv=2)
    dm = mf2.make_rdm1()
    if hasattr(dm, 'get'):
        dm = dm.get()
    rho = ni.eval_rho(mol, ao, dm, xctype="MGGA")

    # Map rho to spin channels
    if mol.spin == 0:
        den = rho[0]
        gx, gy, gz = rho[1], rho[2], rho[3]
        lap = rho[4]
        tau = rho[5]
        # Discard low-density points
        mask = den >= 1e-8
        coords = coords[mask]
        weights = weights[mask]
        den = den[mask]
        gx, gy, gz = gx[mask], gy[mask], gz[mask]
        lap = lap[mask]
        tau = tau[mask]
        rho_u = 0.5 * den
        rho_d = 0.5 * den
        g_u = np.stack([0.5 * gx, 0.5 * gy, 0.5 * gz], axis=-1)
        g_d = g_u.copy()
        tau_u = 0.5 * tau
        tau_d = 0.5 * tau
    else:
        # rho shape: (2,6,N)
        ru, rd = rho
        den_u, den_d = ru[0], rd[0]
        gux, guy, guz = ru[1], ru[2], ru[3]
        gdx, gdy, gdz = rd[1], rd[2], rd[3]
        lap_u, lap_d = ru[4], rd[4]
        tau_u, tau_d = ru[5], rd[5]
        den = den_u + den_d
        mask = den >= 1e-8
        coords = coords[mask]
        weights = weights[mask]
        rho_u, rho_d = den_u[mask], den_d[mask]
        g_u = np.stack([gux[mask], guy[mask], guz[mask]], axis=-1)
        g_d = np.stack([gdx[mask], gdy[mask], gdz[mask]], axis=-1)
        lap = (lap_u + lap_d)[mask]
        tau_u = tau_u[mask]
        tau_d = tau_d[mask]

    atoms_bohr = mol.atom_coords()  # Bohr

    # Compute invariants for ML-XC stability (total density, spin polarisation, reduced gradient, alpha)
    rho_tot = rho_u + rho_d
    g_tot = g_u + g_d
    g2 = (g_tot[..., 0] ** 2 + g_tot[..., 1] ** 2 + g_tot[..., 2] ** 2)
    # spin polarisation (clamped)
    with np.errstate(divide='ignore', invalid='ignore'):
        zeta = (rho_u - rho_d) / np.where(rho_tot > 0, rho_tot, 1.0)
        zeta = np.clip(zeta, -1.0, 1.0)
    # reduced gradient s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3))
    C_s = (2.0 * (3.0 * np.pi ** 2) ** (1.0 / 3.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(rho_tot > 0, np.sqrt(g2) / (C_s * rho_tot ** (4.0 / 3.0)), 0.0)
    # kinetic indicators
    tau_tot = tau_u + tau_d
    with np.errstate(divide='ignore', invalid='ignore'):
        tau_W = np.where(rho_tot > 0, g2 / (8.0 * rho_tot), 0.0)
        tau_UEG = (3.0 / 10.0) * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * (rho_tot ** (5.0 / 3.0))
        alpha = np.where(tau_UEG > 0, (tau_tot - tau_W) / tau_UEG, 0.0)
    # clip alpha to avoid extreme tails
    alpha = np.clip(alpha, -10.0, 100.0)

    if float32:
        coords = coords.astype(np.float32)
        weights = weights.astype(np.float32)
        atoms_bohr = atoms_bohr.astype(np.float32)
        rho_u = rho_u.astype(np.float32)
        rho_d = rho_d.astype(np.float32)
        g_u = g_u.astype(np.float32)
        g_d = g_d.astype(np.float32)
        tau_u = tau_u.astype(np.float32)
        tau_d = tau_d.astype(np.float32)
        rho_tot = rho_tot.astype(np.float32)
        zeta = zeta.astype(np.float32)
        s = s.astype(np.float32)
        alpha = alpha.astype(np.float32)
        g2 = g2.astype(np.float32)
        lap = lap.astype(np.float32)

    # LDA-x baseline (for Δ-learning); energy density and integrated total
    try:
        c_x = -0.75 * (6.0 / float(np.pi)) ** (1.0 / 3.0)
        # compute in float64 for accuracy regardless of storage dtype
        e_xc0_local = c_x * (np.clip(rho_u, 0.0, None).astype(np.float64) ** (4.0 / 3.0) +
                             np.clip(rho_d, 0.0, None).astype(np.float64) ** (4.0 / 3.0))
        E_xc0_total = np.array((e_xc0_local * weights.astype(np.float64)).sum(dtype=np.float64), dtype=np.float64)
    except Exception:
        e_xc0_local = None
        E_xc0_total = np.array(np.nan, dtype=np.float64)

    # Include dispersion and gCP as scalars in the npz for convenience
    E_d4_val = float(e_disp) if disp_used == 'd4' else float('nan')
    arrays = dict(
        coords=coords,
        weights=weights,
        atoms=atoms_bohr,
        rho_u=rho_u, rho_d=rho_d,
        g_u=g_u, g_d=g_d,
        tau_u=tau_u, tau_d=tau_d,
        # Invariants
        rho=rho_tot, zeta=zeta, s=s, alpha=alpha, g2=g2, lap=lap,
        # Energies (for convenience)
        E_disp=np.array(float(e_disp), dtype=np.float64),
        E_d4=np.array(E_d4_val, dtype=np.float64),
        E_gcp=np.array(float(e_gcp), dtype=np.float64),
        E_total=np.array(float(e_tot), dtype=np.float64),
        E_tot_minus_xc=np.array(float(etot_minus_exc), dtype=np.float64),
        E_xc_ref=np.array(float(exc), dtype=np.float64),
        E_xc0_total=E_xc0_total,
    )
    # Optional local baseline storage (disabled by default to save space). Enable as needed.

    # AO-level lean extras for DeepSCF and diagnostics
    try:
        S = _to_numpy(mf2.get_ovlp())
    except Exception:
        try:
            S = _to_numpy(mol.intor('int1e_ovlp'))
        except Exception:
            S = None
    try:
        Hc = _to_numpy(mf2.get_hcore())
    except Exception:
        Hc = None
    dm_fin = mf2.make_rdm1()
    if hasattr(dm_fin, 'get'):
        try:
            dm_fin = dm_fin.get()
        except Exception:
            pass
    Fu = Fd = None
    try:
        F = mf2.get_fock(dm=dm_fin)
        # UKS returns (Fu, Fd); RKS returns single F
        if isinstance(F, tuple) or (hasattr(F, 'ndim') and getattr(F, 'ndim', 0) == 3):
            Fu, Fd = (_to_numpy(F[0]), _to_numpy(F[1])) if isinstance(F, tuple) else (_to_numpy(F[0]), _to_numpy(F[1]))
        else:
            Fu, Fd = _to_numpy(F), _to_numpy(F)
    except Exception:
        Fu = Fd = None

    # Pack symmetric matrices lower-triangular to reduce size
    def _pack_lt(M: np.ndarray | None) -> np.ndarray | None:
        if M is None:
            return None
        try:
            n = M.shape[-1]
            idx = np.tril_indices(n)
            return M[idx].astype(np.float32 if float32 else np.float64)
        except Exception:
            return None

    # Density matrices per spin
    if dm_fin.ndim == 3:
        Pu = _to_numpy(dm_fin[0])
        Pd = _to_numpy(dm_fin[1])
    else:
        Pu = _to_numpy(0.5 * dm_fin)
        Pd = _to_numpy(0.5 * dm_fin)
    # MO energies and occupations
    eps_u = eps_d = occ_u = occ_d = None
    try:
        me = mf2.mo_energy
        mo = mf2.mo_occ
        if isinstance(me, (list, tuple)) or (hasattr(me, 'ndim') and getattr(me, 'ndim', 0) == 2):
            eps_u, eps_d = _to_numpy(me[0]), _to_numpy(me[1])
            occ_u, occ_d = _to_numpy(mo[0]), _to_numpy(mo[1])
        else:
            eps_u = eps_d = _to_numpy(me)
            occ_u = occ_d = _to_numpy(mo)
    except Exception:
        pass
    # AO->atom mapping
    try:
        sl = mol.aoslice_by_atom()
        nao = mol.nao
        ao_atom = np.empty((nao,), dtype=np.int32)
        for ia, (p0, p1) in enumerate(sl[:, 2:4]):
            ao_atom[p0:p1] = ia
    except Exception:
        ao_atom = None

    # Diagnostics
    # Wall times estimated by PySCF logger are not exposed; leave blank by default
    # Use last |ddm| from parsed logs if available
    try:
        from math import isnan as _isnan
        ddm_last = float(ddm_list[-1]) if 'ddm_list' in locals() and len(ddm_list) > 0 else float('nan')
    except Exception:
        ddm_last = float('nan')
    # HOMO-LUMO gaps
    def _gap(eps: np.ndarray, occ: np.ndarray) -> float:
        try:
            occ_mask = occ > 1e-6
            virt_mask = occ < 1e-6
            if not np.any(occ_mask) or not np.any(virt_mask):
                return float('nan')
            homo = np.max(eps[occ_mask])
            lumo = np.min(eps[virt_mask])
            return float(lumo - homo)
        except Exception:
            return float('nan')

    gap_u = _gap(eps_u, occ_u) if eps_u is not None and occ_u is not None else float('nan')
    gap_d = _gap(eps_d, occ_d) if eps_d is not None and occ_d is not None else float('nan')

    # Commutator norm ||F P S - S P F||_F using spin-summed
    try:
        if S is not None and Fu is not None and Fd is not None:
            Fsum = (np.asarray(Fu) + np.asarray(Fd)) * 0.5
            Psum = np.asarray(Pu) + np.asarray(Pd)
            Cmt = Fsum @ Psum @ S - S @ Psum @ Fsum
            commutator_norm = float(np.linalg.norm(Cmt))
        else:
            commutator_norm = float('nan')
    except Exception:
        commutator_norm = float('nan')

    # Pack and attach AO/SCF items
    arrays.update(dict(
        Z=mol.atom_charges().astype(np.int32),
        charge=np.array(int(mol.charge), dtype=np.int32),
        multiplicity=np.array(int(mol.spin + 1), dtype=np.int32),
        basis_ao=np.array(str(mol.basis), dtype='<U64'),
        basis_aux=np.array('auto' if use_df else '', dtype='<U16'),
        xc_tag=np.array('B3LYP', dtype='<U16'),
        grid_tag=np.array(f'level{int(scf_final_grid_level)}', dtype='<U16'),
        pyscf_version=np.array(__import__('pyscf').__version__, dtype='<U16'),
        packed_lt=np.array(1, dtype=np.int8),
        nao=np.array(int(mol.nao_nr()), dtype=np.int32),
    ))

    if S is not None:
        arrays['S_packed'] = _pack_lt(np.asarray(S))
    if Hc is not None:
        arrays['H_core_packed'] = _pack_lt(np.asarray(Hc))
    arrays['P_u_packed'] = _pack_lt(np.asarray(Pu))
    arrays['P_d_packed'] = _pack_lt(np.asarray(Pd))
    if Fu is not None:
        arrays['F_u_packed'] = _pack_lt(np.asarray(Fu))
    if Fd is not None:
        arrays['F_d_packed'] = _pack_lt(np.asarray(Fd))
    if eps_u is not None:
        arrays['eps_u'] = eps_u.astype(np.float32 if float32 else np.float64)
    if eps_d is not None:
        arrays['eps_d'] = eps_d.astype(np.float32 if float32 else np.float64)
    if occ_u is not None:
        arrays['occ_u'] = occ_u.astype(np.float32 if float32 else np.float64)
    if occ_d is not None:
        arrays['occ_d'] = occ_d.astype(np.float32 if float32 else np.float64)
    if ao_atom is not None:
        arrays['ao_atom'] = ao_atom

    # Diagnostics/scalars
    scf_cycles_final = int(final_ctr.get('n', 0))
    if scf_cycles_final <= 0:
        # Try captured final log
        try:
            _txt_f = _buf_f.getvalue()
            _cf = _cycles_from_log(_txt_f)
            if _cf > 0:
                scf_cycles_final = _cf
        except Exception:
            pass
    if scf_cycles_final <= 0:
        scf_cycles_final = _cycles_from_summary(mf2) or _cycles_guess(mf2)
    if scf_cycles_final <= 0 and getattr(mf2, 'converged', False):
        # Minimal informative fallback: mark at least 1 iteration when converged
        scf_cycles_final = 1
    # Restore mf2 stdout
    try:
        if _stdout2_old is not None:
            mf2.stdout = _stdout2_old
    except Exception:
        pass
    # Restore mf2 verbose
    try:
        if _vb2_old is not None:
            mf2.verbose = _vb2_old
    except Exception:
        pass
    scf_cycles_newton = int(newton_ctr.get('n', 0))
    if scf_cycles_newton <= 0:
        # Try captured Newton log if present
        try:
            if '_buf_n' in locals():
                _txt_n = _buf_n.getvalue()
                _cn = _cycles_from_log(_txt_n)
                if _cn > 0:
                    scf_cycles_newton = _cn
        except Exception:
            pass
    scf_cycles_total = int(scf_cycles_warm + scf_cycles_final + scf_cycles_newton)
    scf_iter_count = int(scf_cycles_total)
    scalars = dict(
        etot=float(e_tot),
        exc=float(exc),
        e_disp=float(e_disp),
        e_gcp=float(e_gcp),
        etot_minus_exc=float(etot_minus_exc),
        scf_cycles_warm=float(scf_cycles_warm),
        scf_cycles_final=float(scf_cycles_final),
        scf_cycles_newton=float(scf_cycles_newton),
        scf_cycles_total=float(scf_cycles_total),
        scf_iter_count=int(scf_iter_count),
        # last per-step density change magnitude (|ddm|) if available
        density_change_norm=float(ddm_last),
        gap=float(gap_u if mol.spin == 0 else min(gap_u, gap_d) if not np.isnan(gap_u) and not np.isnan(gap_d) else (gap_u if not np.isnan(gap_u) else gap_d)),
        gap_u=float(gap_u),
        gap_d=float(gap_d),
        commutator_norm=float(commutator_norm),
        convergence_flag=int(0),
    )
    return arrays, scalars


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build small MSR-ACC dataset (def2-SVP, B3LYP)")
    ap.add_argument("--src", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "msr-acc", "tae25"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "msracc_s100_def2svp"))
    ap.add_argument("--k", type=int, default=100, help="number of smallest molecules to select")
    ap.add_argument("--grid-level", type=int, default=3, help="PySCF grid level")
    ap.add_argument("--basis", default="def2-svp", help="basis set, e.g., def2-svp or def2-sv(p)")
    ap.add_argument("--max", type=int, default=None, help="stop after writing this many shards (or slice length with --offset)")
    ap.add_argument("--offset", type=int, default=0, help="start index in the global smallest-molecule list (for sharding across runs)")
    # SCF loop policy
    ap.add_argument("--scf-warm-cycles", type=int, default=8)
    ap.add_argument("--scf-warm-grid-level", type=int, default=1)
    ap.add_argument("--scf-level-shift", type=float, default=0.5)
    ap.add_argument("--scf-damp", type=float, default=0.3)
    ap.add_argument("--scf-ediis-warm", dest="scf_ediis_warm", action="store_true")
    ap.add_argument("--no-scf-ediis-warm", dest="scf_ediis_warm", action="store_false")
    ap.add_argument("--scf-diis-space", type=int, default=14)
    ap.add_argument("--scf-diis-start", type=int, default=4)
    ap.add_argument("--scf-smearing-mha", type=float, default=1.0)
    ap.add_argument("--scf-newton-fallback", dest="scf_newton_fallback", action="store_true")
    ap.add_argument("--no-scf-newton-fallback", dest="scf_newton_fallback", action="store_false")
    ap.set_defaults(scf_ediis_warm=True, scf_newton_fallback=True)
    ap.add_argument("--scf-max-cycle", type=int, default=128, help="final SCF max cycles (clean pass)")
    ap.add_argument("--scf-conv-tol", type=float, default=1e-7, help="SCF convergence tolerance (energy)")
    ap.add_argument("--scf-policy", default='default', choices=['default','stable','fast'], help='SCF preset: stable (more robust), fast (more aggressive)')
    ap.add_argument("--with-d3", action="store_true", help="[deprecated] include D3(BJ). Use --disp instead.")
    ap.add_argument("--disp", default="auto", choices=["auto","d4","d3","none"], help="dispersion model (default: auto → D4 if available else D3)")
    ap.add_argument("--with-gcp", default="auto", help="gCP correction method: auto (default for def2-svp/def2-sv(p)) or explicit like b3lyp/def2svp")
    ap.add_argument("--use-gpu4pyscf", action="store_true", help="accelerate SCF with gpu4pyscf if available")
    ap.add_argument("--df", action="store_true", help="use density fitting (RI) for faster SCF")
    ap.add_argument("--float32", action="store_true", help="store arrays in float32 to reduce IO and size")
    ap.add_argument("--workers", type=int, default=1, help="number of parallel worker processes (CPU only; set 1 with --use-gpu4pyscf)")
    ap.add_argument("--threads", type=int, default=1, help="BLAS/OpenMP threads per worker (set 1 to avoid oversubscription)")
    ap.add_argument("--scf-max-delta-e", type=float, default=None, help="reject/retry if any SCF cycle has |delta_E| above this Eh threshold (e.g., 1e-4)")
    ap.add_argument("--scf-large-step-after", type=int, default=128, help="enforce large-step rejection only for cycles >= this number")
    # Global registry integration
    ap.add_argument("--registry", default=None, help="path to global MSR-ACC registry CSV (polars)")
    ap.add_argument("--registry-autocreate", action="store_true", help="auto-create/merge registry if missing (scans --src)")
    ap.add_argument("--registry-update-every", type=int, default=1, help="write back registry after this many processed molecules")
    ap.add_argument("--reg-id-start", type=int, default=None, help="start id in registry (inclusive)")
    ap.add_argument("--reg-id-end", type=int, default=None, help="end id in registry (inclusive)")
    ap.add_argument("--retry-failed", action="store_true", help="retry molecules previously marked as failed in status cache")
    ap.add_argument("--overwrite-ok", action="store_true", help="rebuild molecules even if a successful status exists")
    ap.add_argument("--auto-recognize", dest="auto_recognize", action="store_true", help="auto-mark existing manifest entries as ok in status cache")
    ap.add_argument("--no-auto-recognize", dest="auto_recognize", action="store_false")
    ap.set_defaults(auto_recognize=True)
    args = ap.parse_args()

    src_root = args.src
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    status_dir = out_root / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)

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
        if getattr(args, 'scf_max_delta_e', None) is None:
            args.scf_max_delta_e = 1e-4
    elif args.scf_policy == 'fast':
        args.scf_warm_cycles = 12
        args.scf_warm_grid_level = 2
        args.scf_level_shift = 0.7
        args.scf_damp = 0.5
        args.scf_conv_tol = 5e-8
        args.scf_max_cycle = 150
        args.scf_diis_space = 10
        args.scf_diis_start = 6
        args.scf_max_delta_e = 5e-3
        args.scf_newton_fallback = True
    else:
        if getattr(args, 'scf_max_delta_e', None) is None:
            args.scf_max_delta_e = 1e-4

    # Load sequence either from registry or by scanning src
    metas_all: List[MolMeta]
    path2id: Dict[str, int] = {}
    if args.registry:
        reg_path = Path(args.registry)
        if (not reg_path.exists()) and args.registry_autocreate:
            if not _HAVE_PL:
                raise SystemExit('polars required for registry. Install polars or omit --registry.')
            # Build registry by scanning --src
            from datetime import datetime, timezone
            import json as _json
            import polars as pl  # type: ignore
            rows = []
            for f in sorted(Path(src_root).glob('*.json')):
                try:
                    d = _json.load(open(f))
                    rows.append(dict(
                        name=d.get('name') or f.stem,
                        natoms=len(d['symbols']),
                        path=str(f),
                        charge=int(round(float(d.get('molecular_charge', 0.0)))),
                        multiplicity=int(d.get('molecular_multiplicity', 1)),
                    ))
                except Exception:
                    continue
            if not rows:
                raise SystemExit(f'No JSON found under {src_root}')
            df = pl.DataFrame(rows).sort(['natoms', 'name']).with_row_index(name='id')
            df = df.with_columns([
                pl.lit('unknown').alias('status'),
                pl.lit(0).alias('retries'),
                pl.lit('').alias('shard'),
                pl.lit(str(out_root)).alias('out_dir'),
                pl.lit(None, dtype=pl.Int64).alias('scf_cycles'),
                pl.lit('unknown').alias('scf_status'),
                pl.lit('').alias('last_error'),
                pl.lit(args.basis).alias('basis'),
                pl.lit('b3lyp').alias('method'),
                pl.lit(datetime.now(timezone.utc).isoformat()).alias('updated_at'),
            ])
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            df.write_csv(reg_path)
            print(f'[registry] created {reg_path} with {df.height} entries')
        # If an id range is provided, prefer it over --offset/--max/--k
        if args.reg_id_start is not None or args.reg_id_end is not None:
            if args.offset or args.max is not None or args.k != 100:
                print('[registry] using --reg-id-start/--reg-id-end; ignoring --offset/--max/--k for selection')
            metas_all = load_sequence_from_registry(str(reg_path), k=None, offset=0,
                                                    id_start=args.reg_id_start, id_end=args.reg_id_end)
        else:
            metas_all = load_sequence_from_registry(str(reg_path), k=None, offset=0)
        # Build path->id lookup for logging
        try:
            if _HAVE_PL:
                import polars as pl  # type: ignore
                df_all = pl.read_csv(str(reg_path))
                # If id range supplied, restrict to it for mapping
                if args.reg_id_start is not None or args.reg_id_end is not None:
                    if 'id' not in df_all.columns:
                        df_all = df_all.with_row_index(name='id')
                    lo = args.reg_id_start if args.reg_id_start is not None else int(df_all.select(pl.col('id').min()).item())
                    hi = args.reg_id_end if args.reg_id_end is not None else int(df_all.select(pl.col('id').max()).item())
                    df_all = df_all.filter((pl.col('id') >= lo) & (pl.col('id') <= hi))
                path2id = {str(r['path']): int(r['id']) for r in df_all.select(['path','id']).iter_rows(named=True)}
        except Exception:
            path2id = {}
    else:
        metas_all = list_smallest_molecules(src_root, k=args.k)
    if args.offset < 0 or (args.offset and args.offset >= len(metas_all)):
        raise SystemExit(f"--offset {args.offset} out of range for {len(metas_all)} candidates")
    end = None if args.max is None else (args.offset + args.max)
    metas = metas_all[args.offset:end]
    manifest = []

    # Bootstrap status cache from existing manifest to avoid reprocessing
    if args.auto_recognize:
        man_path = out_root / 'manifest.json'
        if man_path.exists():
            try:
                existing = json.load(open(man_path))
                # map by meta.path for robust matching
                by_path = {row.get('meta',{}).get('path'): row for row in existing if isinstance(row, dict)}
                for idx, meta in enumerate(metas):
                    st_path = status_dir / f"{args.offset+idx:04d}_{meta.name}.json"
                    if st_path.exists():
                        continue
                    rec = by_path.get(meta.path)
                    if rec:
                        shard = rec.get('shard')
                        if shard and (out_root / shard).exists():
                            try:
                                json.dump({'status':'ok','record':rec}, open(st_path,'w'))
                                print(f"[auto-ok] {meta.name} (from manifest)")
                            except Exception:
                                pass
            except Exception as _e:
                print(f"[auto-ok] skipped bootstrap due to error: {_e}")

    # Worker function for parallel build
    def _build_one(idx_meta):
        import os as _os
        _idx, _meta = idx_meta
        _global_idx = args.offset + _idx
        _status_path = status_dir / f"{_global_idx:04d}_{_meta.name}.json"
        # configure threads per worker
        _os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
        _os.environ.setdefault('OPENBLAS_NUM_THREADS', str(args.threads))
        _os.environ.setdefault('MKL_NUM_THREADS', str(args.threads))
        _os.environ.setdefault('NUMEXPR_NUM_THREADS', str(args.threads))
        # Check status cache to skip work if requested
        if _status_path.exists() and not args.overwrite_ok:
            try:
                import json as _json
                st = _json.load(open(_status_path))
                if st.get('status') == 'ok' and not args.overwrite_ok:
                    rec = st.get('record')
                    shard = rec.get('shard') if rec else None
                    if shard and (out_root / shard).exists():
                        rid = path2id.get(_meta.path)
                        tag = f"id={rid}" if rid is not None else f"idx={_global_idx:04d}"
                        print(f"[skip-ok] {tag} {_meta.name} (cached)")
                        return rec
                if st.get('status') == 'failed' and not args.retry_failed:
                    rid = path2id.get(_meta.path)
                    tag = f"id={rid}" if rid is not None else f"idx={_global_idx:04d}"
                    print(f"[skip-failed] {tag} {_meta.name} (cached failure)")
                    return None
            except Exception:
                pass
        try:
            with open(_meta.path) as fh:
                d = json.load(fh)
            mol = build_pyscf_mol(d, basis=args.basis)
            # resolve gCP method
            gcp_method = None
            if args.with_gcp:
                if args.with_gcp.lower() == 'auto':
                    b = args.basis.lower()
                    if 'def2-sv(p)' in b or 'def2sv(p)' in b:
                        gcp_method = 'b3lyp/def2sv(p)'
                    elif 'def2-svp' in b or 'def2svp' in b:
                        gcp_method = 'b3lyp/def2svp'
                    elif 'def2-tzvp' in b or 'def2tzvp' in b:
                        gcp_method = 'b3lyp/def2-tzvp'
                    else:
                        gcp_method = None
                else:
                    gcp_method = args.with_gcp
            arrays, scalars = compute_features(
                mol,
                with_d3=args.with_d3,
                with_gcp=gcp_method,
                use_gpu4pyscf=args.use_gpu4pyscf,
                disp_kind=args.disp,
                use_df=args.df,
                float32=args.float32,
                scf_warm_cycles=args.scf_warm_cycles,
                scf_warm_grid_level=args.scf_warm_grid_level,
                scf_level_shift=args.scf_level_shift,
                scf_damp=args.scf_damp,
                scf_ediis_warm=args.scf_ediis_warm,
                scf_diis_space=args.scf_diis_space,
                scf_diis_start=args.scf_diis_start,
                scf_smearing_mha=args.scf_smearing_mha,
                scf_newton_fallback=args.scf_newton_fallback,
                scf_final_grid_level=args.grid_level,
                scf_max_cycle=args.scf_max_cycle,
                scf_conv_tol=args.scf_conv_tol,
                scf_max_delta_e=args.scf_max_delta_e,
                scf_large_step_after=args.scf_large_step_after,
            )
            shard_name = f"{_global_idx:04d}_{_meta.name}.npz"
            np.savez_compressed(out_root / shard_name, **arrays)
            rec = dict(shard=shard_name, meta=asdict(_meta), scalars=scalars)
            try:
                import json as _json
                _json.dump({'status':'ok','record':rec}, open(_status_path,'w'))
            except Exception:
                pass
            return rec
        except Exception as e:
            # Print concise error without traceback noise
            print(f"[skip] {_meta.name} ({_meta.path}): {e}")
            try:
                import json as _json
                # Increment retry counter if present
                retries = 0
                try:
                    if _status_path.exists():
                        old = _json.load(open(_status_path))
                        retries = int(old.get('retries', 0)) + 1
                except Exception:
                    retries = 1
                _msg = str(e).lower()
                if 'large step' in _msg or 'large_step' in _msg:
                    reason = 'large_step'
                elif ('converge' in _msg or 'scf' in _msg):
                    reason = 'non_converged'
                else:
                    reason = 'error'
                _json.dump({'status':'failed','error':str(e), 'retries': retries, 'reason': reason}, open(_status_path,'w'))
            except Exception:
                pass
            # Emit a clear fail line with registry id tag and A/E/C
            rid = path2id.get(_meta.path)
            tag = f"id={rid}" if rid is not None else f"idx={_global_idx:04d}"
            print(f"[fail] {tag} {_meta.name}: A={_meta.natoms} E=nan C=0")
            # Registry updates are synchronized at the end from status cache
            return None

    if args.use_gpu4pyscf and args.workers > 1:
        print('[warn] gpu4pyscf with workers>1 is not recommended; forcing workers=1')
        args.workers = 1

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_build_one, (i, m)) for i, m in enumerate(metas)]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res is None:
                    continue
                manifest.append(res)
                arrays_info = np.load(out_root / res['shard'])
                G = arrays_info['coords'].shape[0]
                A = arrays_info['atoms'].shape[0]
                cyc = res.get('scalars', {}).get('scf_cycles_total')
                cyc_s = f" C={int(cyc)}" if isinstance(cyc, (int, float)) and int(cyc) > 0 else " C=?"
                rid = path2id.get(res['meta'].get('path',''))
                tag = f"id={rid}" if rid is not None else f"{len(manifest):3d}/{len(metas)}"
                print(f"[ok] {tag} {res['meta']['name']}: G={G} A={A} E={res['scalars']['etot']:.6f}{cyc_s}")
                if args.max is not None and len(manifest) >= args.max:
                    break
    else:
        for idx, meta in enumerate(metas):
            res = _build_one((idx, meta))
            if res is None:
                continue
            manifest.append(res)
            arrays_info = np.load(out_root / res['shard'])
            G = arrays_info['coords'].shape[0]
            A = arrays_info['atoms'].shape[0]
            cyc = res.get('scalars', {}).get('scf_cycles_total')
            cyc_s = f" C={int(cyc)}" if isinstance(cyc, (int, float)) and int(cyc) > 0 else " C=?"
            rid = path2id.get(res['meta'].get('path',''))
            tag = f"id={rid}" if rid is not None else f"{len(manifest):3d}/{len(metas)}"
            print(f"[ok] {tag} {res['meta']['name']}: G={G} A={A} E={res['scalars']['etot']:.6f}{cyc_s}")
            if args.max is not None and len(manifest) >= args.max:
                break

    with open(out_root / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Wrote {len(manifest)} shards to {out_root}")

    # Emit sorted molecule list with status
    sorted_csv = out_root / "molecules_sorted.csv"
    ok_count = 0
    failed_count = 0
    missing_count = 0
    with open(sorted_csv, 'w') as fh:
        fh.write('index,name,natoms,path,status,retries,shard,scf_cycles,scf_status\n')
        for i, meta in enumerate(metas, start=args.offset):
            st_path = status_dir / f"{i:04d}_{meta.name}.json"
            status = 'missing'
            shard = ''
            scf_cycles_val = ''
            scf_status_val = 'unknown'
            if st_path.exists():
                try:
                    st = json.load(open(st_path))
                    status = st.get('status','unknown')
                    if status == 'ok':
                        shard = st.get('record',{}).get('shard','')
                        scf_cycles_val = str(st.get('record',{}).get('scalars',{}).get('scf_cycles_total',''))
                        scf_status_val = 'converged'
                    elif status == 'failed':
                        scf_status_val = st.get('reason','error') or 'failed'
                except Exception:
                    status = 'unknown'
            retries_val = ''
            st_path2 = status_dir / f"{i:04d}_{meta.name}.json"
            if st_path2.exists():
                try:
                    st2 = json.load(open(st_path2))
                    if st2.get('status') == 'failed':
                        retries_val = str(st2.get('retries', 0))
                except Exception:
                    retries_val = ''
            fh.write(f"{i},{meta.name},{meta.natoms},{meta.path},{status},{retries_val},{shard},{scf_cycles_val},{scf_status_val}\n")
            if status == 'ok':
                ok_count += 1
            elif status == 'failed':
                failed_count += 1
            else:
                missing_count += 1
    print(f"Wrote sorted molecule list to {sorted_csv}")
    print(f"Status summary: ok={ok_count} failed={failed_count} missing={missing_count}")

    # Write a manifest of failed molecules for downstream inspection
    failed_manifest = []
    for i, meta in enumerate(metas, start=args.offset):
        st_path = status_dir / f"{i:04d}_{meta.name}.json"
        if not st_path.exists():
            continue
        try:
            st = json.load(open(st_path))
        except Exception:
            continue
        if st.get('status') == 'failed':
            failed_manifest.append({
                'index': i,
                'meta': asdict(meta),
                'status': 'failed',
                'retries': int(st.get('retries', 0)),
                'reason': st.get('reason','error'),
                'error': st.get('error',''),
            })
    (out_root / 'manifest_failed.json').write_text(json.dumps(failed_manifest, indent=2))
    print(f"Wrote {len(failed_manifest)} failed entries to {out_root/'manifest_failed.json'}")

    # Sync registry from status cache
    if args.registry and _HAVE_PL:
        try:
            import polars as pl  # type: ignore
            df = pl.read_csv(args.registry)
            # Build a map from path -> status info
            updates = {}
            for i, m in enumerate(metas, start=args.offset):
                st_path = status_dir / f"{i:04d}_{m.name}.json"
                if not st_path.exists():
                    continue
                try:
                    st = json.load(open(st_path))
                except Exception:
                    continue
                if st.get('status') == 'ok':
                    rec = st.get('record', {})
                    scal = rec.get('scalars', {})
                    updates[m.path] = dict(status='ok', shard=rec.get('shard',''), out_dir=str(out_root), scf_cycles=int(scal.get('scf_cycles_total', 0)), scf_status='converged', last_error='', etot=scal.get('etot', None))
                elif st.get('status') == 'failed':
                    updates[m.path] = dict(status='failed', shard='', out_dir=str(out_root), scf_cycles=None, scf_status=st.get('reason','failed'), last_error=st.get('error',''), etot=None)
            if updates:
                # Vectorized update using when/otherwise masks
                for path, u in updates.items():
                    mask = (df['path'] == path)
                    if not mask.any():
                        continue
                    df = df.with_columns([
                        pl.when(mask).then(pl.lit(u['status'])).otherwise(pl.col('status')).alias('status'),
                        pl.when(mask).then(pl.lit(u['shard'])).otherwise(pl.col('shard')).alias('shard'),
                        pl.when(mask).then(pl.lit(u['out_dir'])).otherwise(pl.col('out_dir')).alias('out_dir'),
                        pl.when(mask).then(pl.lit(u['scf_cycles'])).otherwise(pl.col('scf_cycles')).alias('scf_cycles'),
                        pl.when(mask).then(pl.lit(u['scf_status'])).otherwise(pl.col('scf_status')).alias('scf_status'),
                        pl.when(mask).then(pl.lit(u['last_error'])).otherwise(pl.col('last_error')).alias('last_error'),
                    ])
                    # Optional etot column
                    if 'etot' in df.columns:
                        df = df.with_columns(pl.when(mask).then(pl.lit(u['etot'])).otherwise(pl.col('etot')).alias('etot'))
                df.write_csv(args.registry)
                print(f"[registry] synchronized {len(updates)} entries to {args.registry}")
        except Exception as e:
            print(f"[registry] sync skipped due to error: {e}")


if __name__ == "__main__":
    main()
