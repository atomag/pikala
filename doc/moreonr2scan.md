Below is a **refined, implementation‑level plan** to shrink the remaining bottlenecks for a **Skala XC** plugged into **r²SCAN/def2‑TZVP** SCF. It focuses on (2) **AO↔grid projection** and (3) **J‑build + eigensolve**, with concrete PySCF/JAX hooks, shapes, and tolerances that work for **meta‑GGA** (generalized KS).

---

## (2) AO ↔ Grid projection of $V_{xc}$

### 2.1 Atom/shell‑blocked assembly → BLAS‑3

**Goal:** assemble

$$
V^{\mu\nu}_{xc}=\sum_{g} w_g\,v_{xc}(r_g)\,\phi_\mu(r_g)\,\phi_\nu(r_g)
$$

as **batched rank‑k** updates using **per‑atom/per‑shell tiles** (cache‑friendly & GPU‑friendly).

**How:**

1. Build/prune the DFT grid once (`mf.grids`), keep **SG‑3/UltraFine** level by default. PySCF provides grid coords, weights, and masks/screening helpers. ([PySCF][1])

2. For meta‑GGA (r²SCAN), evaluate AO on grid with the **derivatives you need for ρ,∇ρ,τ** once; **for $V_{xc}$ assembly you only need AO values** (deriv=0). Use `numint.eval_ao`/`eval_rho` with masks to avoid zero regions. ([PySCF][2])

3. Partition the global AO index into per‑atom (or shell‑cluster) **local AO lists** and precompute, for each atom $A$, the list of grid points where those AOs are non‑negligible using PySCF’s `gen_grid.make_mask`/`make_screen_index` as a starting point. ([PySCF][1])

4. Assemble $V_{xc}$ by tiles:

```python
# coords, weights from mf.grids; vxc_g from your JAX Skala at those points
# For each atom/shell-block A:
G = grid_index_for_atom[A]                 # indices into coords
phi = numint.eval_ao(mol, coords[G], deriv=0,
                     shls_slice=shls_slice_for_A, non0tab=None)  # (|G|, n_A)
d = weights[G] * vxc_g[G]                  # (|G|,)
M = phi * jnp.sqrt(d)[:, None]             # fp32 OK here
V_block = (M.T @ M).astype(jnp.float64)    # accumulate in float64
scatter_add(V_xc, V_block, ao_rows[A], ao_cols[A])
```

* **Precision:** safe to do collocation in **fp32** and accumulate in **fp64**; verify energy deltas $<10^{-6}E_h$.
* **Complexity:** $\sum_A |G_A|\,n_A^2$ instead of $G n^2$.
* **Masks/screening:** skip tiles with $\max_{g\in G_A}|w_g v_{xc}(r_g)|<\tau$ and shell pairs with easy supremum bounds on $|\phi_\mu\phi_\nu|$.

**Why this works in PySCF:** you can reuse its grid/mask routines and **evaluate AO only for shells present in a tile** via `shls_slice` & screening. ([PySCF][2])

---

### 2.2 Cache/reconstruct AO values on grid

**Option A (cache):** store $\phi_\mu(r_g)$ per atom‑tile in **fp16/fp32** across SCF iterations; recompute only if grid or geometry changes.

**Option B (reconstruct):** keep radial splines + real solid harmonics and rebuild $\phi$ fast per tile; PySCF’s AO evaluators show you the interface & shapes. ([GitHub][3])

---

### 2.3 “RI‑V” fit of $v_{xc}$ to an auxiliary basis (big win)

**Idea:** fit the scalar field $v_{xc}(r)$ to an **auxiliary GTO basis** $\{B_P\}$ (the same DF/RI ecosystem you already use for $J$). Then assemble

$$
V^{\mu\nu}_{xc}=\sum_P b_P\,(\mu\nu|P),
$$

reusing **3‑center integrals** (precomputed once per geometry). ([PySCF][4])

**Aux basis for def2‑TZVP:** PySCF maps def2‑TZVP → **`def2-tzvp-jkfit`** (JK‑fit) / **`def2-tzvp-ri`** (Coulomb‑fit) automatically; you can also set it explicitly. ([PySCF][5])

**Algorithm:**

1. Build **aux‑mol**: `auxmol = pyscf.df.addons.make_auxmol(mol, auxbasis='def2-tzvp-jkfit')`. ([PySCF][5])
2. Collocate aux basis on grid: $B_{gP}=B_P(r_g)$ with `numint.eval_ao(auxmol, coords, deriv=0)`. ([PySCF][2])
3. Solve normal equations once per SCF iteration:

   $$
   (B^\top W B)\,b = B^\top W\,v \quad\text{with }W=\mathrm{diag}(w_g).
   $$

   Factor $G=B^\top W B = L L^\top$ **once per geometry** and reuse (if grid fixed).
4. Build $V_{xc}^{\mu\nu}=\sum_P b_P(\mu\nu|P)$ using **precomputed** 3‑center integrals from `df` (HDF5 `j3c`) or `df.incore`. ([PySCF][6])

**Benefits:** moves AO↔grid cost to **$O(G N_{\text{aux}} + N_{\text{aux}}^2)$** and a small **3c** contraction, aligning with your RI‑J pipeline.

---

### 2.4 Randomized grid compression (safe down to \~50–70%)

Use AO **row‐norm (leverage)** sampling:

$$
p_g \propto \|\Phi_{g:}\|_2^2\,w_g,\quad g\sim p,
$$

reweight $w_g$ by $1/p_g$, assemble on the subsample, and validate energy deltas. Start with 70% points; drop lower with monitoring. (Leverage proxies are cheap because you already have $\Phi$ tiles.)

---

## (3) $J$‑build + eigensolve

### 3.1 Turn on **RI‑J** (or CD‑J) explicitly for def2‑TZVP

In PySCF:

```python
from pyscf import gto, dft, scf
mol = gto.M(atom=xyz, basis='def2-tzvp')
mf  = dft.RKS(mol, xc='r2scan').density_fit(auxbasis='def2-tzvp-jkfit')
mf.grids.level = 4   # ~SG-3/UltraFine
e = mf.kernel()
```

* `density_fit(auxbasis=...)` switches J to DF and chooses an appropriate aux basis (def2‑TZVP → def2‑TZVP‑JKFIT/RI). ([PySCF][6])
* For meta‑GGA, PySCF runs **generalized KS** under the hood (correct xctype handling). ([PySCF][7])

**GPU path:** `mf = mf.to_gpu()` or construct GPU class; DF+DFT are GPU‑accelerated (including mGGA). ([PySCF][8], [GitHub][9])

---

### 3.2 Replace full diagonalization with **CheFSI** (or LOBPCG)

**CheFSI sketch (occupied subspace):**

1. Estimate spectral window $[a,b]$ of $F$ (mini‑Lanczos).
2. Build scaled $\tilde F = (2F-(b+a)S)/((b-a))$ (generalized to overlap $S$).
3. Apply degree‑$m$ **Chebyshev filter** $T_m(\tilde F)$ to a subspace $Y$.
4. Orthonormalize $Y$ (Cholesky QR), Rayleigh–Ritz to extract $C$, iterate.

This avoids dense $\mathrm{eigh}$ and runs as **batched GEMMs** (great on GPU). ([University of Minnesota CSE][10], [shaoxc.com][11])

**Practical settings (TZVP):** $m\in[8,12]$, refresh spectral bounds every few SCF steps; reuse $Y$ from the previous iteration for warm starts.

**Alternative:** LOBPCG/Davidson for the lowest $n_{\text{occ}}$ eigenpairs; similar BLAS‑3 profile.

---

### 3.3 Orbital‑space gradient descent (OGD) as a fallback

Update the MO coefficients with an **exponential map** without diagonalization:

$$
\Delta^{\text{hor}}_C = \big[(I-\Gamma)F C_{\text{occ}},\; -\Gamma F C_{\text{vir}}\big],\qquad
C' = C\,\exp\!\big(-\alpha\, C^\top \Delta^{\text{hor}}_C\big).
$$

Use Armijo/backtracking on $\alpha$, diagonal preconditioner from block diagonals of $F$. (All GEMMs; pairs nicely with DF/GPU.)

---

### 3.4 Mixed precision & reuse

* Do **J‑build** transforms and subspace GEMMs in **fp32/bf16**, keep **residual checks & Rayleigh–Ritz in fp64**, with iterative refinement. ([arXiv][12], [Wiley Online Library][13])
* **Reuse** the previous iteration’s subspace and only refresh 3‑center batches/blocks when $\|\Delta D\|$ passes a threshold.

---

## r²SCAN/TZVP specifics you must respect

* **xctype="MGGA":** `NumInt.eval_rho` expects AO values and **gradients** (and optionally Laplacian) to build $\rho,\nabla\rho,\tau$; PySCF documents the AO tensor layout and derivative order. Use this once to feed Skala; the $V_{xc}$ **assembly** only needs AO values. ([PySCF][2])

* **Grids & pruning:** Treutler–Ahlrichs radii & Lebedev angular rules are in PySCF; keep the same grid family between training and inference. ([PySCF][14])

* **Aux basis mapping:** def2‑TZVP has predefined **JKFIT/RI** sets in PySCF (`def2-tzvp-jkfit`, `def2-tzvp-ri`), with automatic fallbacks (ETG/AutoAux) if missing elements appear. Prefer explicit aux naming for reproducibility. ([PySCF][5])

---

## Drop‑in code patterns

### A) RI‑J + GPU + r²SCAN/def2‑TZVP

```python
from pyscf import gto, dft
mol = gto.M(atom=xyz, basis='def2-tzvp', charge=0, spin=0, unit='Bohr')
mf  = dft.RKS(mol, xc='r2scan').density_fit(auxbasis='def2-tzvp-jkfit')  # RI-J
mf.grids.level = 4   # ~SG-3/UltraFine
mf = mf.to_gpu()     # GPU acceleration (RI and DFT parts)
e  = mf.kernel()
```

(DF & DFT GPU hooks via `.to_gpu()` are supported; see GPU4PySCF docs.) ([PySCF][8])

### B) RI‑V fit for $V_{xc}$

```python
from pyscf.dft import numint
from pyscf import df
# 1) Aux basis and 3c integrals (once per geometry)
auxmol = df.addons.make_auxmol(mol, auxbasis='def2-tzvp-jkfit')
with df.DF(mol, auxbasis='def2-tzvp-jkfit') as mydf:
    j3c = mydf.get_3c_integrals()   # shape: (naux, nao*(nao+1)//2) or HDF5-backed
# 2) Collocate aux basis and fit
B = numint.eval_ao(auxmol, coords, deriv=0)        # (G, naux)
Wsqrt = np.sqrt(weights)                           # (G,)
rhs = (B.T * Wsqrt) @ (Wsqrt * vxc_grid)           # (naux,)
Gmat = (B.T * Wsqrt) @ (Wsqrt[:,None] * B)         # (naux,naux)
b = cho_solve(cho_factor(Gmat), rhs)               # coefficients
# 3) Assemble Vxc from 3c tensor
Vxc = rebuild_ao2_from_j3c(j3c, b, nao)           # symmetric AO matrix
```

(PySCF exposes DF/3c infrastructure and aux‑basis builders.) ([PySCF][6])

### C) CheFSI core (symmetric generalized eigenproblem)

```python
# Given F, S, subspace Y  (nao × nsub), estimate [a,b] and scale
Fa, Fb = spectral_bounds(F, S)     # tiny Lanczos
Ftil   = (2*F - (Fb+Fa)*S) / (Fb-Fa)
Yf     = chebyshev_filter(Ftil, S, Y, deg=10)   # m=~8–12
# Orthonormalize and Rayleigh–Ritz
Q      = cholesky_qr(Yf, S)        # S-orthonormal
FY     = Q.T @ F @ Q
w, U   = eigh(FY)
Cocc   = Q @ U[:, :nocc]
```

(Algorithmic details: Chebyshev filters for KS Hamiltonians.) ([University of Minnesota CSE][10])

---

## Validation & tolerances

* **Energy delta budget:** each engineering knob (screening, cache precision, RI‑V, sampling, mixed precision) must keep $|\Delta E|<10^{-6}\,E_h$ per SCF macro step; tighten for force work.
* **Forces:** if you enable RI‑V for $V_{xc}$, keep the fit tolerance tight and ensure consistent derivatives in your code path.
* **Profiling:** record per‑iteration time in **AO↔grid**, **RI‑J**, **eigensolve**, **XC**, and **other**. Flip switches one at a time.

---

### Quick checklist for **r²SCAN/def2‑TZVP**

* [ ] `density_fit(auxbasis='def2-tzvp-jkfit')` on the SCF object. ([PySCF][6])
* [ ] Use **SG‑3/UltraFine** grid level; keep same grid family train↔eval. ([PySCF][1])
* [ ] AO‑blocked $V_{xc}$ assembly with **fp32 collocation / fp64 accumulation**.
* [ ] Optional **RI‑V**: aux collocation + $B^TWB$ solve + 3c rebuild. ([PySCF][6])
* [ ] CheFSI/LOBPCG eigensolver (reuse subspace; mixed precision). ([University of Minnesota CSE][10])
* [ ] GPU4PySCF `.to_gpu()` for DF/DFT on GPU. ([PySCF][8])

---

**References and API pointers**

* **AO/grid & meta‑GGA density plumbing:** `pyscf.dft.numint.eval_ao`, `eval_rho` (AO tensor layout, derivative order), generalized KS for mGGA. ([PySCF][2])
* **Grids & pruning:** `pyscf.dft.gen_grid`, masks and screening utilities; Treutler–Ahlrichs radii, Lebedev grids. ([PySCF][1])
* **Density fitting / aux bases:** `df.df_jk.density_fit`, DF user guide, default aux mapping (def2‑TZVP → def2‑TZVP‑JKFIT/RI), ETG/AutoAux fallbacks. ([PySCF][6])
* **DF 3‑center integrals & storage:** `pyscf.df` modules (`incore`, `outcore`, HDF5 `j3c`). ([PySCF][6])
* **GPU path:** GPU4PySCF `.to_gpu()` for SCF/DFT/DF; doc & examples. ([PySCF][8], [GitHub][9])
* **CheFSI:** algorithm refs and usage in KS contexts. ([University of Minnesota CSE][10], [shaoxc.com][11])

If you want, I can turn **RI‑V** for $V_{xc}$ and **atom‑blocked $V_{xc}$ assembly** into drop‑in functions callable from your current PySCF+JAX Skala wrapper.

[1]: https://pyscf.org/pyscf_api_docs/pyscf.dft.html?utm_source=chatgpt.com "pyscf.dft package"
[2]: https://pyscf.org/_modules/pyscf/dft/numint.html?utm_source=chatgpt.com "pyscf.dft.numint"
[3]: https://github.com/pyscf/pyscf/blob/master/examples/dft/30-ao_value_on_grid.py?utm_source=chatgpt.com "pyscf/examples/dft/30-ao_value_on_grid.py at master"
[4]: https://pyscf.org/user/df.html?utm_source=chatgpt.com "Density fitting (DF)"
[5]: https://pyscf.org/_modules/pyscf/df/addons.html "pyscf.df.addons — PySCF"
[6]: https://pyscf.org/pyscf_api_docs/pyscf.df.html?utm_source=chatgpt.com "pyscf.df package"
[7]: https://pyscf.org/_sources/user/dft.rst.txt?utm_source=chatgpt.com "dft.rst.txt"
[8]: https://pyscf.org/user/gpu.html?utm_source=chatgpt.com "GPU Acceleration (GPU4PySCF)"
[9]: https://github.com/pyscf/gpu4pyscf?utm_source=chatgpt.com "pyscf/gpu4pyscf: A plugin to use Nvidia GPU ..."
[10]: https://www-users.cse.umn.edu/~saad/PDF/ys-2014-2.pdf?utm_source=chatgpt.com "[PDF] Chebyshev-filtered subspace iteration method free of sparse ..."
[11]: https://www.shaoxc.com/assets/pdf/publications/xu2019ab.pdf?utm_source=chatgpt.com "[PDF] Ab initio electronic structure calculations using a real-space ..."
[12]: https://arxiv.org/abs/2404.09452?utm_source=chatgpt.com "Enhancing GPU-acceleration in the Python-based Simulations of Chemistry Framework"
[13]: https://wires.onlinelibrary.wiley.com/doi/abs/10.1002/wcms.70008?utm_source=chatgpt.com "Enhancing GPU‐Acceleration in the Python‐Based ..."
[14]: https://pyscf.org/_modules/pyscf/dft/gen_grid.html?utm_source=chatgpt.com "Source code for pyscf.dft.gen_grid"
