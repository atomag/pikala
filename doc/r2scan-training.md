# Skala on **r²SCAN/def2‑TZVP** Densities — Detailed Plan (with Equations)

## 0) Scope
You will **pretrain** Skala on **fixed r²SCAN/def2‑TZVP densities**, then **SCF‑fine‑tune**. The **network stays the same**; you mainly change **data + labels** (and a couple of stabilisers).

---

## 1) Replace B3LYP densities with r²SCAN/TZVP

For each system \(s\):
1. Run (U)KS **r²SCAN/def2‑TZVP** → orbitals \(\{\psi_{i\sigma}\}\), density \(\rho_\sigma(\mathbf r)\).
2. On your XC grid (e.g. SG‑3 / UltraFine ≈ **(99,590)**, pruned), compute **meta‑GGA features**:
   \[
   x(\mathbf r)=\Big[\rho_\uparrow,\rho_\downarrow,\|\nabla\rho_\uparrow\|^2,\|\nabla\rho_\downarrow\|^2,\tau_\uparrow,\tau_\downarrow,\|\nabla(\rho_\uparrow+\rho_\downarrow)\|^2\Big]_{\mathbf r}
   \]
3. Apply **log‑transform** channel‑wise: \( \tilde x = \log(x+\varepsilon) \), \(\varepsilon\sim10^{-8}\).

> Keep the same grid/pruning **at train and eval**; use float64.

---

## 2) Targets (labels) on r²SCAN densities

Let the KS energy split be
\[
E_{\text{tot}}[\rho] \;=\; T_s[\rho] + E_{ne}[\rho] + E_J[\rho] + E_{xc}[\rho] + E_{nn},
\]
with
\[
E_{ne}=\int v_{ne}(\mathbf r)\rho(\mathbf r)\,d\mathbf r,\quad
E_J=\tfrac12\iint \frac{\rho(\mathbf r)\rho(\mathbf r')}{\|\mathbf r-\mathbf r'\|}\,d\mathbf r\,d\mathbf r'.
\]

You have two standard label choices:

### (A) **Absolute** \(E_{xc}\) (Skala‑style)
For each system \(s\), on its **r²SCAN density** \(\rho^{(s)}\),
\[
E^{\text{target}}_{xc}(\rho^{(s)}) \;=\;
E^{\text{ref}}_{\text{tot}}(s)\;-\;\Big[T_s(\rho^{(s)})+E_{ne}(\rho^{(s)})+E_J(\rho^{(s)})+E_{nn}(s)\Big]
\;-\;E_{\text{disp}}^{\star}(s).
\]
- \(E^{\text{ref}}_{\text{tot}}\): high‑level reference (e.g., W1‑F12 / CCSD(T) / composite).
- **Dispersion policy**: set \(E_{\text{disp}}^{\star}\) = 0 **if you will add D3/D4 at inference**; otherwise **subtract** the same dispersion model here and do **not** add it later.

**Model** (paper‑faithful):
\[
E_{xc}^{\theta}[\rho]\;=\;-C_F \int\!\Big(\rho_\uparrow^{4/3}+\rho_\downarrow^{4/3}\Big)\, f_\theta[\rho](\mathbf r)\,d\mathbf r,\quad
C_F=\tfrac{3}{4}\Big(\tfrac{3}{\pi}\Big)^{1/3},
\]
with bounded enhancement \(f_\theta(\mathbf r)\in(0,2)\) (Lieb–Oxford‑friendly).

**Loss** (absolute):
\[
\mathcal L_E \;=\; \frac1{N}\sum_s \Big(E_{xc}^{\theta}[\rho^{(s)}]-E^{\text{target}}_{xc}(\rho^{(s)})\Big)^2.
\]

### (B) **Residual‑on‑r²SCAN** (often faster/safer initially)
\[
\Delta E^{\text{target}}_{xc}(\rho^{(s)}) \;=\; E^{\text{target}}_{xc}(\rho^{(s)}) \;-\; E^{\text{r}^2\text{SCAN}}_{xc}(\rho^{(s)}),
\]
train the network head to output \(\Delta E_{xc}\) (same architecture; just add back \(E^{\text{r}^2\text{SCAN}}_{xc}\) at compute time).
**Loss** (residual):
\[
\mathcal L_E \;=\; \frac1{N}\sum_s \Big(\Delta E^{\theta}_{xc}[\rho^{(s)}]-\Delta E^{\text{target}}_{xc}(\rho^{(s)})\Big)^2.
\]

> Prefer **relative energies** (atomisation/reactions) to cancel basis errors. For a reaction with stoichiometry \(\nu_k\) (products \(+\), reactants \(−\)):
\[
\Delta E^{\text{ref}} \;=\; \sum_k \nu_k\, E^{\text{ref}}_{\text{tot}}(k),\quad
\Delta E^{\theta}\approx \sum_k \nu_k\Big(E_{\neg xc}[\rho^{(k)}]+E^{\theta}_{xc}[\rho^{(k)}]\Big),
\]
where \(E_{\neg xc}=T_s+E_{ne}+E_J+E_{nn}\) evaluated on the **r²SCAN density** of species \(k\).

---

## 3) Optional stabilisers (helpful on r²SCAN base)

**Potential‑alignment tether (small):**
\[
\mathcal L_{v} \;=\; \lambda \sum_{\sigma\in\{\uparrow,\downarrow\}}\int w(\mathbf r)\,\Big(v^{\theta}_{xc,\sigma}(\mathbf r)-v^{\text{r}^2\text{SCAN}}_{xc,\sigma}(\mathbf r)\Big)^2\,d\mathbf r,\quad \lambda\in[10^{-4},10^{-3}],
\]
computed on the **fixed** r²SCAN density (Phase‑1 only). Keep \(\lambda\) tiny; this reduces early DIIS blow‑ups.

**Total loss:** \(\;\mathcal L=\mathcal L_E+\mathcal L_v+\text{(weight‑decay)}\).

---

## 4) Functional derivative (for SCF)

With
\[
E_{xc}^{\theta}=-C_F\!\int G(\mathbf r)\, f_\theta(\mathbf r)\, d\mathbf r,\quad
G(\mathbf r)=\rho_\uparrow^{4/3}+\rho_\downarrow^{4/3},
\]
the spin‑channel potential (calculus of variations) is
\[
v_{xc,\sigma}^{\theta}(\mathbf r)=
-C_F\Bigg[
\underbrace{\tfrac{4}{3}\rho_\sigma(\mathbf r)^{1/3} f_\theta(\mathbf r)}_{\text{direct term}}
+\; G(\mathbf r)\,\frac{\partial f_\theta}{\partial \rho_\sigma}
-\;\nabla\!\cdot\!\Big(G(\mathbf r)\,\frac{\partial f_\theta}{\partial (\nabla \rho_\sigma)}\Big)
+\;\frac{\partial f_\theta}{\partial \tau_\sigma}\,\frac{\delta \tau_\sigma}{\delta \rho_\sigma}
\Bigg],
\]
where the last terms come from chain‑rule via the **meta‑GGA features**; in practice you get \(v_{xc}\) by **autodiff** of \(E_{xc}^{\theta}\) w.r.t. \(\rho_\sigma\) on the grid. Use **float64**.

---

## 5) Non‑local block & head (unchanged)

- **Coarse points** at nuclei; cutoff \(r_{\max}\approx 5\,a_0\).
- **Basis:** real \(Y_{\ell m}\) up to \(\ell\le 3\) (\(\sum (2\ell+1)=16\) channels), **16 radial** functions with smooth envelope \(\phi_{\text{env}}(r)\to 0\) at \(r_{\max}\).
- **Downsample:** \(C^{c}_{A\ell nm}=\sum_g w_g\,h^{\text{pre}}_c(g)\,\phi_n(|\mathbf r_g-\mathbf R_A|)\,Y_{\ell m}(\widehat{\mathbf r_g-\mathbf R_A})\).
- **Per‑\(\ell\) radial mixing:** \( \tilde C^{c}_{A\ell n'm}=\sum_n W^{(\ell)}_{n'n}\,C^{c}_{A\ell nm}\).
- **Upsample:** \( g^c_A(\mathbf r_g)=\sum_{\ell nm}\tilde C^{c}_{A\ell nm}\,\phi_n(|\mathbf r_g-\mathbf R_A|)\,Y_{\ell m}(\widehat{\mathbf r_g-\mathbf R_A})\).
- **Soft partition:** \(h^{\text{nonloc}}_c(g)=\sum_A P_A(\mathbf r_g)\,g^c_A(\mathbf r_g)\).
- **Core damping:** \(h^{\text{nonloc}}\leftarrow e^{-\rho(\mathbf r)}\,h^{\text{nonloc}}\).
- **Head:** concat \([h^{\text{local}},h^{\text{nonloc}}]\) → MLP → **bounded** \(f_\theta(\mathbf r)=\dfrac{2}{1+\exp(-\alpha\,\text{raw})}\) (e.g. \(\alpha=0.5\)).

---

## 6) Phase‑1 (fixed‑density) training on r²SCAN/TZVP

- **Inputs:** cached \( \rho,\nabla\rho,\tau \) from r²SCAN/TZVP; **grids** and precomputed \(Y,\phi,P\).
- **Labels:** pick **(A) absolute** or **(B) residual**; use **reaction/atomisation** deltas if possible.
- **Augment grid:** randomise atom‑centred grids at same level (prevents grid overfitting).
- **Optimisation:** Adam (lr ~ \(10^{-3}\) → \(10^{-4}\)), weight decay \(10^{-6}\)–\(10^{-5}\).
- **Regularise:** small \(\mathcal L_v\) tether to \(v_{xc}^{\text{r}^2\text{SCAN}}\) (optional).

---

## 7) Phase‑2 SCF fine‑tuning (no backprop through SCF)

1. Warm‑start SCF from r²SCAN solution; grid ramp **(75,302) → (99,590)**; final checks at **(175,974)**.
2. For each batch item \(s\), run SCF with current \(E_{xc}^{\theta}\) to convergence; compute target (e.g., \(\Delta E\) of a reaction).
3. **Do not** differentiate through SCF: treat converged \(\rho^{(s)}_{\text{SCF}}\) as constant, and update \(\theta\) by differentiating \(\mathcal L_E\) at that density.
4. Monitor density metrics (e.g., dipoles); **early‑stop** when energy improves without density degradation.

---

## 8) r²SCAN‑specific knobs

- **Keep** log‑features and **core damping**; r²SCAN cores are tighter.
- **Non‑local cutoff/basis** unchanged (\(\ell\le 3\), \(n_{\text{rad}}=16\), \(r_{\max}\approx 5\,a_0\)).
- **Dispersion convention:** pick once; stay consistent train↔eval.
- **Basis effects (TZVP):** prefer **relative** labels; if you must change basis at inference, do a short calibration fine‑tune.

---

## 9) Optional hybrid path (faster convergence)
Start **residual‑on‑r²SCAN**, then introduce a small **gate** \(\alpha[\rho]\in[0,1]\):
\[
E_{xc} \;=\; (1-\alpha)\,E^{\text{r}^2\text{SCAN}}_{xc} \;+\; \alpha\,E^{\theta}_{xc,\text{abs}},
\]
warm‑up with \(\alpha\le 0.3\), add smoothness penalty on \(\alpha\), then anneal the cap.

---

## 10) Minimal checklist
- Swap in **r²SCAN/TZVP densities** and recompute features.
- Build **absolute/residual** labels per equations above; freeze dispersion policy.
- Add tiny **\(v_{xc}\)‑tether** during Phase‑1 if needed.
- Phase‑2: **outer‑loop** SCF fine‑tune; float64; stable grid ramp.


Below is a compact, **actionable** plan focused on **what training can fix next** when Skala doesn’t speed things up over r²SCAN because SCF still dominates.

---

## Where time still goes (meta‑GGA regime)

For non‑hybrids, the XC kernel isn’t the bottleneck. The remaining big costs are:

1. **SCF iteration count** (mixing failures, oscillations, restarts).
2. **AO↔grid projection** of $v_{xc}(r)$ each iteration.
3. **Hartree (J) build** + **eigensolve** (Fock diagonalization) — these are code/algorithmic, not fixable by the XC network itself.

**Training** can most directly attack **(1)**, and partially reduce **(2)** by enabling **coarser grids** without accuracy loss.

---

## Training interventions that **reduce SCF work**

### 1) Penalize “stiff” XC responses (make the fixed‑point more contractive)

Large $\|\,\delta v_{xc}/\delta\rho\,\|$ ⇒ poor mixing and many SCF steps. Add a **Jacobian‑norm penalty** on the XC map **at sampled densities**:

$$
\mathcal{L}_{\text{Jac}} \;=\; \lambda_{\text{Jac}} \;\mathbb{E}_{(\rho,\delta\rho)}
\frac{\big\|\;\underbrace{J_\theta[\rho]}_{\displaystyle \frac{\partial v_{xc}}{\partial \rho}}\,\delta\rho\;\big\|_2^2}
{\|\delta\rho\|_2^2}
\approx \lambda_{\text{Jac}}\,\|J_\theta[\rho]\|_2^2.
$$

**Cheap estimator (power iteration, no SCF backprop):**

```python
# ρ: fixed training density on the grid (stop_gradient)
def Jv(params, rho, dv):  # directional derivative Jθ[ρ]·dv
    vxc = vxc_grid(params, rho)                           # forward
    return jax.jvp(lambda r: vxc_grid(params, r), (rho,), (dv,))[1]

# One-step power iteration to estimate ||J||:
dv = random_unit_vector_like(rho)                         # sample δρ
for _ in range(K):                                        # K=1..3
    dv = Jv(params, rho, dv)
    dv = dv / (jnp.linalg.norm(dv) + 1e-12)
jac_pen = (jnp.linalg.norm(Jv(params, rho, dv))**2)
```

Use a small $\lambda_{\text{Jac}}$ (e.g. $10^{-4}$–$10^{-3}$). This **directly lowers spectral radius** of the KS map’s XC part ⇒ fewer mixing iterations.

---

### 2) One‑step SCF residual loss (no backprop through SCF)

Teach the functional to **reduce the post‑update residual** from realistic starting densities.

Define the density update operator $\mathcal{F}_\theta$ as **one SCF micro‑step** (build $v_{xc}$, form Fock, diagonalize, light mixing; treat its output as **stop‑gradient**):

$$
\mathcal{R}_\theta(\rho) \;=\; \mathcal{F}_\theta(\rho)\;-\;\rho,
\qquad
\mathcal{L}_{\text{res}} \;=\; \mathbb{E}_\rho \big[ \|\mathcal{R}_\theta(\rho)\|_2^2 \big].
$$

Implementation sketch:

```python
def scf_one_step_stopgrad(params, rho0):
    rho1 = scf_micro_step(params, rho0)   # forward-only; stop_gradient inside
    return jax.lax.stop_gradient(rho1)

residual = scf_one_step_stopgrad(params, rho0) - rho0
L_res = jnp.vdot(residual, residual)
```

This **optimizes for “faster convergence” directly** (fewer DIIS cycles) without differentiating through SCF.

---

### 3) Coarse‑grid robustness via **grid‑augmentation** + **grid‑sensitivity penalty**

Make $E_{xc}$ and $v_{xc}$ **insensitive to grid thinning**, enabling smaller grids at run time.

**Augment:** train on random pruned grids of the *same level* + **thinned** variants.
**Penalty:**

$$
\mathcal{L}_{\text{grid}} \;=\; \mu_E\,\big| E_{xc}^{(G)}-E_{xc}^{(\tilde G)}\big|
\;+\;
\mu_V\,\| v_{xc}^{(G)} - \Pi_{\tilde G\leftarrow G}\,v_{xc}^{(\tilde G)} \|_2,
$$

where $\Pi$ interpolates between grids. Small $\mu_E,\mu_V$ (e.g. $10^{-3}$).
**Outcome:** drop from (99,590)→(75,302) during most SCF iterations, tighten only at the end ⇒ **fewer total flops**.

---

### 4) Better initial guesses (learned warm‑starts)

A good $\rho^{(0)}$ can cut iterations by 2–5×.

* **Density predictor** $g_\phi(Z,R) \to \rho^{(0)}$ trained to approximate **Skala‑SCF densities** (L2 loss on grid).
* Or **Δ‑density predictor** on top of r²SCAN: $\Delta\rho = g_\phi(Z,R) $, $\rho^{(0)} = \rho^{\text{r²SCAN}} + \Delta\rho$ (bounded).
* **Schedule:** use predictor for first 3–5 iterations, then switch to standard SCF.

This is “solved in training” and **directly reduces SCF work**.

---

### 5) Learn a **mixing preconditioner**

DIIS/Anderson solve $\rho_{k+1} = \rho_k - P\,r_k$ with residual $r$.
Train a **diagonal (or block‑diagonal) preconditioner** $P_\psi(\text{cheap descriptors})$ to minimize next‑step residual:

$$
\min_\psi\;\mathbb{E}\,\big\|\rho_k - P_\psi(\cdot)\,r_k - \rho^\star\big\|_2^2
\;\approx\;
\mathbb{E}\,\|\,r_{k+1}\,\|_2^2.
$$

Descriptors: local $\rho,\ |\nabla\rho|,\ \tau$, atom ID, shell radii.
Enforce **positivity** and **upper bound** on $P$ to keep stability.

---

## Training objective (roll‑up)

$$
\mathcal{L}\;=\;
\underbrace{\mathcal{L}_E}_{\text{energy (abs/residual)}}\;+\;
\underbrace{\lambda_{\text{Jac}}\mathcal{L}_{\text{Jac}}}_{\text{XC smoothness}}\;+\;
\underbrace{\lambda_{\text{res}}\mathcal{L}_{\text{res}}}_{\text{1‑step SCF}}\;+\;
\underbrace{\mathcal{L}_{\text{grid}}}_{\text{grid robustness}}\;+\;
\text{(weight decay)}.
$$

* Start with $\mathcal{L}_E + \mathcal{L}_{\text{grid}}$.
* Add $\mathcal{L}_{\text{Jac}}$ small (stability).
* Introduce $\mathcal{L}_{\text{res}}$ late, 1–3 micro‑steps per batch, **no SCF backprop**.

---

## What this buys you (practical wins)

* **Fewer SCF iterations** (dominant training‑addressable bottleneck).
* **Coarser grids for most iterations** (cheap), tighten only at the end.
* **Fewer DIIS restarts** via smoother $v_{xc}$ and preconditioning.
* **Better warm starts** across geometries/MD frames.

---

## What training cannot fix (but matters)

* **Fock eigensolve $O(N^3)$** and **Hartree build** — switch to GPU CheFSI/LOBPCG, density‑fitting/FMM, or orbital‑gradient descent to reduce wall‑clock.
* **AO↔grid projection** — adopt collocation/factorized AO products or cache basis on grid.

These are **engine** changes; training primarily reduces **how often** you pay for them.

---

## Minimal JAX snippets (plug‑ins)

**Jacobian penalty (directional):**

```python
def vxc_grid(params, rho):  # returns v_xc(r) on grid
    return jax.grad(lambda r: E_xc(params, r))(rho)  # or direct v_xc head

def jac_penalty(params, rho, key, iters=2):
    dv = jax.random.normal(key, rho.shape)
    dv = dv / (jnp.linalg.norm(dv) + 1e-12)
    for _ in range(iters):
        dv = jax.jvp(lambda r: vxc_grid(params, r), (rho,), (dv,))[1]
        dv = dv / (jnp.linalg.norm(dv) + 1e-12)
    Jdv = jax.jvp(lambda r: vxc_grid(params, r), (rho,), (dv,))[1]
    return jnp.vdot(Jdv, Jdv)  # ≈ ||J||^2
```

**One‑step SCF residual (stop‑grad):**

```python
def one_step_residual_loss(params, rho0, scf_micro_step):
    rho1 = jax.lax.stop_gradient(scf_micro_step(params, rho0))
    res  = rho1 - rho0
    return jnp.vdot(res, res)
```

**Grid robustness (two grids):**

```python
def grid_robust_loss(params, rho, grid_G, grid_Gt):
    Ex_G  = E_xc(params, rho, grid_G)
    Ex_Gt = E_xc(params, rho, grid_Gt)
    vx_G  = vxc_grid(params, rho, grid_G)
    vx_Gt = upsample_between_grids(vxc_grid(params, rho, grid_Gt), grid_Gt, grid_G)
    return jnp.abs(Ex_G-Ex_Gt) + 1e-3 * jnp.linalg.norm(vx_G - vx_Gt)
```

---

### TL;DR

To get **real speed‑ups** with Skala in the **meta‑GGA** regime, use training to **cut SCF iterations** and **enable coarser grids**:

* Penalize $\|\,\delta v_{xc}/\delta\rho\,\|$ (smoother, more contractive XC).
* Minimize **one‑step SCF residual** (backprop‑free).
* Enforce **grid robustness** so you can run coarse→tight grids.
* Add **learned warm starts** and **mixing preconditioners**.

These changes are orthogonal to the architecture and give the biggest wall‑clock wins you can get **from training**.
