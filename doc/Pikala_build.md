# Pikala Build: Deterministic SCF, Rich NPZs, and Baselines

This note documents the dataset builder upgrades for Skala-style XC pretraining. We target robust, reproducible shards with diagnostics, dispersion/gCP, and math-grounded invariants suitable for model training and downstream SCF fine-tuning.

## Overview of Changes

- Deterministic two-stage SCF with hybrid EDIIS→DIIS and an optional Newton fallback.
- Large-step guard: reject or re-run when |ΔE| exceeds a threshold (enforced after a minimum cycle count) to avoid diverging sequences.
- Dispersion and gCP: strict D4 (preferred) or D3(BJ) + gCP energy added to scalars.
- Rich NPZ schema: stable invariants, lean AO/SCF payloads, diagnostics, and a new baseline `E_xc0_total` (LDA-x, FP64).
- Concise logging and registry integration for tracking status and SCF cycles across the corpus.

## SCF Policy and Stability

We use a two-stage SCF:

1) Warm-up on a coarse grid (few cycles; level-shift and damping; EDIIS).
2) Final pass on the target grid (DIIS; clean convergence criteria).

Hybrid acceleration: EDIIS in warm-up, DIIS in final pass; optional Newton fallback near convergence. We add a large-step guard: if an SCF iteration in the final pass produces `|ΔE| > δ_max` after at least `N_enforce` cycles, we conservatively re-run (or fail with reason=large_step). Typical policies:

- stable: `δ_max = 1e-4 Eh`, `N_enforce ≥ 80`
- fast: `δ_max = 1e-3 Eh`, `N_enforce ≥ 80`

## Physical Invariants and Feature Math

Let ρ↑, ρ↓ be spin densities; g↑, g↓ their gradients; τ↑, τ↓ kinetic energy densities. We form stable, dimensionless invariants used by the model and stored in NPZ:

- Total density and spin-polarization

  \[
  \rho = \rho_\uparrow + \rho_\downarrow,\quad
  \zeta = \mathrm{clip}\Big(\tfrac{\rho_\uparrow - \rho_\downarrow}{\rho + \varepsilon},\, -1,1\Big).
  \]

- Reduced gradient (with Fermi constant \( C_F = 2 (3 \pi^2)^{1/3} \)):

  \[
  s 
  = \frac{\lVert \nabla \rho \rVert}{C_F\, \rho^{4/3}} 
  = \frac{\sqrt{\lVert g_\uparrow + g_\downarrow \rVert^2}}{2 (3 \pi^2)^{1/3}\, \rho^{4/3}},\quad s \le 10^3.
  \]

- Kinetic indicators (von Weizsäcker and UEG):

  \[
  \tau = \tau_\uparrow + \tau_\downarrow,\quad
  \tau_W = \frac{\lVert \nabla \rho \rVert^2}{8 \, \rho},\quad
  \tau_{\rm UEG} = \frac{3}{10} (3 \pi^2)^{2/3} \rho^{5/3},
  \]
  \[
  \alpha = \mathrm{clip}\Big(\tfrac{\tau - \tau_W}{\tau_{\rm UEG} + \varepsilon},\, 0,10^3\Big).
  \]

We also store: `g2 = |∇ρ|^2`, `lap` (Laplacian) when available.

## LDA Exchange Baseline (Stored)

We compute and store a robust FP64 baseline for Δ-learning:

\[
e_x^{\rm LDA}(\rho_\uparrow, \rho_\downarrow)
\;=\; -\tfrac{3}{4}\, (6/\pi)^{1/3}\,\big( \rho_\uparrow^{4/3} + \rho_\downarrow^{4/3} \big),\quad
E_{xc}^{(0)} = \int e_x^{\rm LDA} \, w(\mathbf r)\, d\mathbf r,
\]

stored as `E_xc0_total` in the NPZ (float64). This narrows the regression target in pretraining without changing gradients.

## Dispersion and gCP Energies

- D4 (preferred) or D3(BJ) dispersion energy is computed and stored as `E_d4`/`E_disp`.
- gCP energy computed from atom types and positions (`E_gcp`).
- Total scalars include `E_total`, `E_tot_minus_xc = E_total - E_xc + E_disp + E_gcp`, `E_xc_ref`.

## AO/SCF Lean Payload and Diagnostics

Optional lean matrices and metadata are included for SCF-based fine-tuning and diagnostics:

- Packed lower-triangular forms: `S_packed`, `H_core_packed`, `P_u_packed`, `P_d_packed`, `F_u_packed`, `F_d_packed`.
- MO energies/occupations: `eps_u/eps_d`, `occ_u/occ_d`; AO→atom map; NAO; basis tags; grid tags; PySCF version.
- SCF diagnostics: cycle counts (warm/final/Newton), estimated `gap`, last density change norm, commutator norm, convergence flags.

## Registry and Logging

We support a global Polars registry with (A then label) ordering and id ranges. The builder updates status fields and produces per-shard status JSON with concise lines:

```
[ok] id=1234 NAME: G=A_pts A=B_atoms E=... C=cycles
```

Failures are recorded with reasons (e.g., `large_step`).

