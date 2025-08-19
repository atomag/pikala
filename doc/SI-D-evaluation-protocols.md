# SI-D. Evaluation Protocols

This page outlines the evaluation sets, baseline configurations, and the exact SCF procedures and fallbacks used.

## D.1 Evaluation sets

- Reaction energies: W4-17 (atomization energies) and GMTKN55 (five categories). For ablations (Secs. 3.1–3.2), use Diet‑GMTKN55 (100 reactions). Include MSR‑ACC/TAE25 holdout.
- Dipole moments: Follow the recommended protocol with aug‑pc‑3; exclude CH₂ which was irreproducible for some baselines.
- Geometry optimization: LMGB35, HMGB11, CCse21 datasets for bond lengths and angles.

## D.2 Baselines

- (Meta-)GGAs: revPBE‑D3(BJ), B97M‑V, r²SCAN‑D3(BJ).
- Hybrids (range‑separated included): B3LYP‑D3(BJ), M06‑2X‑D3(0), ωB97X‑V, ωB97M‑V.

## D.3 SCF retry protocol (exact settings)

- Engine: PySCF with appropriate Coulomb fitting bases; initial guess MINAO; Treutler grid level 3.
- Convergence tolerances (reaction energies, dipoles): energy change < $5\cdot10^{-6}\,E_h$; gradient norm < $10^{-3}\,E_h$; max 60 steps.
- Retry sequence if unconverged in 60 steps:
  1. DIIS with window size 8; no damping or level shift.
  2. Damping = 0.5; DIIS start cycle = 7.
  3. Level shift increments 0.1, 0.3, 0.5 if any step in the previous attempt had HOMO–LUMO gap < 0.1 $E_h$ (both spins). If all steps had gaps ≥ 0.1 $E_h$, do not escalate level shift.
  4. Second‑order (Newton) solver in PySCF.
- If all fail within 60 steps or a non‑Aufbau high‑energy state is found, mark as unconverged and use the OGD fallback (Sec. D.4).
- Geometry optimization: same logic for initial geometry but with stricter tolerances (Sec. D.5), then keep the successful SCF method fixed during optimization.
- Reporting: Table 4 in the paper lists frequencies of each retry stage across 2734 structures (W4‑17, GMTKN55, dipoles).

Retry protocol utilization (Table 4)

| | First SCF | Damp+DIIS | Lev. shift 0.1 | Lev. shift 0.3 | Lev. shift 0.5 | Newton | Manual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| revPBE | 99.93% | 0.04% | 0.00% | 0.00% | 0.00% | 0.03% | 0.00% |
| r²SCAN | 99.93% | 0.00% | 0.04% | 0.00% | 0.00% | 0.03% | 0.00% |
| B97M-V | 99.89% | 0.07% | 0.00% | 0.00% | 0.00% | 0.00% | 0.04% |
| B3LYP | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| M06-2X | 99.89% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.11% |
| ωB97X-V | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| ωB97M-V | 99.93% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.07% |
| Skala | 98.83% | 0.15% | 0.51% | 0.18% | 0.00% | 0.29% | 0.04% |

## D.4 SCF with orbital gradient descent (OGD) fallback

- Basis choices: reaction energies use def2‑QZVP (or ma‑def2‑QZVP for hard anions); dipoles use aug‑pc‑4; geometries use def2‑TZVP; D3 with B3LYP parameters via simple‑dftd3.
- Notation: Spin‑agnostic for brevity. Partition orbitals as $C = [C_{\text{occ}}, C_{\text{vir}}]$; density $\Gamma = C_{\text{occ}} C_{\text{occ}}^T$.
- Fock matrix as gradient: $F := \tfrac{d E_{\text{tot}}}{d \Gamma}$.
- Riemannian (Grassmannian) horizontal lift of gradient to orbital space:

$$
\Delta^{\text{hor}} = [\,(I - \Gamma) F C_{\text{occ}},\; -\Gamma F C_{\text{vir}}\,]. \quad (32)
$$

- Update via exponential map with step size $\alpha$:

$$
C' \leftarrow C\, \exp\big(-\alpha\, C^T \Delta^{\text{hor}}\big).
$$

- Armijo rule for line search (with $c_1=0.1$):

$$
E_{\text{tot}}(C') - E_{\text{tot}}(C) \le - c_1\, \alpha\, \|\Delta^{\text{hor}}\|^2. \quad (33)
$$

- Step size strategy: initialize $\alpha=1.0$; adaptively set next trial to $1.1\times$ previous admissible; if Armijo fails, fit a quadratic in $\alpha$ and minimize within $[0.1\alpha,\,0.9\alpha]$.
- Precision and basis trick: run OGD in double precision; first converge with a smaller basis (e.g., def2‑TZVP) then project to larger (def2‑QZVP).

## D.5 Geometry optimization

- Force components: include Hellmann–Feynman, Pulay, grid‑dependence of integration, and explicit $E_{xc}$ dependence on nuclear positions via coarse points.
- Convergence (for GEOMETRIC): energy change < $5\cdot10^{-7}\,E_h$; gradient norm < $10^{-5}\,E_h$.
- Procedure: use the same SCF retry logic for the initial geometry; during optimization, stick to the SCF variant that converged initially.
