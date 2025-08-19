# Glossary and Notation

- Density `\rho(r)`: Electron density at position `r`.
- Spin densities `\rho^{\uparrow}(r), \rho^{\downarrow}(r)`: Spin-resolved densities.
- Gradient `\nabla\rho(r)`: Spatial gradient of the density; `\|\nabla\rho\|^2` is its squared norm.
- Kinetic energy density `\tau(r)`: Kohn–Sham kinetic energy density.
- Grid points `\{r_i\}_{i=1}^G`: Irregular integration grid and weights `\{w_i\}`.
- Enhancement factor `f_\theta[\cdot]`: Bounded scalar neural functional producing per-grid multipliers.
- Coarse points `\{R_j\}`: Helper nodes (often atomic centers) for non-local aggregation.
- Radial basis `\phi_c(r)`: Gaussian-like radial basis with polynomial envelope.
- Spherical harmonics `Y_l^m(\hat r)`: Angular basis up to tensor order `l_{\max}`.
- Non-local features `h_{\text{nonl}}`: Learned finite-range features reassembled at fine grid.
- Output features `h_{\text{enh}}`: Bounded per-grid outputs integrated to form `E_{xc}`.
- SCF: Self-consistent field; DIIS: Direct inversion in the iterative subspace.
- WTMAD-2: Weighted total mean absolute deviation over GMTKN55.
- MAE/RMSE: Mean absolute/Root-mean-square error.

Key equations

- KS energy decomposition (2): total energy as `E_{\text{tot}}[\rho] =` external + Hartree + `T_s[\rho] + E_{xc}[\rho]`.
- XC energy forms (1), (3), (4), (11): continuous and discrete with bounded enhancement factor.
- Architecture equations (6)–(10), non-local kernel/product-basis (12)–(25).
- Training objective (26)–(31), LR schedule (29).
- OGD fallback (32)–(33); `T_c` positivity (36)–(37).

Abbreviations

- LDA/GGA/meta-GGA: Jacob’s ladder semi-local rungs.
- HF/CCSD(T)/CBS: Wavefunction methods and basis-set limit.
- W1-F12/W1w: Composite high-accuracy protocols.
- D3(BJ): Dispersion correction; VV10: Non-local correlation.
- Diet GMTKN55: Representative subset approximating full GMTKN55.
