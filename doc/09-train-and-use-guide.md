# 9. How to Train and Use Skala

This guide distills the SI into a practical recipe to reproduce and use Skala.

Scope and assumptions

- DFT engine: PySCF for SCF loops and grid features; dispersion via D3 as in B3LYP precomputed energies during pre-training.
- Hardware: GPU-accelerated training (A100-class used in paper); CPU-only is possible but significantly slower.
- Targets: Reaction energies from high-accuracy wavefunction references; extendable to other properties once labeled.

Model essentials

- Inputs per grid point: 7 meta-GGA features (spin densities, spin gradients, spin kinetic energies, total gradient norm).
- Preprocess: `log(x + 1e-5)`; discard grid points with initial density < 1e-8 (for stability).
- Architecture: Spin-symmetric local MLP → local features (e.g., 16-d); non-local layer via coarse points using product basis (radial × spherical harmonics up to l=3) → non-local features (e.g., 16-d); concatenate → MLP head with scaled sigmoid.
- Typical dims: `D_hid = 256`, `D_nonlocal = 16`.

Stage 1 — Pre-training on fixed densities

1) Data preparation
   - Generate B3LYP orbitals and densities on integration grids (Treutler–Ahlrichs radial grids, grid level 3 suggested for speed/robustness in later SCF).
   - Precompute `E_tot-xc` = total energy minus XC, using B3LYP (includes D3). Keep per-molecule.
   - Assemble reactions as linear combinations with stoichiometric coefficients.
2) Labels and loss
   - For each reaction, compute `ΔE = Σ c_M (E_tot-xc[M] + E_xc^θ[ρ_B3LYP])`.
   - Loss: weighted MSE on reaction energies, weight = `1 / (0.001 + |ΔE_ref|)`.
3) Optimization
   - Optimizer: Adafactor (RMS scaling) with cosine LR schedule.
     - Max LR = 0.01; warmup = 50k steps; total steps = 500k; clipping threshold = 1.0; scale parameter = True.
   - Batch and duration: e.g., 4 GPUs × 1 reaction/GPU (ablation); final run used 16 GPUs × 1 reaction each. Uniform weight averaging over last 10k steps.

Stage 2 — Self-consistent (SCF) fine-tuning

Goal: Transfer fixed-density performance to self-consistent use without backprop through SCF (envelope theorem).

1) SCF setup (PySCF)
   - Initial guess: MINAO. DIIS with 8 latest updates. Density fitting enabled.
   - Grids: Treutler–Ahlrichs; grid level 3. Represent densities in def2-QZVP.
   - Thresholds: discard grid points with ρ < 1e-8 initially; converge until ΔE < 5e-6 Eh and orbital gradient norm < 1e-3 Eh; cap at 40 cycles.
   - Per-reaction rule: all molecules in a reaction must converge; otherwise discard and resample a new reaction minibatch.
2) Fine-tuning loop
   - Batch size: 1 reaction on 1 GPU.
   - LR: constant 5e-4 with RMS LR scaling and RMS gradient clipping.
   - Steps: ~1k for ablations; ~6.5k for final checkpoint.
   - Validation: track dipole-based density error and fixed-vs-SCF accuracy gap; stop when density quality plateaus while the gap decreases.

Evaluation and reliability

- Protocols: Use standardized evaluation sets and baselines; apply SCF retry protocol and OGD fallback for hard cases (see SI D.3–D.4).
- Geometries: Use SI D.5 settings for optimization when assessing equilibrium structures.

Implementation tips

- Data augmentation on grids: Compute density features on multiple integration grids to regularize against grid noise (see SI C.5).
- Coarse-point trade-offs: Number/placement of coarse points and basis sizes (radial count, l up to 3) control cost vs. accuracy.
- Numerical stability: Log-transform inputs; bound the enhancement factor via a scaled sigmoid centered near 1 to keep close to LDA when uncertain.

Using a trained Skala

1) Inference inside SCF: Plug enhancement-factor model into the XC call; evaluate per-grid enhancement, integrate to get `E_xc`, and form `v_xc` as needed by the SCF.
2) Property calculations: Run standard SCF with Skala XC, then compute properties (energies, dipoles, forces/gradients for geometry optimization).

References

- SI Sec. A–E; especially A.3–A.5 (architecture), B.1–B.4 (training), C.1–C.5 (data), D.1–D.5 (evaluation), E.3 (GPU).

