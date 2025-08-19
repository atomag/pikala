# Pikala Fine-Tuning: SCF with Skala XC

We support two SCF-based fine-tuners: a direct SCF trainer (runs PySCF with the model inside the loop) and a TailSCF variant that starts from saved density matrices.

## Two-Stage SCF with Hybrid EDIIS→DIIS

The SCF loop mirrors the builder policy for stability and determinism:

1) Warm-up stage (coarser grids, optional level-shift and damping) with EDIIS.
2) Final stage (target grids) with DIIS; optional Newton fallback near convergence.

We apply the large-step guard (|ΔE| bound after a minimum cycle count). Diagnostics (cycle counts, density-change norms, gaps, commutator norms) are recorded per system.

## TailSCF: Starting from Saved Matrices

When shards include lean AO/SCF payloads (overlap `S`, spin densities `P_u/P_d`), we can accelerate convergence by:

- SPD-projection/jitter of `S` and optional McWeeny purification \((3P - 2P^2)\) in the \(S\)-orthonormal basis for stable starts.
- Using the packed matrices to reconstruct initial density matrices \(\mathrm{dm}_0\) and pass them to SCF.

The same hybrid EDIIS→DIIS policy and guards apply during TailSCF.

## PySCF Bridge and XC Derivatives

The model integrates with PySCF via a thin bridge that supplies \(e_{xc}\), \(v_{xc}\) on the quadrature grid, including gradients wrt primitives \(\rho, \nabla\rho, \tau\) under autograd.

Let \(E = \int e_{xc}(\rho_\uparrow,\rho_\downarrow, \nabla\rho_\uparrow,\nabla\rho_\downarrow, \tau_\uparrow,\tau_\downarrow)\, w\, d\mathbf r\). The bridge computes first derivatives required by PySCF:

- Restricted (RKS/MGGA):

  
  \[ v_\rho = \frac{\partial E}{\partial \rho},\quad v_\tau = \frac{\partial E}{\partial \tau},\quad v_\sigma = \frac{\nabla \rho \cdot \frac{\partial E}{\partial (\nabla \rho)}}{2\,\sigma},\quad \sigma = \lVert \nabla \rho \rVert^2. \]

- Unrestricted (UKS/MGGA): solve a 2×2 system for \(v_{\sigma}\) components to account for \(\sigma_{uu} = \lVert \nabla\rho_\uparrow\rVert^2\), \(\sigma_{dd}\), and \(\sigma_{ud} = \nabla\rho_\uparrow\cdot\nabla\rho_\downarrow\). With

  \[ D = 2\,\sigma_{uu}\sigma_{dd} - 2\,\sigma_{ud}^2, \]

  stable branches solve for \(v_{\sigma,uu}, v_{\sigma,ud}, v_{\sigma,dd}\) from dot products of \(\nabla\rho\) with \(\partial E/\partial (\nabla\rho)\). Degenerate cases fall back to minimal-coupling forms.

Gradients are obtained automatically from the network via autograd on the grid-chunked forward with AMP and FP64 accumulation for the integral.

## Losses and Guards

- Envelope/energy loss on SCF totals (optionally with Δ-parameterization).
- Optional smoothness penalty on head outputs across neighboring grid points (tiny strength), which empirically reduces ping-pong behavior.
- Same large-step guard logic and logging as the builder.

## Practical Tips

- Use chunked grid evaluation (e.g., 200k points) to cap memory during SCF.
- When porting settings between builder and finetuner, keep grid levels and DIIS parameters aligned to avoid unnecessary diffs in SCF trajectories.
- TailSCF is recommended when `S` and packed `P_u/P_d` are available—warm starts consistently reduce iterations.

