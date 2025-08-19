# Pikala Inference: Fast, Stable, and PySCF-Ready

This note covers runtime inference of the Skala/Pikala XC model, including PySCF integration, two-pass non-local evaluation, and MoLE-specific options.

## Two-Pass Non-Local Evaluation

For large grids, we use a two-pass strategy:

1) Build coarse features \(H_\ell\) once per molecule by streaming micro-grid slices (with gradient checkpointing disabled at pure inference).
2) Upsample \(H_\ell\) back to the grid in chunks to compute \(h_{\rm nonlocal}\) and final \(e_{xc}\).

This amortizes the expensive neighbor search and radial/harmonic mixing while keeping memory bounded.

## PySCF Attachment

Use the provided bridge to attach the model as an XC functional inside PySCF:

```python
from skala_xc import SkalaModel, SkalaConfig, attach_skala_xc
model = SkalaModel(SkalaConfig(d_hid=256, d_nonl=16, l_max=3, moe_k=8))
attach_skala_xc(mf, model, device='cuda', chunk_size=200_000)
e_tot = mf.kernel()  # uses model-provided exc/vxc on the fly
```

The bridge evaluates grid chunks under AMP, accumulates the integral in FP64, and supplies first derivatives wrt \(\rho, \nabla\rho, \tau\) required by PySCF (RKS/UKS MGGA). See the fine-tuning note for derivative formulas.

## MoLE at Inference

The MoLE head is dense by default (softmax over K experts). For maximum throughput on CPU-only paths, you may set `topk=2` in the internal MoE head forward (optional code path) to sparsify the gate while keeping a re-normalized mixture over top-2 experts. On GPUs, the dense gate is typically fastest.

### Gate State and Calibration

If you resume from a checkpoint on a new domain (hop), you may carry the gate EMA targets and temperature/noise from training. For best stability:

- Restore `p_target_x/c` and set the gate temperature.
- Optionally run the one-shot bias calibration on a tiny sample to align average usage with `p_target` (see training note). This avoids a short re-equilibration phase at the start of inference-heavy SCF sequences.

## Numerical Stability

- Keep grid chunk sizes moderate (e.g., 200k) to fit device memory.
- Use BF16/FP16 autocast with FP64 accumulation for the integral; if NaNs are observed in pathological tails, evaluate the head in FP32.
- For extreme tail regions, inputs are clipped by construction: \(\rho\ge 10^{-20}\), \(s,\alpha \le 10^3\), ensuring bounded invariants and safe logs.

## Expected Throughput

Compared to a simple MLP head, the Linear-MoE head reduces head FLOPs substantially (one GEMM + softmax-weighted sum), often improving inference latency while increasing accuracy. Two-pass non-local further lowers redundant work across subset evaluations.

