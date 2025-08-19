# Pikala Train: Two-Pass, Δ-Learning, and MoLE

This note details the pretraining upgrades: unbiased two-pass integration, Δ-learning against a robust baseline, and a hop-ready Linear-MoE (MoLE) head with schedules and regularization.

## Objective and Δ-Learning

Let a shard provide reference \(E_{\rm tot}\), \(E_{xc}^{\rm ref}\), dispersion \(E_{\rm disp}\), and baseline \(E_{xc}^{(0)}\) (LDA-x). We minimize a size-normalized Δ-loss:

\[
\Delta E_{xc}^{\rm tgt} = E_{xc}^{\rm ref} - E_{xc}^{(0)},\quad
\Delta E_{xc}^{\rm pred}(\theta) = E_{xc}^{\rm model}(\theta) - E_{xc}^{(0)},
\]
\[
\mathcal L 
\;=\; \frac{\big(\Delta E_{xc}^{\rm pred} - \Delta E_{xc}^{\rm tgt}\big)^2}{\sum_i w_i}\,.
\]

The total-energy model prediction (for reporting) is \(E_{\rm pred} = E_{xc}^{\rm model} + E_{\rm tot} - E_{xc}^{\rm ref} + E_{\rm disp}\).

## Two-Pass Unbiased Integration

We construct non-local coarse features once per molecule (with gradients) by streaming micro-grid slices and checkpointing:

1) Build \( \{H_\ell\}_{\ell=0}^{\ell_{\max}}\) on coarse points (atoms) by aggregating messages from grid points within \(r_{\max}\), with learnable radial mixing and real spherical harmonics up to \(\ell_{\max}\).
2) Upsample \(H_\ell\) back to the grid only on the sampled indices.

For subset training, draw \(K\) points with \(p_i \propto w_i\) and use the unbiased estimator

\[
\widehat{E}_{xc} 
\;=\; \frac{1}{K} \sum_{i \in S} \frac{w_i}{p_i} \, e_{xc}(\mathbf r_i)\,,\qquad p_i = \frac{w_i}{\sum_j w_j}\,.
\]

This reduces variance at fixed FLOPs while remaining unbiased. We accumulate the integral in FP64 under AMP for stability.

## Local Invariants and Representation

Per-grid features are constructed from robust, dimensionless invariants (clipped):

\[
\mathbf x(\mathbf r) = \big[ \log \rho,\; \zeta,\; s,\; \alpha \big].
\]

We extract a local representation \(h_{\rm local}=f_{\rm repr}(\mathbf x)\) via a small MLP, then downsample with a linear map to non-local channels.

## Non-Local Layer with Radial Mixing

For each atom \(j\), grid points within \(r_{\max}\) contribute via a learned per-channel radial mixing over \(n_{\rm rad}\) basis functions \(\phi_c(r)\) and real harmonics \(Y_\ell\):

\[
H_{\ell}(j) 
\;=\; \sum_{i \in \mathcal N(j)} \big( Y_\ell(\hat{\mathbf r}_{ij}) \otimes W_{\ell}^{\downarrow} h_{\rm local}(i) \big) \odot \big( W_{\ell}^{\rm rad} \phi(r_{ij}) \big) \, w_i\,.
\]

Upsampling uses a smooth partition of unity \(\pi_{ij}\) built from radial envelopes and neighbor sets to reconstruct a grid-level non-local feature \(h_{\rm nonlocal}(i)\).

## Split Head with Physics Constraints

We predict exchange and correlation separately:

\[
F_x = \frac{F_{\max}}{1 + e^{-u}},\qquad e_c = -\operatorname{softplus}(v),\qquad e_{xc} = e_x^{\rm LDA} \cdot F_x + e_c.
\]

The squashes ensure \(F_x>0\) and \(e_c \le 0\) at initialization, improving early stability.

## Linear-MoE (MoLE) Head

We replace the last linear head with a dense mixture of linear experts for both exchange and correlation. Let \(h\) be the fused representation (local + non-local), \(W \in \mathbb R^{D\times K}\) expert weights, \(b \in \mathbb R^K\) expert biases, and \(g(h)\) the gate logits. With temperature \(T\) and optional logit noise \(\varepsilon \sim \mathcal N(0,\sigma^2)\):

\[
G(h) = \operatorname{softmax}\Big(\tfrac{g(h) + \varepsilon}{T}\Big),\quad
\hat y(h) = \sum_{k=1}^K G_k(h)\, (h^\top W_{:,k} + b_k).
\]

We add two stabilizers:

- Gate usage EMA target (global): with per-batch mean usage \(\bar G\), update \(\bar p \leftarrow (1-\beta)\,\bar p + \beta\,\bar G\). Load-balance loss pulls \(\bar G\) toward \(\bar p\):

  \[\mathcal L_{\rm bal} = \lambda_{\rm bal}\, \lVert \bar G - \bar p \rVert_2^2.\]

- Expert diversity (optional): small orthogonality penalty on \(W\):

  \[\mathcal L_{\rm ortho} = \lambda_{\rm o}\, \lVert W^\top W - \operatorname{diag}(W^\top W)\rVert_F^2.\]

### Hop-Aware Schedules and Calibration

- Temperature/noise cosine anneal per hop: start high \(T\approx 2.0,\ \sigma\approx 0.5\), anneal to \(T\in[0.7,1.0],\ \sigma\approx 0.05\).
- One-shot bias calibration after resume: estimate usage \(\hat p\) on a tiny sample and shift gate biases \(b \leftarrow b + \log(\bar p + \varepsilon) - \log(\hat p + \varepsilon)\) to align routing immediately.
- Replay buffer: with probability \(p\), inject a stored hard micro-batch (indices) and add its Δ-loss. This reduces forgetting and stabilizes the gate across hops.

## Numerical and Systems Notes

- AMP with FP64 accumulation for integrals.
- Two-pass micro-grid streaming with gradient checkpointing keeps memory flat while preserving gradients into the entire head/backbone.
- Optional `torch.compile` for additional speed.

## ASCII Diagrams (Training)

Two‑pass subset training loop (per system):

```
coords, weights, ρ↑,ρ↓, g↑,g↓, τ↑,τ↓
        │
        ├── build H_ℓ by streaming micro-grids (with gradients, checkpointed)
        │        ┌─────────────────────────────┐
        │        │  down_mix ∘ pre_down ∘ repr │  +  Y_ℓ(r̂),  φ(r) → radial mixing
        │        └─────────────────────────────┘
        ▼
     H_ℓ (A×d)      (one-time per system)
        │
        ├── sample K indices i ~ p_i ∝ w_i  (replay may inject an extra index set)
        │
        ├── upsample H_ℓ → h_nonlocal[i]  (partition of unity, up_mix, post_up)
        │
        ├── h_local[i] = repr([log ρ, ζ, s, α])[i]
        │
        ├── fused h[i] = concat(h_local[i], h_nonlocal[i])
        │
        ├── head_x, head_c (MoLE if enabled) → F_x[i],  e_c[i]
        │
        ├── e_xc[i] = e_x^LDA[i] · F_x[i] + e_c[i]
        │
        └── Ê_xc = (1/K) Σ_i (w_i / p_i) · e_xc[i]   (FP64 sum)

Δ-Learning target:  ΔE_pred = Ê_xc − E_xc^(0),   ΔE_tgt = E_xc^ref − E_xc^(0)
Loss: ((ΔE_pred − ΔE_tgt)^2) / (Σ w)
```

MoLE routing with EMA target, balance, and replay:

```
fused h ──► gate logits g(h) + N(0,σ²) ──► softmax(·/T) = G
   │                                         │
   │                                         ├─► usage batch Ȳ = mean(G, 0)
   │                                         │        │
   │                                         └─► EMA p_target ← (1−β)p_target + β·Ȳ
   │                                                   │
experts: y_k = h·W_k + b_k                              └─► L_bal = λ · ||Ȳ − p_target||²
   │                                                    (optional) L_ortho = λ_o · ||WᵀW − diag||²
   └─► y = Σ_k G_k · y_k

Replay (subset mode): store (shard, idx[]) for hard micro-batches → with prob p, add one extra Δ-loss term from replayed idx[] each step.
```

DDP aggregation of gate usage (per step):

```
  local Ȳ_x, Ȳ_c (K,)  ── all_reduce(SUM) ──► global mean Ȳ  ── update EMA p_target
```

Hop sequence timeline (per 7k shard):

```
┌─────────────── Hop t ───────────────┐  ┌─────────────── Hop t+1 ──────────────┐
Warmup: T≈2.0, σ≈0.5, balance off        Resume ckpt ⇒ restore p_target, T, σ
Anneal:  T→0.8, σ→0.05 (cosine)          (optional) Calibrate gate bias (1-shot)
Train with EMA balance + replay          Warmup few steps; continue schedules
SWA/EMA checkpoint at end                SWA/EMA at hop end
```

