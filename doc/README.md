# Pikala Documentation Index

This folder contains concise, math‑grounded notes for the Pikala pipeline. Start here to jump to the right topic.

- Build: dataset/SCF and NPZ schema
  - `Pikala_build.md` — Two‑stage SCF (EDIIS→DIIS), large‑step guard, dispersion/gCP, invariants with formulas, stored LDA‑x baseline `E_xc0_total`, AO/SCF lean payload, registry/logging.
- Train: two‑pass, Δ‑learning, MoLE
  - `Pikala_train.md` — Unbiased two‑pass estimator, Δ‑learning objective, non‑local math, split head constraints, Linear‑MoE math (gate temp/noise, EMA balance, orthogonality), replay, one‑shot bias calibration, DDP notes. Includes ASCII training diagrams.
- Fine‑Tuning: SCF with Skala XC
  - `Pikala_fine-tuning.md` — TailSCF, SCF policies/guards, PySCF derivative math for RKS/UKS (vρ, vσ, vτ), practical tips.
- Inference: two‑pass + PySCF
  - `Pikala_inference.md` — Two‑pass evaluation, attachment to PySCF, MoLE inference options, stability guidance.

## ASCII Overview

```
           ┌───────────── Build (SCF) ─────────────┐
Raw MSR →  │  EDIIS→DIIS, D4/gCP, invariants,     │
  JSON     │  E_xc0_total (LDA-x), diagnostics    │ → NPZ shards
           └───────────────────────────────────────┘
                         │
                         ▼
              ┌────────── Train (Δ, MoLE) ───────────┐
              │ Two-pass H_ℓ, subset K, unbiased Êxc │
              │ Δ to LDA-x, AMP+FP64, MoLE (T,σ,EMA, │
              │ replay, bias calibration), DDP       │
              └───────────────────────────────────────┘
                         │
                         ▼
         ┌───────────── Fine-Tune / Inference ─────────────┐
         │ Attach to PySCF, vxc on grids, TailSCF, two-pass │
         │ evaluation, optional top-k MoLE                  │
         └──────────────────────────────────────────────────┘
```

## Scripts (entry points)

- Build small set: `scripts/build_msracc_100.py`
- Pretrain DDP: `scripts/train_pretrain_msracc_s100_ddp.py`
- SCF fine‑tune: `scripts/train_scf_finetune_ddp.py`, `scripts/train_tailscf_finetune_ddp.py`
- Registry tools: `scripts/build_msracc_registry.py`

## See Also

- Root README for quickstart commands and additional ASCII diagrams.
