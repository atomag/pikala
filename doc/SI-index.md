# Supplementary information: Accurate and scalable exchange-correlation with deep learning

## Table of contents

**A Modeling the exchange-correlation functional**
*   A.1 In theory
*   A.2 In practice
*   A.3 Neural network architecture
*   A.4 Non-local interaction through coarse points
*   A.5 Intuition on the structure of the non-local layer
*   A.6 Related work

**B Training details**
*   B.1 Training objective
*   B.2 Parameter initialization
*   B.3 Optimization
*   B.4 Self-consistent fine-tuning

**C Training data: computational details**
*   C.1 MSR-ACC/TAE dataset
*   C.2 MSR-ACC/IP, /PA, /Conf, and /Reactions datasets
*   C.3 Atomic datasets
*   C.4 3rd-party public datasets
*   C.5 Density features on the grid

**D Evaluation protocols**
*   D.1 Evaluation sets
*   D.2 Baselines
*   D.3 SCF retry protocol
*   D.4 SCF with orbital gradient descent fallback
*   D.5 Geometry optimization

**E Additional results**
*   E.1 Spin-symmetry broken solutions for multi-reference systems
*   E.2 Convergence with respect to the grid size
*   E.3 GPU implementation
*   E.4 GMTKN55 benchmark
*   E.5 Emergence of exact constraints with more training data

