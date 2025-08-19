# 3. Training Data and Labeling

Overview

- Two-stage training: (1) Pre-train on fixed densities; (2) SCF fine-tune on self-consistent densities produced by the model.
- Labels from wavefunction methods: Convert high-accuracy wavefunction total energies into XC labels by subtracting other KS energy components computed with B3LYP orbitals; include D3 dispersion of B3LYP in the precomputed total-minus-XC part.
- Densities during pre-training: Use B3LYP densities to expose the model to broad density/energy landscapes at scale.

Datasets (high level)

- MSR-ACC/TAE: Atomization energies of small molecules (W1-F12-level labels), filtered for multi-reference character.
- MSR-ACC/IP, /EA, /PA, /Conf, /Reactions: Ionization potentials, electron affinities, proton affinities, conformers, reaction barrier heights built from public sets and in-house exploration; labeled with W1w-like composite protocols.
- Atomic data: Total energies, IPs (up to triple), and EAs for atoms up to Ar at CCSD(T)/CBS.
- 3rd-party public sets: e.g., W4-CC (carbon clusters), NCIAtlas (non-covalent interactions) with composite CCSD(T)/CBS labels.

Label construction

- Reaction energies: Linear combinations of molecular total energies with stoichiometric coefficients.
- Final training target: Weighted MSE on reaction energies to balance small vs. large targets.

Why pre-train on fixed densities?

- Stabilizes learning by decoupling SCF feedback early on.
- Leverages scale (many reactions across diverse chemistries) while using a single approximate density source (B3LYP).

SCF fine-tuning (summary)

- Fine-tune the pre-trained model on its own SCF densities without backpropagating through SCF (envelope theorem argument).
- Monitor density quality (e.g., dipoles) and the accuracy gap between fixed-density vs. SCF evaluation; stop when density stops improving while accuracy gap keeps decreasing.

References

- Main text Sec. 2.2; SI Sec. B, C.

