## C Training data: computational details

This section specifies in detail the computational protocols that were used to produce our training data.

### C.1 MSR-ACC/TAE dataset

In this section, we provide a summary of the MSR-ACC/TAE set. The protocol for generating it is specified in detail in a separate publication.³⁵ The molecular structures were obtained by enumerating all plausible covalent graphs of closed-shell charge-neutral molecules with up to 4 non-hydrogen atoms up to argon excluding the rare-gas elements and by sampling from graphs with up to 5 such atoms, then determining the 3D structure by a cascade of geometry relaxation steps with increasingly accurate methods, B3LYP/def-TZVP being the final one. We only keep the lowest-energy conformer for each graph. Molecular graphs (with undetermined bond order) are obtained from the bond model of GFN-FF.⁶⁷ Molecules for which B3LYP/def-TZVP predicts the triplet to be lower in energy than the singlet are excluded. The molecules are labeled with total atomization energies obtained by the W1-F12 protocol,¹¹⁵ which reproduces CCSD(T)/CBS at benchmark accuracy. Molecules for which the relative contribution of the perturbative triple excitations to the atomization energy (%TAE[(T)]) is larger than 6% (a sign of significant multireferential character) are excluded. All resulting structures consisting of a single covalently bound fragment (95.4%) can be found in the released MSR-ACC/TAE25 dataset.³⁵ This released dataset is combined with the remainder of structures consisting of two or more covalent fragments to form the MSR-ACC/TAE training dataset.

### C.2 MSR-ACC/IP, /PA, /Conf, and /Reactions datasets

The reactions in all remaining datasets in MSR-ACC are labeled with a slightly modified W1w protocol,⁷¹,¹¹⁵ an earlier version of W1-F12 with a similar accuracy and somewhat higher computational cost, using the MRCC software package.¹¹⁶ In W1w, the Hartree-Fock (HF) component of the total energy is extrapolated to the complete basis-set limit (CBS) from the jul-cc-PV(T+d)Z and jul-cc-PV(Q+d)Z basis sets¹¹⁷ using the $E(L) = E_{\infty} + A/L^{\alpha}$ two-point extrapolation formula, with $\alpha = 5$. The valence CCSD correlation energy is extrapolated from the same basis sets with an extrapolation exponent of $\alpha = 3.22$. The valence perturbative triple excitations are extrapolated from the jul-cc-pV(D+d)Z and jul-cc-pV(T+d)Z basis with an extrapolation exponent of $\alpha = 3.22$. The CCSD(T) inner-shell contribution is calculated with the cc-pwCVTZ basis set (modification of the original W1w which used a custom basis set). Like in MSR-ACC/TAE, we exclude reactions where any structure has %TAE[(T)] exceeding 6%.

The reactions in MSR-ACC/EA and /PA were obtained by removing an electron and a uniformly sampled proton, respectively, from uniformly sampled molecules from MSR-ACC/TAE. The reactions in MSR-ACC/Conf are conformational changes up to 10 kcal/mol in molecules from MSR-ACC/TAE generated with the CREST program,¹¹⁸ with structures relaxed at the B3LYP/def2-TZVP level. The reactions in MSR-ACC/Reactions are barrier heights of elementary reactions of organic molecules with up to eight atoms. The initial structures for this dataset were sampled from the public datasets Transition1x,¹¹⁹ RFD1-CNHO,¹²⁰ and 3DReact,¹²¹ and were then recombined through an in-house reaction exploration engine similar in function to Chemoton¹²² or AutodE.¹²³ The resulting reaction paths were refined by IRC optimization with TPSSh¹²⁴/def2-SVP.

### C.3 Atomic datasets

Total energies, ionization potentials up to triple ionization, and electron affinities of atoms up to argon excluding Li and Be were calculated at CCSD(T)/CBS by extrapolating the HF component with the two-point formula of Karton and Martin¹²⁵ and the CCSD(T) correlation component with the cubic power law formula from the aug-cc-pCVQZ and aug-cc-pCV5Z basis sets.

### C.4 3rd-party public datasets

The W4-CC dataset⁶⁰ of total atomization energies of linear and cyclic carbon clusters is labeled by the W4 computational protocol which reaches experimental accuracy or better.

All NCIAtlas⁶¹⁻⁶⁵ datasets (D442x10, SH250x10, R739x5, HB300SPXx10) of non-covalent intermolecular binding energies are labeled at the CCSD(T)/CBS level with a composite scheme that extrapolates separately MP2 and the residual difference between CCSD(T) and MP2.

### C.5 Density features on the grid

To regularize the trained model with respect to numerical variations on the grid, we employ a data augmentation strategy where the density is computed on eight distinct integration grids, using level 2 and level 3 as defined in PySCF⁷⁰ with four different angular integration schemes: Treutler, Mura-Knowles, Gauss-Chebyshev and Delley. We use the same basis set and integration grid for molecules in the same reaction, to account for error cancellation. During training we evaluate our functional at fixed densities using B3LYP⁸,⁴⁵ in the def2-QZVP basis set¹¹⁴ or the ma-def2-QZVP basis set⁶⁹ for all reactions containing anions. Based on the fixed density we compute the relative energy of a reaction from the B3LYP total energy without the XC energy.
