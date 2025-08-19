## E Additional results

### E.1 Spin-symmetry broken solutions for multi-reference systems

For systems with a high multi-reference character, Kohn-Sham DFT is in practice prone to breaking the spin symmetry.⁷⁵ These spin broken states are lower in energy and almost always give an answer closer to the ground truth. Therefore, to assess the performance of the functionals on the multi-reference subset of W4-17,⁶⁶ we allow for spin-symmetry breaking.

***

### Image Start: Figure 10

**Image Description:** Figure 10 shows two contour plots of the spin-density difference for the C₂ molecule, calculated with the Skala functional. This visualization reveals how spin symmetry is broken.

*   **Left Panel (xy-plane view):** This is a 2D contour plot showing a cross-section perpendicular to the bond axis. The x and y axes are in units of Angstrom ($a_0$), ranging from -2 to 2. A black disk at the center (0,0) marks the position of the carbon atoms (viewed end-on). The plot shows two lobes of spin density, one red (positive) and one blue (negative), located above and below the x-axis, resembling a p-orbital shape.
*   **Right Panel (yz-plane view):** This is a 2D contour plot showing a cross-section along the bond axis (the z-axis). The z-axis ranges from -4 to 4, and the y-axis from -2 to 2. Two black disks on the z-axis mark the positions of the two carbon atoms. The spin density shows four lobes alternating in color (red/blue), located between and around the atoms, characteristic of "banana bonds" formed in symmetry-broken solutions for multiple bonds.

**Caption:** **Figure 10:** Spin-density difference for the lowest spin-symmetry broken solution for the C₂ molecule at $R_{C-C}$ = 2.34326 $a_0$ with the Skala functional in def2-QZVP basis. The left panel is a cut orthogonal to the bond axis and the right panel a cut along the bond axis. The position of the carbon atoms is marked with a black disk.

### Image End: Figure 10

***

Since the initial guess in PySCF has proper spin-symmetry and the gradient with respect to spin-symmetry breaking directions is zero, we kick start the search for symmetry-breaking solutions by adding random noise scaled between [-0.1, 0.1] to the elements of the spin-resolved initial one-electron reduced-density-matrix (1RDM) guess. This randomly perturbed initial guess is subsequently purified by first symmetrizing it and subsequently clipping its eigenvalues to be bounded between 0 and 1. We do not normalize the trace to recover the correct number of electrons. Since multiple local minima can exist for spin-symmetry breaking solutions, for each molecule of the multi-reference subset of W4-17, we ran 50 calculations with different random seeds to increase the probability of finding the lowest energy solution. We have run these calculations with tighter convergence criteria: a tolerance on the energy difference equal to $10^{-8} E_h$ and a convergence tolerance on gradient norm equal to $10^{-4} E_h$. We subsequently clustered the converged results with an energy criterion of $10^{-3} E_h$ and a total spin ($S^2$) criterion of $10^{-1} \hbar^2$. The result for the clustering can be found in Table E.1.

We show the difference in MAE on W4-17 in Table 6, where we see that the performance of all of the functionals including Skala (except ωB97X-V) can be improved by merely breaking the spin-symmetry of ¹BN, B₂ and C₂, which contributed to most of the performance gain.

To gain more understanding of how spin symmetry is broken for Skala, we have also examined the C₂ molecule in more detail for the Skala functional. In Fig. 10 we show the spin-density difference for the ground state in two planes through the bond midpoint. One sees that the typical banana bonds appear for the Skala functional similar to SCAN.⁷⁵

### E.2 Convergence with respect to the grid size

To study the effect of the DFT grid we performed benchmark calculations on W4-17 and Diet GMTKN55 using Skala and a variety of traditional functionals, displayed in Fig. 11. Skala displays similar convergence behavior

**Table 6:** Absolute error statistics on W4-17 and the single-reference subset (kcal/mol). For the full set, we compute the statistics without performing symmetry breaking, with symmetry breaking applied to ¹BN, B₂ and C₂ only, and applied to all multi-referential structures. All functionals without the VV10 corrections are with D3(BJ), except M06-2X which uses D3(0).

| Dataset | W4-17 | | | W4-17 singleref |
| :--- | :--- | :--- | :--- | :--- |
| **Symmetry breaking** | **None** | **¹BN, B₂, C₂** | **All multiref** | **None** |
| | Mean | Max | Std | Mean | Max | Std | Mean | Max | Std | Mean | Max | Std |
| revPBE | 8.09 | 53.89 | 7.52 | 8.05 | 53.89 | 7.53 | 8.05 | 53.89 | 7.53 | 7.22 | 53.89 | 6.78 |
| r²SCAN | 4.51 | 26.62 | 4.31 | 4.46 | 26.62 | 4.12 | 4.47 | 26.62 | 4.12 | 3.84 | 25.73 | 3.28 |
| B97M-V | 2.90 | 26.47 | 3.35 | 2.84 | 26.47 | 3.04 | 2.84 | 26.47 | 3.04 | 2.52 | 26.47 | 2.81 |
| B3LYP | 3.86 | 27.43 | 4.19 | 3.80 | 24.54 | 3.93 | 3.79 | 24.54 | 3.93 | 3.73 | 24.54 | 3.88 |
| M06-2X | 3.01 | 29.25 | 3.72 | 3.01 | 29.25 | 3.72 | 2.98 | 29.25 | 3.63 | 2.39 | 16.91 | 2.38 |
| ωB97X-V | 2.59 | 36.83 | 3.73 | 2.59 | 36.83 | 3.73 | 2.54 | 36.83 | 3.71 | 2.14 | 11.77 | 1.91 |
| ωB97M-V | 2.06 | 31.40 | 2.94 | 2.04 | 31.40 | 2.89 | 2.00 | 31.40 | 2.81 | 1.66 | 8.97 | 1.45 |
| Skala | 1.12 | 12.92 | 1.62 | 1.06 | 8.65 | 1.25 | 1.06 | 8.65 | 1.25 | 0.85 | 3.66 | 0.73 |

**Table 7:** Total energies and total spin ($S^2$) for the clustering of spin-symmetry broken stationary SCF solutions for the various functionals. All quantities are in atomic units.

**(a) revPBE-D3(BJ)**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.467] | [0.77] |
| ²ClO₃ | [-685.611] | [0.75] |
| O₃ | [-225.494] | [0.00] |
| ClF₃ | [-759.534] | [0.00] |
| ³B₂ | [-49.429,-49.424] | [2.54,2.01] |
| C₂ | [-75.930] | [0.88] |
| ... | ... | ... |

**(b) r²SCAN-D3(BJ)**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.477] | [0.88] |
| ²ClO₃ | [-685.618] | [0.76] |
| O₃ | [-225.430,-225.429] | [0.21,0.00] |
| ... | ... | ... |

**(c) B97M-V**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.401] | [0.85] |
| ... | ... | ... |

**(d) B3LYP-D3(BJ)**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.460] | [0.98] |
| ... | ... | ... |

**(e) M06-2X-D3(0)**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.482] | [1.19] |
| ... | ... | ... |

**(f) ωB97X-V**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.438,-610.429,-610.429] | [1.21,0.98,0.83] |
| ... | ... | ... |

**(g) ωB97M-V**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.497,-610.436] | [1.13,0.77] |
| ... | ... | ... |

**(h) Skala**
| Molecule | Total energy | $\langle S^2 \rangle$ |
| :--- | :--- | :--- |
| ²ClO O | [-610.434] | [0.84] |
| ... | ... | ... |

*(Note: The table is abridged for brevity but contains data for 15 molecular species for each of the 8 functionals.)*

***

### Image Start: Figure 11

**Image Description:** Figure 11 shows two line plots evaluating the grid convergence of various DFT functionals on the Diet GMTKN55 and W4-17 benchmarks.

*   **Axes:** For both plots, the x-axis is "Grid level" (3, 4, 5), representing increasing grid fineness. The y-axis is "Δ (kcal/mol)," which is the difference in the error metric (WTMAD-2 for GMTKN55, MAE for W4-17) with respect to the result at grid level 6. The y-axis ranges from -0.04 to 0.04.
*   **Left Plot (Diet GMTKN55):** This plot shows the change in WTMAD-2. Most functionals, including Skala (red line), show very little variation with grid size, with lines hovering close to zero. This indicates good convergence.
*   **Right Plot (W4-17):** This plot shows the change in MAE. The behavior is similar, with most lines being relatively flat. However, Skala's red line shows a noticeable, though still small, "spike" or deviation at grid level 5 before returning to zero. This indicates a slightly less smooth convergence on this specific benchmark compared to traditional functionals, but the overall variation is still small.
*   **Legend:** A common legend on the right lists the functionals: B3LYP, B97M-V, M06-2X, r²SCAN, revPBE, Skala, ωB97M-V, ωB97X-V.

**Caption:** **Figure 11:** Evaluation on Diet GMTKN55 and W4-17 benchmarks at different pyscf grid levels (sizes). Δ on the y-axis represents the difference in WTMAD-2 for Diet GMTKN55 and MAE for W4-17 with respect to grid level 6. Reactions were included if they converged for all functionals at all grid levels with the retry logic, not including the orbital gradient descent. This resulted in 199 reactions being included in W4-17 and 96 reactions being included in Diet GMTKN55.

### Image End: Figure 11

***

to traditional functionals on both the W4-17 and Diet GMTKN55 benchmarks, with only a small spike on the W4-17 set at grid level 5.

### E.3 GPU implementation

The functional was integrated with Accelerated DFT program,⁹¹ via an extension of the GauXC library¹⁴⁸⁻¹⁵⁰ to evaluate the Skala functional from the torchscript exported checkpoint. For a detailed description of the Accelerated DFT program and the optimization techniques used for DFT calculations, we refer to the original publication.⁹¹ In the initial integration the features computed on the grid points are collected in GauXC, passed to the model for computing the exchange-correlation energy and potential and afterwards redistributed into the batches handled by GauXC. The computation of the exchange-correlation potential is done by backpropagation using the torchscript framework.

The implementation was tested on a dataset of 38 molecules shown in Fig. 12.

### Image Start: Figure 12

**Image Description:** Figure 12 displays a gallery of 38 molecules used for evaluating the computational cost of the Skala functional. The molecules are arranged in a grid. They represent a wide range of sizes and chemical types, from small organic molecules (like benzene derivatives) to larger, more complex systems including host-guest complexes (like cucurbituril), long polymer chains, a carbon nanotube segment, and a graphene-like sheet. This diverse set is used to test the scaling of the computational methods with system size.

### Image End: Figure 12

***

### Image Start: Figure 13

**Image Description:** Figure 13 contains two log-log plots comparing the timing of different components in Accelerated DFT for various functionals. Both plots have "Number of orbitals" on the x-axis and "Average runtime (s)" on the y-axis.

*   **Left Plot (GPU runtime (eri runtime only)):** This plot shows the time taken for the electron repulsion integral (eri) component.
    *   The lines for all functionals (Skala, revPBE, r²SCAN, B3LYP, M06-2X) are nearly identical.
    *   The fitted scaling exponents `n` are ~2.53 for the semi-local functionals and ~2.0 for the hybrids. This is expected as the eri part for hybrids (exact exchange) is different from the Coulomb part for semi-locals. This plot shows that the eri cost is independent of the semi-local part of the functional.
*   **Right Plot (GPU runtime (exc runtime only)):** This plot shows the time taken for the exchange-correlation (exc) component.
    *   The lines for all functionals are distinct.
    *   The scaling exponents `n` are all around 1.3.
    *   The lines for Skala, revPBE, and r²SCAN are very close together, indicating their exc computation cost is similar.
    *   The lines for the hybrid functionals B3LYP and M06-2X are also shown, representing the cost of their semi-local xc component, which is comparable to the pure semi-local functionals.

**Caption:** **Figure 13:** Timing components for Accelerated DFT comparing the electron repulsion integral (eri) and the exchange-correlation (exc) component runtimes. For hybrids the exc component includes only the semi-local part of $E_{xc}$.

### Image End: Figure 13

***

**Table 8:** GMTKN55 unweighted MAE breakdown (kcal/mol). All functionals without the VV10 corrections are with D3(BJ), except M06-2X which uses D3(0).
*(A large table showing the Mean Absolute Error for 55 subsets, grouped into 5 categories, for 8 different functionals. The data shows Skala is competitive across most categories.)*

**Table 9:** GMTKN55 WTMAD-2. All functionals without the VV10 corrections are with D3(BJ), except M06-2X which uses D3(0).
*(A summary table showing the weighted total mean absolute deviation (WTMAD-2) for each of the 5 categories and the final total WTMAD-2 score. Skala (3.89) performs competitively with the best hybrid ωB97X-V (3.96) and better than M06-2X (4.83).)*

where $T_s$ is the KS kinetic energy. Since the interacting ground state needs to compromise between kinetic energy and the Coulomb repulsion, the kinetic energy of the physical system is always higher than the kinetic energy of the non-interacting Kohn-Sham system, which does not need to make this compromise. The kinetic correlation energy $T_c$ is therefore always non-negative.

This quantity can be related to the XC energy on any scaled density via⁴⁷

$$
T_c[\rho_{\gamma}] = \gamma^2 \frac{d}{d\gamma} E_{xc}[\rho_{\gamma}] \Big|_{\gamma=1}
\quad(36)
$$

To assess the degree of violation of the $T_c$-positivity constraint, we simply plug our functional $E_{xc}^{\theta}$ into Eq. (36) to obtain the model $T_c^{\theta}$. We evaluate this quantity on scaled features using the following assignments

$$
\rho_{\gamma,i} \leftarrow \gamma^3 \rho_i \quad(37a)
$$

$$
||\nabla\rho_{\gamma,i}|| \leftarrow \gamma^4 ||\nabla\rho_i|| \quad(37b)
$$

$$
\tau_{\gamma,i} \leftarrow \gamma^5 \tau_i \quad(37c)
$$

$$
w_{\gamma,i} \leftarrow \gamma^{-3} w_i \quad(37d)
$$

$$
r_{\gamma,i} \leftarrow \gamma^{-1} r_i \quad(37e)
$$

where the unscaled counterparts are from a self-consistent calculation. We recall that $r_i$ and $w_i$ are the points and the weights of the integration grids.

In Fig. 14 we present the evaluation of the model $T_c^{\theta}$ on the atoms from the Atomic TOT set in Table 1 for all models that were trained for the dataset ablation study, as well as the final Skala model. We see that the $T_c$-constraint is clearly violated if we only train on the MSR-ACC/TAE set (A). When trained only on the public NCIAtlas, W4-CC, and Atomic datasets (B), the models tend to violate this constraint less frequently, likely because the dissociation curves in NCIAtlas sample small configurational density variations that provide a training signal akin to the derivative term in Eq. (36). When trained on (A + B), the model exhibits mixed performance and increased variance across seeds and atom types. This could be explained by the fact that the benefits of training on the datasets in (B) are diluted when the TAE set (A) is included, given that dataset (A) contains a significantly larger number of reactions (a factor of ~6) compared to (B). We obtain a more definite answer when we include all MSR-ACC data (A + B + C). In this case, $T_c$-positivity is satisfied consistently across all seeds conducted in the data ablation as well as the final Skala model that has been trained with more compute (see Sec. B.4 and Sec. B.3). The emergence of the constraint likely stems from the fact that dataset C contains a sufficiently large proportion of data with relatively smaller density variations, such as those found in the MSR-ACC conformers and reactions datasets.

***

### Image Start: Figure 14

**Image Description:** Figure 14 is a large multi-panel line plot, similar in structure to Figure 7, showing the model's adherence to the kinetic correlation energy positivity constraint ($T_c > 0$).

*   **Structure:** The figure is a grid of plots. There are five main columns representing different training dataset compositions: "Trained on A", "B", "A + B", "A + B + C", and "Skala (A+B+C)". The first four columns contain three rows of plots, corresponding to three different models trained with different random seeds, showing variance. The final "Skala" column has one row representing the final production model.
*   **Axes:** Each individual plot has the "Scaling factor γ" on the x-axis (from 0.8 to 1.2) and the kinetic correlation energy $T_c[\rho_{\gamma}]$ on the y-axis (from -2 to 0). The area below y=0 is shaded red to highlight violations of the positivity constraint.
*   **Content:** Each plot contains multiple lines, one for each atom from H to Ar (as per the legend).
*   **Trend:**
    *   **Trained on A:** The plots show significant and consistent violation of the constraint, with most lines dipping deep into the red shaded region.
    *   **Trained on B:** The violations are much less frequent and severe.
    *   **Trained on A + B:** The results are mixed and show high variance between different random seeds and atoms.
    *   **Trained on A + B + C:** There is a clear improvement. Most lines for most atoms and seeds now stay above the zero line, satisfying the constraint.
    *   **Skala (A+B+C):** The final model shows the best and most consistent behavior, with virtually all lines for all atoms remaining positive, demonstrating that the physical constraint has been learned from the comprehensive training data.

**Caption:** **Figure 14:** Model $T_c$ of functionals trained with different data compositions and the final Skala functional. The area below the x-axis is shaded in red to indicate the violation of the positivity constraint. The 4 columns on the left represent: results of training Skala on A, MSR-ACC/TAE only, on B, the public data NCIAtlas and W4-CC plus the Atomic datasets only, on A + B, and further adding all the other MSR-ACC data C. The 3 rows represent models trained with different random seeds. On the right, results of the final Skala functional trained on all A + B + C.

### Image End: Figure 14
