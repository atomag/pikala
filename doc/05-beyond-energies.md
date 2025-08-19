## 4 Beyond energies: Densities and equilibrium geometries

Since labels for accurate densities and equilibrium geometries are not included in our training data, it is essential to verify that Skala maintains at the very least the baseline quality of standard semi-local DFT for these observables, to ensure its practical utility.

### 4.1 Densities

Starting with densities, it is important to recall that the energy error from a KS DFT calculation with a given XC functional can be decomposed into two components: a *functional error*, which is the error the functional would make if evaluated on the exact density, and a *density-driven error*, which is the error the exact functional would make when evaluated on the self-consistent density of the approximate functional.⁷⁸⁻⁸⁰ These two errors can compensate each other,⁸¹,⁸² yielding XC approximations that improve energies by worsening their SCF densities, “straying from the path toward the exact functional”, quoting Medvedev et al.⁸³ We train our functional on fixed approximate densities $\rho_{B3LYP}$ and we further fine-tune it using on-the-fly calculated SCF densities for a small number of steps, to close the gap between the accuracy learned on $\rho_{B3LYP}$ and that on the self-consistent densities $\rho_{Skala}$ produced by Skala, as detailed in Sec. B.4. To ensure that this SCF fine-tuning does not rely on error compensation, we monitor the quality of the SCF density by comparing its dipole moments against a highly accurate dataset of 151 structures.⁴⁶ Figure 8a illustrates how, on the TAE holdout set, the gap between the accuracy learned on B3LYP densities and the actual SCF evaluation of Skala closes during the fine-tuning process. We also report how the errors of the SCF Skala density behave during the fine-tuning. We clearly see a first phase where the model is improving both energies and densities, a second phase in which only energies are improved, and a subsequent phase in which the SCF densities start to deteriorate, indicating that the model begins to exploit compensation between functional and density-driven error: at this point, we terminate the fine-tuning. The final Skala error on the dipole dataset falls below the error of B3LYP and is close to the errors of the best hybrid functionals, as shown in Fig. 8b.

### 4.2 Equilibrium geometries

One of the use cases for DFT is to predict the equilibrium structures of molecules by relaxing the positions of the nuclei to their lowest energy configuration. We test geometries optimized with Skala against (semi-)experimental datasets that include light main group bond lengths (LMGB35),⁸⁴ heavy main group bond lengths (HMGB11),⁸⁴ and the bond lengths and bond angles of the 21 small molecules of the CCse21 set.⁸⁵ The results are shown in Table 2, where, besides comparing with functionals in different rungs, we also compare to the semi-empirical GFN2-xTB⁸⁶ method. Skala was not specifically trained for the accuracy of optimal geometries, and we see that its performance is of GGA quality or better in most benchmarks, with the worst outlier being the significantly out-of-distribution Pb-Pb bond length in the HMGB11 dataset. For details on the evaluation settings the reader is referred to Sec. D.5.

***

### Image Start: Figure 8

**Image Description:** Figure 8 presents results on the effect of self-consistent field (SCF) fine-tuning and compares Skala's dipole accuracy to other functionals. It consists of a line plot (a) and a data table (b).

**(a) Effect of fine-tuning with SCF on dipole and reaction error:**
This is a dual-y-axis plot.
*   The x-axis is the "Number of fine-tuning steps with SCF," ranging from 0 to 8k.
*   **Top Plot (Dipole error):** The left y-axis is "RMSE (%)" for dipole error, from 6.0 to 6.5. A single blue line shows the dipole error "With self-consistent densities." The error starts around 6.4%, decreases to a minimum of about 6.0% around 4k-6k steps, and then starts to slightly increase again.
*   **Bottom Plot (Reaction error):** The second left y-axis is "MAE (kcal/mol)" for reaction error, from 0.3 to 0.6. Two lines are shown:
    *   A dashed green line labeled "Eval on $\rho_{B3LYP}$ before fine-tuning" is flat at ~0.5 kcal/mol, representing the baseline error on fixed densities.
    *   A solid blue line labeled "With self-consistent densities" starts higher (at ~0.55 kcal/mol) and decreases steadily, crossing below the dashed line and continuing to improve throughout the 8k steps.
This plot illustrates that fine-tuning improves both energy and density (dipole moment) accuracy, but after a certain point (around 6k steps), the density quality starts to degrade while the energy continues to improve, indicating the onset of error compensation.

**(b) Dipole accuracy of various functionals:**
This table compares the dipole moment prediction accuracy for Skala and several other functionals on the benchmark from Hait and Head-Gordon.⁴⁶ It reports the Root-Mean-Square Error (RMSE) for all, non-special-polar (NSP), and special-polar (SP) molecules, as well as the Mean, Max, and Standard Deviation of the errors.
| | RMSE All | RMSE NSP | RMSE SP | Mean | Max | Std |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| revPBE | 11.79 | 9.87 | 14.78 | 8.45 | 42.96 | 8.26 |
| r²SCAN | 8.95 | 8.16 | 10.28 | 6.07 | 32.27 | 6.60 |
| B97M-V | 11.54 | 10.19 | 13.74 | 7.21 | 67.70 | 9.03 |
| B3LYP | 7.09 | 6.60 | 7.95 | 4.13 | 45.94 | 5.79 |
| M06-2X | 7.73 | 7.69 | 7.79 | 4.19 | 61.56 | 6.52 |
| ωB97X-V | 5.18 | 4.64 | 6.08 | 3.58 | 18.81 | 3.76 |
| ωB97M-V | 5.84 | 5.44 | 6.54 | 3.81 | 32.31 | 4.44 |
| **Skala** | **5.94** | **5.19** | **7.14** | **3.88** | **22.29** | **4.51** |
Skala's performance (RMSE All = 5.94) is comparable to the best hybrid functionals like ωB97M-V (5.84) and significantly better than B3LYP (7.09) and the non-hybrid functionals.

**Caption:** **Figure 8:** (a): Fine-tuning Skala with self-consistent densities instead of B3LYP densities improves its performance on dipole accuracy⁴⁶ (top) and reaction error on the holdout set of total atomization energies (bottom). The statistics were collected on 750 out of 755 reactions that were consistently converged during all fine-tuning iterations. For dipoles, we show the root-mean-square of the regularized error⁴⁶ (RMSE, top) and, for energies, the mean absolute error (MAE, bottom). (b): We compare Skala’s dipole accuracy on the benchmark of Hait and Head-Gordon⁴⁶ against reference functionals. See Sec. D for the evaluation protocol details.

### Image End: Figure 8

***

**Table 2:** Geometry optimization results. We optimized the geometries in the benchmark datasets LMGB35, HMGB11⁸⁴ and CCse21⁸⁵ with a set of functionals and compared bond lengths and bond angles to the ground truth values from these datasets. Numbers indicate average errors in Ångstrom or degrees and box plots show the quartiles of the error distribution. Skala was not specifically trained for the accuracy of optimal geometries, but performs similarly to other functionals in most benchmarks. All functionals, including Skala, were evaluated with a D3(BJ) correction, except for those with the VV10⁵³ correction, indicated with “-V”.

| | LMGB35 [Å] | HMGB11 [Å] | CCse21 bond lengths [Å] | CCse21 bond angles [°] |
| :--- | :--- | :--- | :--- | :--- |
| GFN2-xTB (tblite) | 0.021 | 0.030 | 0.008 | 0.81 |
| revPBE | 0.014 | 0.033 | 0.012 | 0.49 |
| r²SCAN | 0.006 | 0.012 | 0.004 | 0.28 |
| B97M-V | 0.007 | 0.023 | 0.005 | 0.40 |
| B3LYP | 0.007 | 0.026 | 0.004 | 0.38 |
| ωB97X-V | 0.009 | 0.040 | 0.005 | 0.24 |
| ωB97M-V | 0.008 | 0.010 | 0.005 | 0.18 |
| Skala | 0.014 | 0.032 | 0.012 | 0.26 |
*(Note: Each numerical entry is accompanied by a small box plot in the original document, which is omitted here but summarized by the numerical average error.)*
