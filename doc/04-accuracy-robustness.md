## 3 Accuracy and robustness of Skala

***

### Image Start: Figure 3

**Image Description:** Figure 3 consists of two parts: a scatter plot (a) and a corresponding data table (b), comparing the performance of the Skala functional against other common DFT functionals.

**(a) Scatter Plot:**
The plot's horizontal axis is "WTMAD-2 on GMTKN55 (kcal/mol)," ranging from 0 to 8. The vertical axis is "MAE on W4-17 (kcal/mol)," also ranging from 0 to 8. WTMAD-2 is a weighted total mean absolute deviation, a metric for overall performance on the GMTKN55 benchmark set. MAE is the mean absolute error on the W4-17 atomization energy test set.

A horizontal dashed line is drawn at 1 kcal/mol on the vertical axis, labeled "Chemical accuracy." The goal is to be in the bottom-left corner of the plot, indicating low error on both benchmarks.

Several functionals are plotted as points, color-coded by their class:
*   **Hybrid (Blue Circle):** M06-2X, ωB97X-V, B3LYP, ωB97M-V
*   **Non-local meta-GGA (Purple Circle):** B97M-V
*   **meta-GGA (Green Circle):** r²SCAN
*   **GGA (Orange Circle):** revPBE
*   **Skala (Red Star):** A single red star represents Skala.

The points show a general trend where functionals with better performance on GMTKN55 (lower WTMAD-2) also tend to have better performance on W4-17 (lower MAE).
*   `revPBE` is in the top-right, with the highest errors.
*   `r²SCAN` and `B3LYP` are in the middle.
*   `B97M-V`, `M06-2X`, `ωB97X-V`, and `ωB97M-V` are progressively closer to the bottom-left.
*   `Skala` is located at the bottom, with a WTMAD-2 comparable to the best hybrid functionals but with a significantly lower MAE on W4-17, falling below the "Chemical accuracy" line at approximately 1.06 kcal/mol.

**(b) Data Table:**
This table provides the precise error values plotted in (a).
| Functional class | W4-17 (full) [MAE] | W4-17 (single ref.) [MAE] | GMTKN55 [WTMAD-2] |
| :--- | :--- | :--- | :--- |
| **Hybrid** | | | |
| B3LYP | 3.80 | 3.73 | 6.38 |
| M06-2X | 3.01 | 2.39 | 4.83 |
| ωB97X-V | 2.59 | 2.14 | 3.96 |
| ωB97M-V | 2.04 | 1.66 | 3.23 |
| **Non-local meta-GGA** | | | |
| B97M-V | 2.84 | 2.52 | 5.56 |
| **meta-GGA** | | | |
| r²SCAN | 4.46 | 3.84 | 7.25 |
| **GGA** | | | |
| revPBE | 8.05 | 7.22 | 8.34 |
| **Skala (O(N³))** | **1.06** | **0.85** | **3.89** |

**Caption:** **Figure 3:** (a): The plot’s horizontal axis shows weighted total mean absolute deviation (WTMAD-2) on the GMTKN55¹⁴ test set for general main group thermochemistry, kinetics and non-covalent interactions. The vertical axis shows mean absolute error on the diverse atomization energies test set W4-17⁶⁶. Skala performs similarly to the best-performing hybrid functionals, and reaches near chemical accuracy (1 kcal/mol) on W4-17. (b): Shows the precise errors (in kcal/mol) on W4-17 and GMTKN55, corresponding to the numbers in the plot. For W4-17, the table shows both the MAE on the full set (shown in the plot) as well as on the set of 183 single-reference structures with %TAE[(T)] < 10%.⁷² All functionals, including Skala, were evaluated with a D3(BJ) correction, except for those with the VV10⁵³ correction, indicated with “-V”.

### Image End: Figure 3

***

An XC functional is used to predict the energy and properties of new molecules: it must therefore show compositional generalization to different compounds than those seen during training, which should not be confused with the simpler configurational generalization to unseen configurations of the same system used in training.¹⁷ For this reason, as detailed in Sec. 2.2, we have subtracted the overlap with the two main test sets from the training set based on molecular graphs of all systems with more than two atoms. For atomization energies of small molecules, we test on the well-established W4-17 dataset,⁶⁶ which contains 200 diverse representative atomization energies. These energies were computed using a very high-level wavefunction protocol that achieves a 95% (2σ) confidence interval of 0.17 kcal/mol and a 99% (3σ) confidence interval of 0.26 kcal/mol with respect to highly accurate experimental TAEs.⁷¹,⁷² For performance across main group chemistry, we test on the GMTKN55 database,¹⁴ which is the de facto standard benchmark for electronic structure methods, comprising 55 subsets covering five categories: basic properties, thermochemistry, kinetics, intermolecular non-covalent interactions, and conformational energies. The overall accuracy of an electronic structure method on this broad dataset is encoded in the weighted total mean absolute deviation (WTMAD-2).¹⁴

The accuracy of Skala is readily apparent in Fig. 3, which displays the errors on the two benchmark sets alongside those of the best performing XC functionals in the first 3 rungs of the Jacob’s ladder (up to the hybrid or O(N⁴) rung). For atomization energies of small molecules — the domain represented by the largest training subset — Skala achieves chemical accuracy, outperforming the state-of-the-art range-separated hybrid functional ωB97M-V,⁷³ reducing the error by half. Across the broader domain of main group chemistry, Skala already demonstrates competitive accuracy with the best hybrid XC functionals — a performance enabled by the inclusion of our first batch of training data beyond atomization energies, as detailed in Sec. 3.2. A breakdown of the unweighted errors on the different subsets of GMTKN55 is further shown in Fig. 4, where we compare Skala to the best performing GGA, meta-GGA and hybrid according to the WTMAD-2 metric. We find that Skala outperforms the best hybrid functional in several thermochemistry subsets, while remaining remarkably robust on subsets entirely out of distribution, including those with heavier elements, like Sn, Sb, Te and Pb in the HEAVYSB11 dataset, which were never seen in training. Here, Skala often surpasses the best meta-GGA and, even in the few worst cases, maintains GGA-level accuracy. This highlights the key advantage of training an XC functional on high-accuracy small-molecule data over training a force field: the largest contribution to the energy that governs generalization to different elements and bigger systems is described in KS DFT by other terms than the XC functional.

---
ii The DM21²¹ functional is a machine learned local hybrid with hand-crafted features that achieved competitive accuracy on GMTKN55, with a reported WTMAD-2 of 3.97 kcal/mol. However, we omit the performance of DM21 on the test sets W4-17 and GMTKN55 for two reasons. First, its training set fully includes the test set W4-17, and has nontrivial overlap with the atomization energy subset W4-11 and some of the intermolecular non-covalent interactions subsets of GMTKN55. While some traditional functionals are also fit on GMTKN55, these functionals typically involve only a few parameters. In contrast, the DM21 functional has approximately 4 × 10⁵ parameters, making the performance on the test sets an unreliable measure for generalization. Second, as a local hybrid, DM21 is substantially more expensive than leading XC functionals, as evidenced in Sec. 5.
---

***

### Image Start: Figure 4

**Image Description:** Figure 4 is a large, detailed table showing the mean absolute errors (in kcal/mol) for various functionals on all 55 subsets of the GMTKN55 benchmark. The subsets are grouped into five categories:
1.  Basic properties and reaction energies for small systems
2.  Reaction barrier heights
3.  Reaction energies for large systems and isomerization reactions
4.  Intermolecular noncovalent interactions
5.  Intramolecular noncovalent interactions

For each subset (e.g., W4-11, BH76, S22), a row is presented. Each row contains the subset name, a brief description, and four colored bars representing the error of four functionals: Skala, B97M-V, ωB97M-V, and revPBE.

The color of each bar indicates the performance relative to ωB97M-V. A color bar at the bottom explains the color scale, which is based on 10 log₁₀(error ratio) in decibels (dB):
*   Dark blue (-6.00 dB, -75%): Skala is much better.
*   Light blue (-3.00 dB, -50%): Skala is better.
*   White (0.00 dB, 0%): Skala has the same error.
*   Light red (+3.00 dB, +100%): Skala is worse.
*   Dark red (+6.00 dB, +298%): Skala is much worse.

**General Observations from the data:**
*   **Basic Properties:** Skala (blue bars) generally outperforms ωB97M-V in many subsets like W4-11, G2RC, and G21EA. It performs worse (red bars) in a few, particularly the self-interaction error-related SIE4x4.
*   **Reaction Energies (Large Systems):** Skala shows mixed performance. It is significantly better for C60ISO but worse for MB16-43 and ISOL24.
*   **Reaction Barrier Heights:** Skala performs very well here, with most bars being blue, indicating better performance than ωB97M-V, especially for BHPERI and WCPT18.
*   **Intermolecular Noncovalent Interactions:** Skala's performance is excellent in this category. Almost all bars are blue, indicating superior or competitive performance for datasets like S22, S66, and WATER27.
*   **Intramolecular Noncovalent Interactions:** Performance is mixed. Skala is worse for IDISP but better for others like BUT14DIOL.

Overall, the figure visually demonstrates that Skala is highly competitive with, and often superior to, the high-level hybrid functional ωB97M-V, especially for reaction barriers and noncovalent interactions, while remaining robust across a wide range of chemical problems.

**Caption:** **Figure 4:** Mean absolute errors in kcal/mol on all GMTKN55 subsets. The datasets are grouped according to the categories reported in the original paper,¹⁴ and sorted by the mean absolute energy per dataset. The colors indicate the performance relative to ωB97M-V, where blue means better and red means worse. The colorbar shows 10 log₁₀(error ratio), which has unit decibel.

### Image End: Figure 4

***

### 3.1 The importance of learning nonlocal interactions

The non-local branch of our architecture is remarkably lightweight — Skala comprises just 276,001 parameters in total, with 265,473 allocated to the local branch. This compact design is crucial for maintaining scalability. It is therefore insightful to examine the performance gains enabled by the learned non-locality. In Fig. 6a, we show ablation results by training the local branch only and compare it to the full model that includes the nonlocal module, both on the full training set of Table 1. The local model arguably provides the accuracy limit for meta-GGAs on the chemistry covered by GMTKN55, which is not that far from the accuracy of the parameterized meta-GGA B97M-V.⁷⁷ This ablation study is performed with settings that reduce computational demands, as described in Sec. B.3, with SCF fine-tuning limited to 1000 steps and evaluation on the representative subset Diet GMTKN55,⁷⁶ which was designed to approximate the WTMAD-2 metric on the full GMTKN55 dataset.

### 3.2 Skala’s accuracy improves systematically with training data

Figure 6b reports an ablation study on training data composition, which shows systematic improvement of Skala as we add more diverse chemistry in training. With the same settings as in the previous section (1000 SCF fine-tuning steps and evaluation on Diet GMTKN55), we find that if we train on MSR-ACC/TAE only (A), Skala can reach chemical accuracy on W4-17, while performing at low-tier GGA level on GMTKN55. If we train only on the publicly available data in Table 1, which we denote with B and which is composed of NCIAtlas, W4-CC, and the atomic datasets TOT, EA, IP, then the model performs very poorly, with low accuracy and large inter-seed variance. When we add the non-covalent interactions and atomic data in B to MSR-ACC/TAE, we see that Skala maintains the accuracy on W4-17 while improving dramatically on GMTKN55. Finally, its performance continues to improve systematically as we add the latest MSR-ACC training data, covering conformers, reactions, IPs and PAs, denoted by C.

***

### Image Start: Figure 5

**Image Description:** Figure 5 presents the performance of various functionals on the MSR-ACC/TAE25 holdout set. It consists of three parts: a bar chart showing Mean Absolute Errors (MAE), a histogram of atomization energies, and images of example molecules.

**Bar Chart (Left):**
This chart is titled "MAE on the MSR-ACC/TAE25 holdout set [kcal/mol]".
The horizontal axis represents the MAE, ranging from 0 to 30 kcal/mol.
Each row corresponds to a different functional or the label quality:
*   `revPBE`: MAE ≈ 6.70
*   `r²SCAN`: MAE ≈ 6.81
*   `B97M-V`: MAE ≈ 10.22 (the longest bar)
*   `B3LYP`: MAE ≈ 4.42
*   `M06-2X`: MAE ≈ 3.74
*   `ωB97X-V`: MAE ≈ 5.08
*   `ωB97M-V`: MAE ≈ 4.31
*   `Skala`: MAE ≈ 0.37 (a very short bar, indicating high accuracy)
*   `Label quality`: MAE ≈ 0.49 (This is the estimated error of the W1-F12 labels themselves compared to the more accurate W4 protocol).

**Histogram and Molecules (Right):**
Above the histogram are images of four example molecules from the holdout set, showing diverse and complex chemical structures.
Below the molecules is a histogram showing the distribution of atomization energies in the holdout set.
*   The horizontal axis is "Atomization energy (kcal/mol)," ranging from 200 to 1200.
*   The vertical axis represents the frequency count.
*   The distribution is unimodal, peaking around 600-700 kcal/mol, with a long tail extending to higher energies.

**Caption:** **Figure 5:** The MSR-ACC/TAE25 holdout set has the same distribution as part of our training set, but none of its molecules are used for training. The figure displays example molecules and the distribution of total atomization energies in this set. The table shows the errors of various functionals on the holdout set. The estimated quality of the W1-F12 labels used in MSR-ACC/TAE25 is computed as the error of W1-F12 against the more accurate W4 protocol on the single-reference subset of W4-17. The estimate is conservative because the W4-17 subset was created with a ~10% cutoff in %TAE[(T)], while MSR-ACC/TAE25 has a cutoff of 6% in %TAE[(T)]. All functionals, including Skala, were evaluated with a D3(BJ) correction, except for M06-2X which uses D3(0) and those with the VV10⁵³ correction, indicated with “-V”.

### Image End: Figure 5

***

### Image Start: Figure 6

**Image Description:** Figure 6 contains two scatter plots, (a) Model ablation and (b) Training data ablation, showing the performance of different versions of the Skala model. Both plots have "WTMAD-2 on Diet GMTKN55 (kcal/mol)" on the x-axis and "MAE on W4-17 (kcal/mol)" on the y-axis.

**(a) Model ablation:**
This plot compares the full Skala model with a version that only uses its local branch ("Local MLP").
*   The x-axis ranges from 0 to 8.
*   The y-axis ranges from 0.0 to 3.0.
*   There are two clusters of points (each cluster represents three models trained with different random seeds).
    *   **Skala (Blue 'x'):** Clustered at the bottom-left, with WTMAD-2 around 4 kcal/mol and MAE around 1.0 kcal/mol.
    *   **Local MLP (Red '+'):** Clustered higher and to the right, with WTMAD-2 around 5.5 kcal/mol and MAE around 1.7 kcal/mol.
This shows that including the non-local component significantly improves accuracy on both benchmarks.

**(b) Training data ablation:**
This plot shows how the model's accuracy changes as more diverse training data is added.
*   The x-axis ranges from 0 to 14.
*   The y-axis ranges from 2 to 20.
*   There are four sets of data points, connected by lines to show the progression:
    *   **A (Orange circles):** Trained on MSR-ACC/TAE only. The points are high on the WTMAD-2 axis (~12 kcal/mol) but low on the MAE axis (~2.5 kcal/mol).
    *   **B (Green squares):** Trained on public data (NCIAtlas, W4-CC, Atomic) only. The points are very high up, indicating poor performance (MAE > 15 kcal/mol) with high variance.
    *   **A+B (Red triangles):** Trained on the combination of A and B. Performance improves dramatically, especially on GMTKN55 (WTMAD-2 drops to ~5 kcal/mol).
    *   **A+B+C (Blue 'x'):** Trained on all data, including conformers, reactions, IPs, and PAs. This is the final model, showing the best performance with WTMAD-2 around 4 kcal/mol and MAE around 1.0 kcal/mol.

The plot clearly illustrates that adding more diverse data (from A to A+B to A+B+C) systematically improves the model's generalization and accuracy.

**Caption:** **Figure 6:** (a): Accuracy of Skala’s nonlocal architecture compared with its local branch only, trained on all of the data in Table 1. (b): Data composition ablation from Table 1: results of training Skala on A, MSR-ACC/TAE only, on B, the public data NCIAtlas and W4-CC plus the Atomic datasets only, on A + B, and further adding all the other MSR-ACC data C. In both ablations, for each setting we trained three models using different random seeds. SCF fine-tuning was limited to 1000 steps, and evaluation was performed on the smaller Diet GMTKN55.⁷⁶

### Image End: Figure 6

***

### 3.3 The emergence of learned exact constraints with training data

Exact constraints of the XC functional have been pivotal in guiding the approximations that made DFT practical for thousands of applications in chemistry and materials science.⁴⁸ Many are ingeniously built in by design,⁷,¹⁰ lending robustness to the functionals that include them. In Skala, we imposed only minimal constraints to maximize model flexibility, making it interesting to explore whether exact constraints can emerge from data.

As part of the same data ablation study of Fig. 6b, we tracked whether the model learns to satisfy the positivity of $T_c$,⁴⁷ the kinetic correlation component of $E_{xc}$. This constraint reflects the physical principle that correlation makes electrons move faster to avoid one another due to their Coulomb repulsion. In Fig. 7 we evaluate $T_c[\rho_{\gamma}]$ as a function of the scaling parameter $\gamma$, which rescales the density as $\rho_{\gamma}(r) = \gamma^3\rho(\gamma r)$, for all atoms from the Atomic TOT set in Table 1. We clearly observe that the constraint is violated when the model is trained only on MSR-ACC/TAE (A). In contrast, when the model is trained only on the public NCIAtlas, W4-CC, and Atomic datasets (B), the constraints are violated significantly less often. This is likely attributed to the presence of dissociation curves in NCIAtlas, which sample small configurational density variations that provide a training signal akin to the derivative term in $T_c[\rho_{\gamma}] = \gamma^2 \frac{d}{d\gamma} E_{xc}[\rho_{\gamma}] \vert_{\gamma=1}$. When trained on the combined (A + B), the model exhibits mixed performance. The benefit of the training set including the datasets in (B) is likely diluted when the TAE set (A) is included, given that dataset (A) contains a significantly larger number of reactions (almost 6 times larger) compared to (B). Once all MSR-ACC data is added to the training set, including conformers, reactions, IPs, and PAs, we observe a definite signal that the functional has learned to satisfy the physical constraint correctly, which is also reflected in the results for the final Skala model, trained with more compute. The emergence of Skala learning to satisfy this constraint for the largest composition of datasets likely stems from the fact that dataset C contains a sufficiently large proportion of data with relatively smaller density variations, such as those found in the MSR-ACC conformers and reactions datasets. For more detailed results, the reader is referred to Sec. E.5.

***

### Image Start: Figure 7

**Image Description:** Figure 7 is a multi-panel line plot showing the kinetic correlation component, $T_c[\rho_{\gamma}]$, as a function of the density scaling parameter $\gamma$. The plot aims to show how well different models satisfy the positivity constraint of $T_c$.

The figure consists of five columns of plots. Each column represents a different training data composition:
1.  **Trained on A:** MSR-ACC/TAE only.
2.  **Trained on B:** Public data only (NCIAtlas, W4-CC, Atomic).
3.  **Trained on A+B:** Combination of A and B.
4.  **Trained on A+B+C:** All data, including conformers, reactions, IPs, and PAs.
5.  **Final Model:** The final Skala model trained with more compute and full data.

Each panel shows several curves for different atoms from the Atomic TOT set, plotting $T_c$ vs. $\gamma$ from 0.5 to 1.5. The positivity constraint requires $T_c \ge 0$ across this range. The panels show that the fraction of curves violating the constraint decreases as more diverse data are included in training, with the Final Model showing the fewest violations.

**Caption:** **Figure 7:** Emergence of the positivity constraint $T_c \ge 0$ with increasing training data diversity and volume. We evaluate $T_c[\rho_{\gamma}]$ across atomic densities and track the fraction of violations for each training configuration.

### Image End: Figure 7
