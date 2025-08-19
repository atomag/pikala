## 5 Computational cost of Skala

The computational cost of quantum chemistry methods is commonly expressed through its asymptotic scaling with system size, O(f(N)), a convention we have followed so far in this paper. In practice, the prefactors of that scaling can differ by orders of magnitude between methods, the cost can be dominated by other terms for smaller to medium-sized molecules, and the bottleneck for scaling may be memory rather than compute. Moreover, hardware-specific optimizations and algorithmic advances continue to lower these scalings in practice.

For all these reasons, although our architecture design ensures that Skala has the same asymptotic scaling as meta-GGA semi-local DFT, we have to empirically verify its prefactor and actual cost as system size increases. A relevant analogy to clarify why this is crucially important is the following. At the hybrid rung of Jacob’s ladder we find both global hybrids and local hybrids. For global hybrids, the XC functional contains a fixed fraction of exact exchange evaluated on the basis set, which can be made computationally efficient but lacks universality, as different systems often require different optimal fractions. In contrast, the more flexible local hybrids allow the fraction of exact exchange to be position-dependent, requiring the exchange to be evaluated on the grid. Although both have the same asymptotic scaling, the latter has a much larger prefactor, with basic implementations being even more expensive than the double hybrids of the next rung. Despite impressive progress over the last decade,⁸⁷⁻⁸⁹ less costly implementations of local hybrids are still very rare,⁹⁰ which has prevented their widespread use so far. A reasonable cost before any dedicated optimization is therefore essential for quick adoption of an XC functional in practical applications.

Figure 9 presents the computational runtimes of two non-optimized implementations of Skala: one GPU-based version integrated into Accelerated DFT,⁹¹ and one CPU-based version implemented in PySCF.⁷⁰ For the GPU-based implementation in Accelerated DFT, we clearly observe that after a modest prefactor for small systems, Skala’s cost becomes the same as the semi-local meta-GGA r²SCAN, at least 10 times lower than hybrid cost.⁹² The CPU-based implementation in PySCF shows a reasonable ~3–4 prefactor with respect to r²SCAN. Skala’s scaling here is also affected by a suboptimal interface with PySCF, which does not take full advantage of basis function screening when computing the features, resulting in higher computational overhead. Therefore, this second test provides a rather loose upper bound to Skala’s cost.

***

### Image Start: Figure 9

**Image Description:** Figure 9 shows the computational runtime of Skala and other functionals. It consists of two log-log plots on the left and images of four molecules on the right.

**Left Plots (Runtimes):**
The two plots show "Total runtime per SCF step (s)" on the y-axis versus "Number of orbitals" on the x-axis. Both axes are on a logarithmic scale. The plots show data points and fitted power law lines ($a \cdot N_{\text{orbitals}}^n$).

*   **Top-Left Plot (GPU Runtimes):**
    *   This plot is for GPU runtimes on NC24ADS A100 V4 hardware.
    *   Functionals shown:
        *   Skala (n = 1.91)
        *   r²SCAN (n = 2.01)
        *   M06-2X (n = 2.01)
    *   The lines for Skala and r²SCAN are nearly parallel and very close, indicating similar scaling and cost. The line for the hybrid functional M06-2X is significantly higher (about an order of magnitude more expensive) but has similar scaling.

*   **Bottom-Left Plot (CPU Runtimes):**
    *   This plot is for CPU runtimes on E32ADS V5 hardware.
    *   Functionals shown:
        *   Skala (n = 2.37)
        *   r²SCAN (n = 1.97)
        *   B97M-V (n = 1.80)
        *   M06-2X (n = 3.09)
        *   ωB97M-V (n = 2.49)
        *   DM21 (n = 2.51)
    *   The Skala line is slightly above the r²SCAN line, indicating a small prefactor cost. It is significantly faster than the hybrid functionals (M06-2X, ωB97M-V) and especially the ML-based local hybrid DM21, which is the most expensive. The fitted scaling exponents `n` vary more on the CPU.

**Right Images (Molecules):**
This section shows four example molecules used for the timing evaluations, with increasing size and number of orbitals.
*   Top-left: 907 orbitals [47 atoms]
*   Top-right: 2228 orbitals [113 atoms]
*   Bottom-left: 8448 orbitals [380 atoms]
*   Bottom-right: 19816 orbitals [910 atoms]
The molecules are complex organic structures, growing in size from a small molecule to a large assembly.

**Caption:** **Figure 9:** Left: Runtime for molecules with increasing molecular size. Calculations for GPU timings were performed on Azure NC24ADS V4 A100 virtual machines with Accelerated DFT,⁹¹ using def2-TZVP basis set with density fitting (RIJ) for the Coulomb integrals for all functionals and exact exchange integrals for all hybrid functionals, def2-universal-jkfit as auxiliary basis set, gm3 grid level for integrating the exchange-correlation energy, Treutler grid pruning and Mura-Knowles radial integration scheme. CPU timings were performed on Azure E32ADS V5 virtual machines with PySCF 2.7.0,⁷⁰ using def2-TZVP basis set, density fitting (RIJ) for the Coulomb integrals for all functionals, and density fitting (RIK) for exchange integrals for all hybrid functionals, def2-universal-jkfit as auxiliary basis set, grid level 2 for integrating the exchange-correlation energy, with Treutler-Ahlrichs radial integration scheme and NWChem grid pruning. Lines show fitted power laws $a N_{\text{orbitals}}^n$ disregarding offsets at smaller system sizes. The fitted power n is reported in the legend for each functional. Right: A sample of the molecules used for evaluating timings of Skala in Accelerated DFT and PySCF. The systems are collected from Grimme,⁹³ S30L,⁹⁴ HS13L,⁹⁵ and NCI16L.⁹⁶

### Image End: Figure 9

***

The take-home message of these results is that already a very basic, non-optimized implementation of Skala has a cost comparable to functionals routinely used in practical applications. To put this in perspective: going back to the comparison with local hybrids, a basic implementation of the DM21²¹ functional in PySCF has a computational cost more than 100 times higher than standard functionals, as shown in Fig. 9.

Empirical timings (from Fig. 9)

- GPU (Azure NC24ADS V4 A100; Accelerated DFT; def2‑TZVP; RIJ for Coulomb; def2‑universal‑jkfit; gm3 grid; Treutler pruning; Mura–Knowles radial):
  - Skala scaling exponent n ≈ 1.91; r²SCAN n ≈ 2.01; M06‑2X n ≈ 2.01.
  - Skala’s runtime closely tracks r²SCAN and is ≥10× faster than hybrids.
- CPU (Azure E32ADS V5; PySCF 2.7.0; def2‑TZVP; RIJ for Coulomb; RIK for exchange in hybrids; def2‑universal‑jkfit; grid level 2; Treutler–Ahlrichs radial; NWChem pruning):
  - Skala n ≈ 2.37; r²SCAN n ≈ 1.97; B97M‑V n ≈ 1.80; M06‑2X n ≈ 3.09; ωB97M‑V n ≈ 2.49; DM21 n ≈ 2.51.
  - Prefactor: Skala ≈3–4× r²SCAN on CPU (upper bound due to suboptimal PySCF interface for feature computation).

Takeaways

- Even non‑optimized Skala implementations are practical: meta‑GGA‑like scaling with a modest prefactor on CPU and parity with r²SCAN on GPU.
- Compared to local hybrids (e.g., DM21), Skala can be >100× cheaper in PySCF implementations.
