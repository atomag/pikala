## 1 Introduction

The energy of the electrons in molecules and materials serves as a glue between their atoms, determining the stability and properties of the chemical structure. Accurately computing the electron energy is therefore essential for predictive modeling across a broad spectrum of applications, including assessing whether a chemical reaction will proceed, whether a candidate drug molecule will bind to its target protein, whether a material is suitable for carbon capture, or if a flow battery can be optimized for renewable energy storage. Unfortunately, computing this energy amounts to solving the Schrödinger equation, whose cost scales exponentially with the number of electrons N. Density functional theory (DFT),¹ provides an exact reformulation that replaces the many-electron wavefunction with the much simpler electron density. Although exact in principle, one component of the total energy — the exchange-correlation (XC) functional — remains unknown and must be approximated in practical implementations. The role of the XC functional is to capture intricate quantum many-body interactions of electrons using only the electron density, making this a universal functional that has the same form for all molecules and materials. ²,³ Equipped with a formalism whose cost scales asymptotically as O(N³), and supported by practical functional approximations pioneered over several decades, ⁵⁻¹² DFT has become the computational workhorse in disciplines ranging from (bio)chemistry to catalysis to materials science.¹³ However, DFT users must still choose from among hundreds of XC functional approximations,¹¹,¹³,¹⁴ often relying on dedicated benchmark studies or experimental results to guide the choice for the application at hand. Crucially, current XC approximations still fall short of the accuracy required to predict experimental outcomes across a wide range of chemical systems and properties reliably.¹¹,¹³,¹⁴ Achieving this level of precision — commonly

---
*a* Work done during an internship at Microsoft Research AI for Science
*b* Current address: University of Geneva, Department of Computer Science
*c* Current address: Mila – Quebec AI Institute
---

***

### Image Start: Figure 1

**Image Description:** Figure 1 is a diagram illustrating "Jacob's ladder of density functional approximations," comparing traditional DFT methods with the proposed "Skala" method.

The diagram is structured like a flowchart. At the top left, a block labeled "Electron density from density matrix" points to a central process.

This central process is a box labeled "Extract grid features." Inside this box are five levels, representing different rungs of Jacob's ladder, each with increasing complexity and cost:
1.  **LDA:** only density
2.  **GGA:** with density gradient
3.  **meta-GGA:** with kinetic energy (Skala)
4.  **Local hybrid:** with local exchange
5.  **Hybrid:** Global exact exchange
6.  **Double hybrid:** MP2 correlation

From this box, an arrow points to a circular representation of "Density features on an integration grid," which shows a cloud of points around a central molecule-like structure.

From the grid representation, an arrow points to another box labeled "Process grid points." This box compares the "Typical" approach with the "Skala" approach:
*   **Typical:** Independently
*   **Skala:** With communication across points
*   **Typical:** Expression designed by hand
*   **Skala:** Neural network learned from data

An arrow from "Process grid points" points to the final output, labeled "$E_{XC} \rightarrow$ Energy."

A horizontal dashed line separates the first three rungs (LDA, GGA, meta-GGA) from the higher, more expensive rungs (Local hybrid, Hybrid, Double hybrid). An arrow from "Electron density from density matrix" bypasses the "Extract grid features" box and points directly to the higher rungs, indicating they use more direct wavefunction information.

At the very bottom, a box provides a summary of the other energy components calculated in a DFT simulation: "Hartree energy, Kohn Sham kinetic energy, electron-nuclear Coulomb potential, (optional) dispersion correction."

**Caption:** **Figure 1**: Jacob’s ladder of density functional approximations¹⁶ defines the rungs LDA, GGA and meta-GGA by expanding the set of semi-local features they extract from an electronic density matrix into a grid representation. The next rungs, hybrid and double hybrid extract more and more expensive wavefunction-based information directly from the density matrix. Skala departs from this ladder by extracting relatively cheap meta-GGA features, and instead gaining expressivity by learning non-local interactions between grid points at a manageable and controllable cost.

### Image End: Figure 1

***

known as *chemical accuracy* — typically demands errors below ~1 kcal/mol for processes involving making and breaking covalent chemical bonds.¹³ This means, for example, that in silico screening pipelines for molecule and material discovery often pass too many candidates to the lab, with a large fraction failing experimental verification. In addition, lower-cost methods such as force fields and property-guided generative models trained on DFT data inherit these same limitations. The search for a general-purpose XC functional that meets chemical accuracy has persisted for over 60 years and is sometimes referred to as “the pursuit of the divine functional”¹⁵ — a challenge with profound implications for accelerating scientific discovery.

The prevailing approach has been to handcraft functional forms based on a limited set of ingredients defined by the so-called Jacob’s ladder of DFT;¹⁶ see Fig. 1. Like its biblical namesake, it is intended to guide users toward the “heaven” of chemical accuracy. The ingredients at the lower rungs allow to retain the asymptotic O(N³) scaling of DFT, but amount to XC functionals that only use (semi-)local information such as the density, its gradient, the Laplacian and the Kohn-Sham kinetic energy density. However, it is well established that the exact XC functional exhibits non-local dependence on the density,³ and in practice lower-rung approximations yield only limited accuracy. To improve accuracy, researchers began introducing non-locality through wavefunction-like ingredients.⁸,⁹ While this approach enhances accuracy in many cases, it does not do so for all chemical problems, and it increases the computational complexity¹ to O(N⁴), O(N⁵) or higher, thereby defining the higher rungs of the ladder. The vast majority of XC functionals is built from this hierarchy of Jacob’s ladder ingredients. They differ primarily in how these ingredients are combined and the number of parameters involved. The focus on these ingredients is driven by their compatibility with exact constraints, offering a rigorous theoretical foundation for building functional approximations.

As in many other areas of science, machine learning (ML) has been explored as a promising approach for developing accurate XC functionals, revealing the challenges and subtleties of this complex learning problem.¹⁷ Yet, to date this has not led to a meaningful shift in the established accuracy-cost tradeoff, and no ML-based functional has seen widespread adoption. There are two interlinked reasons for this. First, high-level data for this complex learning problem are very scarce, as they must be generated using computationally intensive wavefunction methods that require specialized expertise to be used at scale. Second, confined to this low-data regime, the vast majority of efforts have been limited to feeding handcrafted features into machine learning models, whether based on Jacob’s ladder ingredients¹⁸⁻²² or newly designed descriptors.²³⁻²⁶ This approach mirrors machine learning strategies used in computer vision and speech recognition prior to the deep learning (DL) revolution, which may partly account for the limited impact observed so far. In the absence of sufficient data, the handful of efforts to move beyond handcrafted features — though promising — have remained focused on model systems or narrowly defined problems.²⁷⁻³¹

In this work, we present a key milestone toward a true deep learning solution to this long-standing scientific problem, addressing both the data scarcity challenge and several core machine learning challenges. Our initial focus is on the total atomization energy (TAE) — the energy required to dissociate a molecule into its constituent

---
¹We express computational cost using the standard asymptotic scaling with system size, O(f(N)). In practice, however, actual performance depends on algorithmic speedups, hardware optimizations, and prefactors. Therefore, in Sec. 5, we empirically compare the cost of Skala with that of other functionals.
---

atoms — as it represents one of the most fundamental and challenging thermodynamic properties for electronic structure methods.³²⁻³⁴ From atomization energies, many other thermodynamic properties in complex chemical transformations involving multiple bond rearrangements can be predicted. Using an efficient wavefunction-based protocol with an accuracy of within 1 kcal/mol relative to experiments, we have generated a highly diverse training set of approximately 80k TAEs, at least two orders of magnitude larger than existing datasets of comparable accuracy.³⁵ We designed a neural network architecture that enables learning data-driven non-local representations essential for chemically accurate XC functionals, using only simple semi-local input features. The result is the Skala functional that reaches chemical accuracy on a well-established benchmark set for atomization energies. With modest additional training data covering properties beyond TAEs, Skala also reaches an accuracy competitive with the leading more computationally expensive hybrid rung functionals across general main group chemistry. Importantly, this is achieved with a scalable neural network design that allows us to retain the asymptotic complexity of semi-local DFT, and which naturally supports GPU acceleration. To further assess its practical utility, we demonstrate that Skala can make reliable predictions for equilibrium geometries and dipole moments. Moreover, while we impose only a minimal set of exact constraints through Skala’s model design, we find that adherence to additional exact constraints emerges as more data is added to the training set. Together, these capabilities make the Skala functional already suitable for practical use. As we continue to generate large amounts of data to cover different portions of chemical space, Skala is poised to systematically improve its accuracy. The implications are far-reaching: making DFT fully predictive removes a fundamental bottleneck in shifting the center of gravity from laboratory-based experimentation to in silico discovery — spanning fields from drug and materials design to batteries and sustainable fertilizers.
