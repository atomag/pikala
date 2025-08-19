## 6 Conclusion

We have presented a deep learning-based exchange-correlation functional, Skala, that marks a significant step forward in the long-standing quest for a general-purpose, chemically accurate, and computationally efficient density functional. By addressing the dual challenges of data scarcity and model design, we demonstrate that it is possible to learn non-local quantum mechanical effects from simple semi-local inputs, without sacrificing the favorable O(N³) scaling of semi-local DFT.

Our approach leverages a large, diverse high-accuracy dataset and a neural architecture capable of capturing non-locality in a scalable manner. The resulting functional achieves chemical accuracy on benchmark datasets for atomization energies of small molecules and performs competitively in terms of accuracy with state-of-the-art hybrid functionals across a broad range of main group chemistry, at the cost of only semi-local DFT. These results show that deep learning can break the traditional trade-off between accuracy and computational cost that has limited XC functional development for decades.

One of the key advantages of learning an XC functional — rather than a force field — from high-accuracy wavefunction data is that the KS framework inherently captures the dominant energy contributions needed to generalize across unseen elements and larger systems. The XC functional represents a smaller correction term, and by embedding basic properties into its design, Skala remains robust: it generalizes with high accuracy to most thermochemistry benchmark sets and, in the worst-case scenario, defaults to the performance of (potentially lower-tier) semi-local DFT. This makes learning an accurate XC functional a compelling strategy for transferring the accuracy of wavefunction methods from small systems to the medium-large ones accessible to DFT. In turn, the learned functional can be used to generate high-quality data for larger systems, enabling the training of force fields and other models. This creates a cascade of accuracy transfer across scales, with the potential to transform the predictive power of computational chemistry.

As we continue to expand the training dataset to encompass a broader range of chemical phenomena, we expect Skala to systematically improve in both accuracy and generality. A key challenge in this endeavor will be extending coverage to multi-reference and strongly correlated systems, where generating accurate reference data at scale remains an obstacle that will require new scientific and computational advances to overcome. Skala opens the door to a new generation of data-driven functionals that are both predictive and efficient, enabling transformative advances in computational chemistry, materials science, and molecular discovery.

### Code availability

Release of inference code and model weights is in preparation.

### Acknowledgments

We thank Maik Riechert, Hannes Schulz and Eray Inanc for supporting our engineering infrastructure and Kenji Takeda and the Microsoft Accelerator team for their crucial role in designing and executing our data generation campaign. Furthermore, we are grateful for feedback and support from Gregor Simm, Marwin Segler, Frank Noé, Jia Zhang, Bonnie Kruft, Rachel Howard, Rosa de Rosa and Bev Baker. We also thank Jan Gerit Brandenburg, Nicola Marzari and John P. Perdew for insightful feedback on an earlier version of this manuscript.

3D visualizations in this paper were rendered with Mitsuba 3.⁹⁷
