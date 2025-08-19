# Accurate and scalable exchange-correlation with deep learning

Giulia Luise¹†, Chin-Wei Huang¹†, Thijs Vogels¹†, Derk P. Kooi¹†, Sebastian Ehlert¹†, Stephanie Lanius¹, Klaas J. H. Giesbertz¹, Amir Karton¹’², Deniz Gunceler¹, Megan Stanley¹, Wessel P. Bruinsma¹, Lin Huang¹, Xinran Wei¹, José Garrido Torres¹, Abylay Katbashev¹, Bálint Máté¹’ª, Sékou-Oumar Kaba¹’b, Roberto Sordillo¹, Yingrong Chen³, David B. Williams-Young³, Christopher M. Bishop¹, Jan Hermann¹*, Rianne van den Berg¹*, Paola Gori-Giorgi¹*

†These authors contributed equally and are ordered randomly.

¹ Microsoft Research, AI for Science
² University of New England, School of Science and Technology
³ Microsoft Quantum

\*{pgorigiorgi,rvandenberg,jan.hermann}\@microsoft.com

**Abstract** Density Functional Theory (DFT) is the most widely used electronic structure method for predicting the properties of molecules and materials. Although DFT is, in principle, an exact reformulation of the Schrödinger equation, practical applications rely on approximations to the unknown exchange-correlation (XC) functional. Most existing XC functionals are constructed using a limited set of increasingly complex, hand-crafted features that improve accuracy at the expense of computational efficiency. Yet, no current approximation achieves the accuracy and generality for predictive modeling of laboratory experiments at chemical accuracy — typically defined as errors below 1 kcal/mol. In this work, we present Skala, a modern deep learning-based XC functional that bypasses expensive hand-designed features by learning representations directly from data. Skala achieves chemical accuracy for atomization energies of small molecules while retaining the computational efficiency typical of semi-local DFT. This performance is enabled by training on an unprecedented volume of high-accuracy reference data generated using computationally intensive wavefunction-based methods. Notably, Skala systematically improves with additional training data covering diverse chemistry. By incorporating a modest amount of additional high-accuracy data tailored to chemistry beyond atomization energies, Skala achieves accuracy competitive with the best-performing hybrid functionals across general main group chemistry, at the cost of semi-local DFT. As the training dataset continues to expand, Skala is poised to further enhance the predictive power of first-principles simulations.

