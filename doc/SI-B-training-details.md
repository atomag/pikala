### B.1 Training objective

The objective of training is regression loss for reaction energy prediction, which linearly combines molecular total energies. The total energy of a molecule M is computed as

$$
E_{\text{tot}}[M] = E_{\text{tot-xc}}[M] + E_{xc}^{\theta}[\rho]
\quad(26)
$$

where $E_{\text{tot-xc}}$ is the total energy minus the exchange-correlation component, calculated using the B3LYP functional.⁸,⁴⁵ This is precomputed. Notably, this quantity contains the D3 dispersion energy. We calculate the reaction energy as a weighted sum of the stoichiometric coefficients $\{c_M\}$ for a reaction

$$
\Delta E = \sum_M c_M E_{\text{tot}}[M].
\quad(27)
$$

The final loss is then defined as a weighted mean squared error

$$
\mathbb{E} \left[ \frac{|\Delta E - \Delta E^{\text{ref}}|^2}{0.001 + |\Delta E^{\text{ref}}|} \right]
\quad(28)
$$

where the expectation is taken over all reactions, sampled uniformly, and $\Delta E^{\text{ref}}$ are the reference reaction energies.

### B.2 Parameter initialization

The weights of the local parts of the network are initialized according to the Xavier initialization scheme¹¹⁰ using uniform distribution and the biases are set to 0. The parameters of the non-local layer are initialized with a modified Xavier scheme which also takes into account that tensor features of the same order share weights.¹¹¹

### B.3 Optimization

Models trained in this paper were all optimized with the Adafactor optimizer.¹¹² We built on top of the implementation in the Hugging Face Transformers library¹¹³ with adaptive LR using root-mean-square (RMS) scaling. We replaced the original global learning rate scaling of $1/\sqrt{\text{step}}$ with a cosine schedule, defined as

$$
\text{lr} \leftarrow \begin{cases} \text{max\_lr} \times \frac{\text{step}}{\text{warmup\_time}}, & \text{if step} \le \text{warmup\_time} \\ \text{max\_lr} \times \frac{1}{2} \left( 1 + \cos \left( \pi \frac{\text{step} - \text{warmup\_time}}{\text{num\_steps} - \text{warmup\_time}} \right) \right), & \text{otherwise.} \end{cases}
\quad(29)
$$

Optimizer hyperparameters are summarized in Table 3. When training Skala, we found the Adafactor optimizer to outperform other popular optimizers such as AdamW or Nesterov SGD.

All ablation runs were done on 4 A100 GPUs, amounting to a total minibatch size of 4, in a distributed data parallel manner (one reaction per GPU). All models were trained for 500k steps. The final Skala functional was trained on 16 A100 GPUs with an effective batch size of 16 reactions per training iteration.

**Table 3:** Parameters of Adafactor optimizer

| Hyperparameter | Value |
| :--- | :--- |
| Maximum learning rate | 0.01 |
| Warmup time | 50,000 |
| Num. steps | 500,000 |
| Clipping threshold | 1.0 |
| Scale parameter | True |

Furthermore, we perform uniform model weight averaging over a window size of 10,000 iterations to improve convergence.

### B.4 Self-consistent fine-tuning

Empirically, we find the functionals trained on B3LYP features already yield decent performance when evaluated self-consistently, but sometimes there can be a gap in their predictive power compared to evaluating on B3LYP densities. To reduce this gap, we introduce a self-consistent fine-tuning strategy to transfer the predictive performance.

Concretely, recall that to evaluate the functional we solve the following minimization problem

$$
E_{\text{tot}} = \min_C E_{\text{tot}}^{\theta}[C]
\quad(30)
$$

with C being a $B \times N$ matrix (B and N stand for the number of basis functions and number of electrons) with orthonormal columns, representing the occupied orbitals. By the envelope theorem (the first-order stationarity condition), we have that

$$
\nabla_{\theta} E_{\text{tot}} = \nabla_{\theta} E_{\text{tot}}^{\theta}[C^*]
\quad(31)
$$

where $C^* = \arg\min_C E_{\text{tot}}^{\theta}[C]$. That is, to make proper model updates, we simply need to train on the ground state density matrices found self-consistently or via any minimization procedure. Therefore, at the fine-tuning stage, we take the model weights trained previously and fine-tune on self-consistent densities produced by the model itself. We use the same weighted loss as in Eq. (28). We reinitialize the optimizer state, use a constant global learning rate of 0.0005, and enable automatic RMS learning rate scaling and RMS gradient clipping. We fine-tune with a minibatch size of 1 on 1 A100 GPU for 1,000 steps in the ablation experiments and for 6,500 steps for the final checkpoint, monitoring the density error as explained in Sec. 4.1 of the main paper.

To produce self-consistent densities, we resort to a simpler SCF procedure: we use the PySCF loop along with DIIS on the latest 8 updates. We use the Treutler-Ahlrichs radial grids and grid level 3 for integration. Densities are represented in the def2-QZVP basis set.¹¹⁴ We set the density threshold to be $10^{-8}$, and discard grid points with initial density values lower than the threshold. Density fitting is enabled. The procedure starts from the MINAO initial guess and runs until energy change is lower than $5 \cdot 10^{-6} E_h$ and orbital gradient norm is smaller than $1 \cdot 10^{-3} E_h$. The algorithm is terminated after 40 steps if not converged. During training, we first attempt to converge all the molecules in a reaction. If any molecule does not meet the convergence criteria, we discard the reaction altogether and try a new one until all the molecules in the reaction converge.
