## A Modeling the exchange-correlation functional

In this section we summarize how we model the exchange-correlation functional. We describe the input features and the architecture.

### A.1 In theory

The foundation of DFT is built on the insight that the ground-state energy of a many-electron system can, in principle, be expressed as a functional of the electron density alone. As explained in Sec. 2 in the main body of the paper, such functional of the electron density has an unknown component, the exchange-correlation part. Following the Kohn-Sham formalism,⁴ the ground-state energy of a many-electron system in a static potential v can be written as

$$
E = \min_{\rho} E_{\text{tot}}[\rho], \quad E_{\text{tot}}[\rho] = \int v(r)\rho(r)dr + \frac{1}{2} \iint \frac{\rho(r)\rho(r')}{|r-r'|}drdr' + T_s[\rho] + E_{xc}[\rho],
\quad(2)
$$

where $v(r)$ in the first term is the external potential due to the nuclei, the second term is the Hartree electrostatic energy, $T_s[\rho]$ is the kinetic energy of a system of non-interacting electrons with density $\rho$ and $E_{xc}[\rho]$ is the exchange-correlation energy of an interacting system with density $\rho$.⁴ The expression of $E_{xc}$ is unknown and the central challenge becomes then to find an accurate description for it. $E_{xc}$ is a functional of the electron density, meaning that we can define it as $E_{xc}: L^1(\mathbb{R}^3) \rightarrow \mathbb{R}$. $E_{xc}$ takes a density $\rho$ as input and it outputs a scalar $E_{xc}[\rho]$. There exists many different ways to produce an approximation. Many ML and traditional functionals represent the $E_{xc}$ as an integral of an energy density, as follows:

$$
E_{xc}[\rho] = -\frac{3}{4}\left(\frac{6}{\pi}\right)^{\frac{1}{3}} \int (\rho^{(\uparrow)}(r)^{4/3} + \rho^{(\downarrow)}(r)^{4/3}) f_{\theta}[x[\rho]](r) dr,
\quad(3)
$$

where $f_{\theta}$ is a learnable function of a set of features $x[\rho]$ called the enhancement factor. When $f_{\theta}=1$, the remaining terms reduce to the Local Density Approximation (LDA) exchange functional.⁹⁸ In Skala, the enhancement factor $f_{\theta}$ is parameterized by a deep neural network, whose architecture is explained in detail in Sec. A.3. This particular form of $E_{xc}$, written as a learnable enhancement factor times the LDA exchange energy density, is mainly designed to make it easier to enforce properties that the exact $E_{xc}$ functional is known to satisfy, such as the high-density uniform coordinate scaling, size consistency, and the Lieb-Oxford lower bound.⁴⁹

### A.2 In practice

Theoretically, the density $\rho$ is a function $\mathbb{R}^3 \rightarrow \mathbb{R}$. However, in practice, we work with a discretized version. Similar to Ref. 18–22, we choose to discretize the density features by evaluating them on a set of points $\{r_i \in \mathbb{R}^3, i = 1, ..., G\}$ that are defined by a classical integration grid. An integration grid is a set of points $r_i \in \mathbb{R}^3$ (effectively, a point cloud in $\mathbb{R}^3$) and associated weights $w_i \in \mathbb{R}$ used to numerically approximate spatial integrals, such as the exchange-correlation energy and its potential. We refer to Ref. 99–101 for details on such integration grids. This representation of the density evaluated on a point cloud in $\mathbb{R}^3$ has the advantage of being independent of the basis set.

Following the discretization, $E_{xc}$ is therefore approximated as

$$
E_{xc}[\rho] \approx -\frac{3}{4}\left(\frac{6}{\pi}\right)^{\frac{1}{3}} \sum_{i=1}^{G} (\rho^{(\uparrow)}(r_i)^{4/3} + \rho^{(\downarrow)}(r_i)^{4/3}) f_{\theta}[x[\rho]](r_i)w_i.
\quad(4)
$$

In our setting, we pick the following set of features $x[\rho]$:

$$
x[\rho](r_i) = [\rho^{(\uparrow)}(r_i), \rho^{(\downarrow)}(r_i), ||\nabla\rho^{(\uparrow)}(r_i)||^2, ||\nabla\rho^{(\downarrow)}(r_i)||^2, \tau^{(\uparrow)}(r_i), \tau^{(\downarrow)}(r_i), ||\nabla\rho^{(\uparrow)}(r_i) + \nabla\rho^{(\downarrow)}(r_i)||^2],
\quad(5)
$$

where $\tau$ denotes the Kohn-Sham kinetic energy density and the $\uparrow$ and $\downarrow$ denote the two spin channels. Such features are standard semi-local features used in meta-GGA functionals.¹⁶ Effectively, the input $x[\rho]$ of the neural network is then a tensor in $\mathbb{R}^{G \times 7}$, where G typically depends on system size. These input features are called semi-local, because they only collect information at each given grid point. It is known that the exact functional cannot be captured with an enhancement factor that is just a function of semi-local features. It must also have a non-local dependence on the density.

Analyzing the expression of the enhancement factor $f_{\theta}[x(\rho)]$, it is clear that there are two separate strategies to incorporate such non-local information on the density $\rho$:

*   including extra hand-designed features in the set $x[\rho]$ that capture in each grid point information from density features at other distant points, as it is done by adding exchange-like features²¹ or convolved features;²³,²⁴ this is in the spirit of climbing Jacob’s ladder.
*   keeping the set of features as in Eq. (5) and allowing the model $f_{\theta}$ to learn longer range dependencies and mix information across different points.

We take on the second approach, which is a step away from traditional DFT approaches built on Jacob’s ladder or other hand-designed features and gears towards inferring non-locality through data and the model. Among non-local effects, dispersion is very long-range and traditional functionals do not model it directly. Instead, post-correction is typically applied. As we train on B3LYP densities, we train with its D3 correction⁵⁵,⁵⁶ as part of the total energy, and focus on learning the other shorter-range non-local effects.

### A.3 Neural network architecture

In this section, we give an overview of the functional architecture used to parameterize the enhancement factor $f_{\theta}$ in Eq. (3). We work with features on a finite grid, and use subscripts i, j, and k to refer to specific coordinates. For example, $\rho_i$ is the density feature evaluated on grid point $r_i$, i.e. $\rho(r_i)$. The 7 semi-local features introduced in Eq. (5) are first processed as follows:

$$
x_i^{(\uparrow, \downarrow)} = \log \left( [\rho_i^{(\uparrow)}, \rho_i^{(\downarrow)}, ||\nabla\rho_i^{(\uparrow)}||^2, ||\nabla\rho_i^{(\downarrow)}||^2, \tau_i^{(\uparrow)}, \tau_i^{(\downarrow)}, ||\nabla\rho_i^{(\uparrow)} + \nabla\rho_i^{(\downarrow)}||^2] + \epsilon \right)
\quad(6)
$$

where the arrows refer to the respective spin channels, $(\uparrow, \downarrow)$ in $x_i$ emphasizes the ordering of the spin in the input vector and $\epsilon$ is a small constant to ensure numerical stability that in our setting is equal to $10^{-5}$.

Our architecture is mainly comprised of three parts.

**Part one.** The first part is an input representation extractor

$$
f_{\text{repr}}(x) = \sigma(W_2 \sigma(W_1 x + b_1) + b_2),
\quad(7)
$$

where $W_1$ and $b_1$ represent the first linear layer that projects the input vector $x$ onto a higher dimensional space $\mathbb{R}^{D_{\text{hid}}}$, followed by a Swish activation function¹⁰² $\sigma$ and another fully-connected layer with parameters $W_2$ and $b_2$. We evaluate the representation model twice on each grid point, changing the ordering of the spin channels in the input features, and then average the two, in order to obtain a feature vector that is invariant to the ordering of spin channels:

$$
h_i = \frac{f_{\text{repr}}(x_i^{(\uparrow, \downarrow)}) + f_{\text{repr}}(x_i^{(\downarrow, \uparrow)})}{2}
\quad(8)
$$

**Part two.** The second part processes these features via a non-local layer and obtain a $D_{\text{nonl}}$-dimensional non-local feature:

$$
h_{\text{nonl},i} = f_{\text{nonl}}(h_i, \{R_j\})
\quad(9)
$$

where $\{R_j\}$ is a set of assisting coordinates used. We will elaborate on the choice of $\{R_j\}$ and the precise structure of $f_{\text{nonl}}$ in detail in Sec. A.4.

**Part three.** The third component of the architecture is an output model concatenating $h_i$ and $h_{\text{nonl},i}$ and mapping it through another MLP to produce the enhancement factor

$$
h_{\text{enh},i} = \sigma_{\text{out}}(W_6 \cdots \sigma(W_3[h_i, h_{\text{nonl},i}] + b_3) \cdots + b_6).
\quad(10)
$$

Here $W_3$ is a $D_{\text{hid}} \times (D_{\text{hid}} + D_{\text{nonl}})$ matrix, $W_4$ and $W_5$ are both $D_{\text{hid}} \times $D_{\text{hid}}$, and $W_6$ is $1 \times D_{\text{hid}}$, mapping to a scalar. The biases are all conformable to their corresponding weights. The last activation function of the output model is a scaled sigmoid function centered around one: $\sigma_{\text{out}}(x) = \frac{2}{1+\exp(-x/2)}$. This ensures if the logit is close to zero, the final integration is close to the LDA exchange, as we multiply the enhancement factor with the LDA exchange energy density to obtain the final exchange-correlation energy

$$
E_{xc}[\rho] = -\frac{3}{4}\left(\frac{6}{\pi}\right)^{\frac{1}{3}} \sum_{i=1}^G h_{\text{enh},i} (\rho_i^{(\uparrow)4/3} + \rho_i^{(\downarrow)4/3}) w_i
\quad(11)
$$

where $w_i$ is the integration grid weight. The $f_{\theta}[x[\rho]](r_i)$ in Eq. (4) is then $h_{\text{enh},i}$ and the parameters $\theta$ denote all the learnable parameters in the architecture described above.

In all our experiments, we set $D_{\text{hid}} = 256$ and $D_{\text{nonl}} = 16$.

### A.4 Non-local interaction through coarse points

In this section we expand on the structure of the non-local layer, sketched in Eq. (9). Due to the large number of integration grid points, it is computationally prohibitive to let all the grid points communicate with each other. In this section, we introduce a mechanism to pass on non-local information with the aid of some chosen helper nodes referred to as coarse points. The information coarsening step is akin to accumulating multipole moments. We will discuss this relation formally in the next section.

There are two sets of points that play a role in the exchange of non-local information: the set of points of the integration grid (the same ones on which we evaluate the input features) and the set of coarse points that are used as helpers. We use the term “downsampling” to refer to the operations that send messages from the integration grid points to the coarse points, which reduces the dimensionality. We call it “upsampling” when sending messages back from the coarse points to the integration grid points, which increases the dimensionality.

**Pre-downsampling transform:** As the non-local interaction is the computational bottleneck, we first project the local features onto a lower-dimensional vector which is cheaper to manipulate. We define

$$
h_{\text{pre-down},i} = \sigma(W_{\text{pre-down}}h_i + b_{\text{pre-down}}),
\quad(12)
$$

where the weight $W_{\text{pre-down}}$ is $D_{\text{nonl}} \times D_{\text{hid}}$. We maintain the dimensionality $D_{\text{hid}} = 16$ throughout the non-local component.

**Downsampling:** Let $R_j$ be the coordinates of a coarse point. We define the coarsened feature of order $l$ in the c’s channel as a $2l + 1$-dimensional vector

$$
H_{jlc} = \sum_{k, c'} \phi_c(||r_{jk}||) Y_l(\hat{r}_{jk}) \sum_{c'} W_{\text{down},lcc'} h_{\text{pre-down},kc'} w_k
\quad(13)
$$

where $r_{jk} = R_j - r_k$, $\hat{r} = r/||r||$, $Y_l$ are the spherical harmonics, and $\phi_c$ is a radial basis function described in Eq. (18). $R_j$ is a coarse point on which we summarize the local density features. In practice, we choose them to be located at the atomic centers, and let j be the atomic index. This expansion first projects the local scalar feature $h_{\text{pre-down},kc'}$ onto the product basis $Y_l\phi_c$ (with a learnable weight per tensor order l, which mixes the channels), and is followed by an aggregation step that sums up the messages sent by all integration grid points k to the coarse point j. The resulting feature $H_{jlc}$ is a feature on the coarse point j which transforms equivariantly according to the rotation of the input grid points and coarse points. The spherical tensor order $l$ ranges from 0 to $l_{\text{max}}$. We use $l_{\text{max}} = 3$ in the paper.

**Upsampling:** Next, we send the message back from the coarse points to the integration grid points via

$$
h'_{ic} = \sum_{j,l} \sum_{c'} \phi_c(||r_{ij}||) \langle Y_l(\hat{r}_{ij}), \sum_{c'} W_{\text{up},lcc'} H_{jlc'} \rangle \pi_{ij}
\quad(14)
$$

where again $r_{ij} = r_i - R_j$ and $\pi_{ij}$ is defined as follows:

$$
\pi_{ij} = \frac{\beta(r_{ij}, r_{\text{max}})}{\sum_{j'} \beta(r_{ij'}, r_{\text{max}}) + 0.1},
\quad(15)
$$

with $\beta(r, r_{\text{max}}) : \mathbb{R} \rightarrow \mathbb{R}$ being a function that smoothly turns off interactions beyond a certain cutoff. In $\beta(r, r_{\text{max}})$, the input r is first divided by the cutoff $r_{\text{max}}$, clamped to the interval and then processed through the following piecewise function:

$$
\begin{cases} 1 - 2r^2, & \text{if } r < 0.5 \\
2r^2 - 4r + 2 & \text{if } r \ge 0.5. \end{cases}
\quad(16)
$$

**Post-upsampling transform:** After the message is sent back, we postprocess it with

$$
h_{\text{post-up},i} = \sigma(W_{\text{post-up}}h'_i + b_{\text{post-up}}) \quad \text{and} \quad h_{\text{nonl},i} = \exp(-\rho_i)h_{\text{post-up},i}
\quad(17)
$$

where $W_{\text{post-up}}$ is $D_{\text{nonl}} \times D_{\text{nonl}}$ and $\exp(-\rho_i)$ is imposed to suppress non-local effects on grid points with higher density values, such as regions near the nuclei, as an inductive bias.

**Radial basis function:** We use the following second-moment Gaussian radial basis function in the message passing involved in down- and up-sampling

$$
\phi_c(r) = \frac{r^2}{\text{dim} \cdot (2s_c^2)^{3/2}} \exp\left(-\frac{r^2}{2s_c^2}\right) \phi_{\text{env}}(r)
\quad(18)
$$

where dim = 3 and $s_c$ are 16 different scale coefficients evenly spaced between 0.3023 $a_0$ and 2.192 $a_0$, chosen such that two standard deviations of the Gaussians would reach the smallest and largest covalent radius estimates from Pyykko and Atsumi.¹⁰³ The squared term $r^2$ is chosen to suppress the influence of the near-core features, so that the learned coarsened features focus more on the bonding area. The polynomial envelope function $\phi_{\text{env}}$ is taken from Gasteiger et al.⁵⁷ and defined as

$$
\phi_{\text{env}}(r) = 1 - \frac{1}{2} \left(\frac{r}{r_{\text{max}}}\right)^p \left( (p+1)\left(1 - \frac{r}{r_{\text{max}}}\right) - 2p\left(\frac{r}{r_{\text{max}}} - 1\right) + 2 \right)
\quad(19)
$$

for $0 \le r \le r_{\text{max}}$, and smoothly extends to 0 for $r > r_{\text{max}}$. We use polynomial degree p = 8 and cutoff radius $r_{\text{max}} = 5.0$ Bohrs. The envelope function ensures the non-local interaction is finite. This entails that for densities represented using the standard atomic grids, the model scales linearly in number of atoms for systems with atomic distances lower bounded by any given strictly positive constant.

### A.5 Intuition on the structure of the non-local layer

This section is meant as a theoretical motivation for the structure of the non-local component of our functional. The main role of the non-local component is to capture interactions between features at different grid points, through helper nodes called coarse points. We provide an intuition about:

1.  how the non-local layer has the ability to approximate non-local interactions independent of the coarse points chosen for computational convenience;
2.  how the expressivity of our functional could be systematically increased to approximate arbitrary target functional to any desired accuracy.

We consider $(\{\phi_c, Y_l^m\})$ a basis set of $L^2(\mathbb{R}^3)$. We take two copies of it, indexed by $(c, l, m)$ and $(c', l', m')$ and consider a product basis of $L^2(\mathbb{R}^3 \times \mathbb{R}^3)$. A given function $\kappa \in L^2(\mathbb{R}^3 \times \mathbb{R}^3)$ that is globally rotationally invariant can be cast as a low-rank expansion in this product basis:

$$
\kappa(r_i, r_k) = \sum_{c,l} \phi_c(||r_i||) \langle Y_l(\hat{r}_i), \sum_{c'} C_{c,l,c'} \phi_{c'}(||r_k||)Y_l(\hat{r}_k) \rangle,
\quad(20)
$$

where $C_{c,l,c'}$ is a set of coefficients that depend on the function $\kappa$ and the basis chosen and $Y_l$ is a vector that contains $Y_l^m$ for $-l \le m \le l$. Using this expression, a convolved feature $h$ of the form

$$
\tilde{h}(r_i) := \int \tilde{h}(r_k) \kappa(r_i, r_k) dr_k
$$

can be written as

$$
h(r_i) = \sum_{c,l} \phi_c(||r_i||) \langle Y_l(\hat{r}_i), \sum_{c'} C_{c,l,c'} \int \tilde{h}(r_k) \phi_{c'}(||r_k||)Y_l(\hat{r}_k) dr_k \rangle.
\quad(21)
$$

We can now draw a parallel between this expression and the structure of the non-local layer, which shows that our non-local layer can approximate two-body interactions between features on the grid. Combining the downsampling, upsampling and post-upsampling parts described in Eqs. (13), (14), and (17), we obtain the following expression with some rearrangement

$$
h_{\text{post-up},i} = \sigma(W_{\text{post-up}} h'_i + b_{\text{post-up}})
\quad(22)
$$

$$
h'_{ic} = \sum_{j,l} \phi_c(||r_{ij}||) \langle Y_l(\hat{r}_{ij}), \sum_{c'} W_{\text{up},lcc'} \sum_k \phi_{c'}(||r_{jk}||)Y_l(\hat{r}_{jk}) \tilde{h}_{kc'} w_k \rangle \pi_{ij},
\quad(23)
$$

where we redefined part of the downsampled $H_{jlc}$ in Eq. (13) as $\tilde{h}_{kc'}$ to make the dependence on $\phi_{c'}$ and $Y_l$ more explicit. The $\sum_k$ approximates the integral in Eq. (21).

Comparing the expressions of $h_{\text{post-up},i}$ in Eq. (23) and $h(r_i)$ in Eq. (21), we note a similar pattern. In our case, the coefficients $C_{c,l,c'}$ are part of the learnable parameters, the function $\tilde{h}$ also has a learnable component. Moreover, rather than expanding around the origin, we expand around a set of coarse points $R_j$ and then “average” the contributions. In theory, one can expand around any position, but the fidelity of the approximation with a finite basis may depend on the choice. As atomic density features are expected to be symmetric around the atomic centers, atomic centers are a natural choice for the expansion. The final aggregation on c in Eq. (21) in our case is generalized by the linear mixing with weights $W_{\text{post-up}}$.

We now provide the result that was taken for granted at the beginning of the discussion:
**Theorem 1.** Let $\kappa$ be a function in $L^2(\mathbb{R}^3 \times \mathbb{R}^3)$ capturing the 2-body interaction between 3D coordinates $r_1$ and $r_2$. We assume $\kappa$ is globally rotationally invariant, that is for any $Q \in SO(3)$, we have

$$
\kappa(Qr_1, Qr_2) = \kappa(r_1, r_2).
\quad(24)
$$

Assume $\{\phi_c, Y_l^m\}$ is a basis set of $L^2(\mathbb{R}^3)$ and we consider 2 copies of it, indexed by $(c_1, l_1, m_1)$ and $(c_2, l_2, m_2)$ to form a product basis of $L^2(\mathbb{R}^3 \times \mathbb{R}^3)$. Then we can expand $\kappa$ around the origin as follows:

$$
\kappa(r_1, r_2) = \sum_{c_1,l} \phi_{c_1}(||r_1||) \langle Y_l(\hat{r}_1), \sum_{c_2} C_{c_1,l,c_2} \phi_{c_2}(||r_2||) Y_l(\hat{r}_2) \rangle
\quad(25)
$$

where $C_{c_1,l,c_2}$ is a set of coefficients that depend on $\kappa$ and the basis set chosen and $Y_l$ is the vector form of $Y_l^m$ for $-l \le m \le l$.

**Proof.** By the Hilbert space structure of $L^2(\mathbb{R}^3 \times \mathbb{R}^3)$, we can decompose $\kappa$ as

$$
\kappa(r_1, r_2) = \sum_{\substack{c_1, l_1, m_1 \\ c_2, l_2, m_2}} C_{c_1, l_1, m_1, c_2, l_2, m_2} \prod_{i=1}^2 \phi_{c_i}(||r_i||) Y_{l_i}^{m_i}(\hat{r}_i).
$$

for a certain set of coefficients $C_{c_1, l_1, m_1, c_2, l_2, m_2}$, where $-l_1 \le m_1 \le l_1$ and $-l_2 \le m_2 \le l_2$. Using the rotational invariance property, we have

$$
\kappa(r_1, r_2) = \int \kappa(Qr_1, Qr_2) dQ = \sum_{\substack{c_1, l_1, m_1 \\ c_2, l_2, m_2}} C_{c_1, l_1, m_1, c_2, l_2, m_2} \prod_{i=1}^2 \phi_{c_i}(||r_i||) \int \prod_{j=1}^2 Y_{l_j}^{m_j}(Q\hat{r}_j) dQ
$$

where dQ denotes the uniform measure over SO(3). Using the equivariance property of spherical harmonics (Lemma 11 in Dusson et al.⁵⁸), we obtain

$$
\kappa(r_1, r_2) = \sum_{\substack{c_1, l_1, m_1 \\ c_2, l_2, m_2}} C_{c_1, l_1, m_1, c_2, l_2, m_2} \prod_{i=1}^2 \phi_{c_i}(||r_i||) \int \prod_{j=1}^2 \sum_{k_j=-l_j}^{l_j} Y_{l_j}^{k_j}(\hat{r}_j) D_{k_j m_j}^{l_j}(Q) dQ
$$

$$
= \sum_{\substack{c_1, l_1, m_1 \\ c_2, l_2, m_2}} C_{c_1, l_1, m_1, c_2, l_2, m_2} \prod_{i=1}^2 \phi_{c_i}(||r_i||) \sum_{k_1, k_2} \prod_{j=1}^2 Y_{l_j}^{k_j}(\hat{r}_j) \int D_{k_2 m_2}^{l_2}(Q) D_{k_1 m_1}^{l_1}(Q) dQ,
$$

where $D_{km}^l$ are the Wigner D-matrices. Using Eq. (2) in Lemma 4.11.1 in Varshalovich et al.¹⁰⁴, we evaluate the integral of the product of Wigner matrices to be $\delta_{l_1, l_2} \delta_{m_1, -m_2} \delta_{k_1, -k_2}$, up to some constants will be absorbed into the coefficients C without renaming. Hence, we can reduce the indices to just $c_1, c_2, l, m,$ and $k$ and obtain

$$
\kappa(r_1, r_2) = \sum_{c_1, c_2, l, m} C_{c_1, c_2, l, m} \prod_{i=1}^2 \phi_{c_i}(||r_i||) \sum_k Y_l^k(\hat{r}_2) Y_l^{-k}(\hat{r}_1).
$$

Note that the summation over m is independent of the basis functions $\phi_{c_i}$ and $Y_l^k$. This means we can further simplify the expansion by absorbing the summation over m into a newly defined $C_{c_1, c_2, l}$

$$
\kappa(r_1, r_2) = \sum_{c_1, c_2, l} C_{c_1, c_2, l} \prod_{i=1}^2 \phi_{c_i}(||r_i||) \sum_k Y_l^k(\hat{r}_2) Y_l^{-k}(\hat{r}_1).
$$

which we rearrange to be

$$
\kappa(r_1, r_2) = \sum_{c_1, c_2, l} C_{c_1, l, c_2} \phi_{c_1}(||r_1||) \langle Y_l(\hat{r}_1), \phi_{c_2}(||r_2||) Y_l(\hat{r}_2) \rangle
$$

$$
= \sum_{c_1, l} \phi_{c_1}(||r_1||) \langle Y_l(\hat{r}_1), \sum_{c_2} C_{c_1, l, c_2} \phi_{c_2}(||r_2||) Y_l(\hat{r}_2) \rangle
$$

where $Y_l$ is the vector containing $Y_l^k$ for $-l \le k \le l$, obtaining the desired expression. □

**Extension to N-body interaction.** Theoretically, one could generalize the theorem above to N-body interactions and adapt the non-linear layer accordingly.⁵⁸,⁵⁹

### A.6 Related work

The theoretical foundation developed in this section is firmly based on the framework of the *atomic cluster expansion* (ACE),⁵⁸,¹⁰⁵ which enables the systematic construction of a complete descriptor of the atomic environment. Specifically, the expressivity of message passing can be enhanced by increasing the basis set size parameters l and c, as well as the correlation order of the interaction (two-body in our case).⁵⁹ In the ACE framework, the atomic center directly receives the message. In contrast, our approach accumulates spherical tensor features at coarse points, serving both as a computational aid and as a means to enrich modeling capacity. These aggregated features are then transmitted back to the integration grid points. This mechanism is reminiscent of numerical techniques such as the fast multipole method (FMM),¹⁰⁶ where, for example, the Laurent expansion can be used to approximate the long-range two-body Coulomb kernel $f(r_1, r_2) = 1/(r_1 - r_2)$. A similar strategy is employed in Gao et al.³¹, where nuclei-centric descriptors of the total density are constructed. Their work further processes the coarsened features using message-passing layers within a neural force field framework,¹⁰⁷ enabling direct graph-level readout. However, in our preliminary experiments, we observed that this approach can lead to significant overfitting when evaluated on the Diet GMTKN55 benchmark.

Other studies have also leveraged coarsened features in various contexts, such as modeling protein binding sites¹⁰⁸ and compressing input signals in fluid dynamics simulations.¹⁰⁹

From a theoretical standpoint, learning the enhancement factor corresponds to learning a mapping between functional spaces. In recent machine-learning literature, neural operators have emerged as powerful tools for this purpose.⁵⁰ These models learn operators that map input functions to output functions and can be evaluated with arbitrary discretization of the domain. In particular, our non-local layer shares similarities with low-rank kernel neural operators,⁵⁰ which retain rich functional expressivity while reducing computational cost. We tailored the non-local layer design to better suit the structure of the atomic grids, as the irregularity limits the applicability of most standard techniques from the neural operator literature.
