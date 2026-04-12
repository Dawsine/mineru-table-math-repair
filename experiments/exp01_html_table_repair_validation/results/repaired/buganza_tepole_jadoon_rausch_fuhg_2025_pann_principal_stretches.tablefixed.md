# POLYCONVEX PHYSICS-AUGMENTED NEURAL NETWORK CONSTITUTIVE MODELS IN PRINCIPAL STRETCHES

A PREPRINT

Adrian Buganza Tepole

Columbia University New York City, NY, USA

Asghar Jadoon

The University of Texas at Austin Austin TX, USA

Manuel Rausch

The University of Texas at Austin Austin TX, USA

Jan N. Fuhg

The University of Texas at Austin Austin TX, USA

# ABSTRACT

Accurate constitutive models of soft materials are crucial for understanding their mechanical behavior and ensuring reliable predictions in the design process. To this end, scientific machine learning research has produced flexible and general material model architectures that can capture the behavior of a wide range of materials, reducing the need for expert-constructed closed-form models. The focus has gradually shifted towards embedding physical constraints in the network architecture to regularize these over-parameterized models. Two popular approaches are input convex neural networks (ICNN) and neural ordinary differential equations (NODE). A related alternative has been the generalization of closed-form models, such as sparse regression from a large library. Remarkably, all prior work using ICNN or NODE uses the invariants of the Cauchy-Green tensor and none uses the principal stretches. In this work, we construct general polyconvex functions of the principal stretches in a physics-aware deep-learning framework and offer insights and comparisons to invariant-based formulations. The framework is based on recent developments to characterize polyconvex functions in terms of convex functions of the right stretch tensor U, its cofactor cofU, and its determinant $J$ . Any convex function of a symmetric second-order tensor can be described with a convex and symmetric function of its eigenvalues. Thus, we first describe convex functions of U and cofU in terms of their respective eigenvalues using deep Holder sets composed with ICNN functions. A third ICNN takes as input $J$ and the two convex functions of U and cofU, and returns the strain energy as output. The ability of the model to capture arbitrary materials is demonstrated using synthetic and experimental data.

# 1 Introduction

Constitutive models of soft materials are essential for selecting the appropriate material and designing structures undergoing extreme deformations. Accurate material models are also key to our understanding of the physiology and disease of soft tissue. Scientific machine learning research has produced flexible and general material model architectures that are able to capture a wide range of materials, reducing the need for expert-constructed closed-form models [1, 2, 3]. Initial efforts in this area attempted to directly learn strain-stress data pairs using fully connected neural networks [4, 5, 6, 7]. However, the focus has gradually shifted towards embedding physics constraints in the architecture such that these are satisfied by default [2, 8]. Three popular approaches are input convex neural networks (ICNN) [9, 10], neural ordinary differential equations (NODE) [11, 12], and generalizations of closed form models such as sparse regression from a large library or constitutive artificial neural networks [13, 14]. To comply with objectivity and in the case of isotropic materials, strain energy functions in terms of the isotropic invariants of the right Cauchy Green deformation tensor, C, or its eigenvalues (the squares of the principal stretches) are used [15]. Remarkably, most if not all of the data-driven approaches with ICNN or NODE are based on the invariants of C [2]. Data-driven models based on sparse regression or model discovery out of a library of existing models have

![](images/a1a2aa93675b4f481f1a7a56bb601bd57e733bd726ef6875f3a9c586fbadf0b3.jpg)  
Figure 1: Classification of standard constitutive models for soft materials

occasionally incorporated the Ogden model [16], which is the only constitutive equation in terms of the squares of the principal stretches [17]. The Ogden model has been highly successful in capturing the mechanical response of rubbers and biological tissues with a very simple form [18, 19]. However, surprisingly, there are barely any other examples of constitutive models in terms of principal stretches (Fig. 1) [20]. An extension of the original Ogden model including a similar polynomial expansion for cofC was introduced in [21, 22]. To our knowledge, no further developments have been attempted since [20].

In this manuscript, we were interested in building general polyconvex functions of the principal stretches in a physicsaware deep-learning framework, beyond the Ogden model. Our formulation relies on recent characterization of poly-√ convex functions in terms of convex functions of the right stretch tensor, $\mathbf { U } = { \sqrt { \mathbf { C } } }$ , its cofactor cofU, and its determinant $J$ [23, 24]. Any convex function of a symmetric second-order tensor can be described with a convex and symmetric function of its eigenvalues [25]. To build convex functions of U and cofU in terms of their respective eigenvalues, we rely on a class of permutation invariant neural networks known as deep Holder sets [26, 27]. A composition of deep Holder sets with ICNNs can be used to describe general symmetric convex functions. With these building blocks, we can capture general polyconvex functions in terms of the principal stretches.

# 2 Polyconvex strain energies in terms of principal stretches

Hyperelastic materials are described by a scalar strain energy potential, $\Psi ( F )$ , as a function of the deformation gradient, $\pmb { F }$ . This potential cannot be entirely arbitrary but rather must conform to physically meaningful constraints. The most important considerations for $\Psi$ are material symmetries, objectivity, and exhibiting some form of convexity. Ball showed that polyconvexity of $\Psi$ is sufficient to guarantee the existence of solutions to boundary value problems where the material is hyperelastic (existence of global minimizers) [32]. While this requirement is not necessary and on occasions, it might be too restrictive [33], it is convenient because it is a local condition on the strain energy as opposed to the necessary condition of quasi-convexity [32]. Polyconvexity requires $\Psi$ to be a convex function on the extended set of arguments including $\pmb { F }$ , but also its cofactor and determinant,

$$
\tilde {\Psi} (\boldsymbol {F}, \operatorname {c o f} \boldsymbol {F}, \det  \boldsymbol {F}) \tag {1}
$$

In other words, $\tilde { \Psi }$ is convex in $\mathbb { R } ^ { 1 9 }$ ( $F , \mathrm { c o f } F \in \mathbb { R } ^ { 3 } \times \mathbb { R } ^ { 3 }$ and $J = \operatorname* { d e t } { \boldsymbol { F } } \in \mathbb { R } ,$ ).

Explicit dependence on the deformation gradient is usually avoided because $\pmb { F }$ is not objective. Instead, to guarantee objectivity a priori, $\Psi$ (or rather $\tilde { \Psi }$ ) is assumed a function of the right Cauchy Green deformation tensor ${ \pmb C } = { \pmb F } ^ { T } { \pmb F }$ . Additionally, consideration of material symmetries restricts the functional dependence of $\Psi ( C )$ . For example, for isotropic materials, the invariants $I _ { 1 } = \mathrm { t r } C$ , $I _ { 2 } = \mathrm { c o f } C$ , I3 = detC = J2 are used. Polyconvexity of invariant based models of the form $\tilde { \Psi } ( C , \mathrm { c o f } C , J )$ , or more precisely $\tilde { \Psi } ( I _ { 1 } , I _ { 2 } , J )$ requires that $\tilde { \Psi }$ is convex non-decreasing with respect to $I _ { 1 } , I _ { 2 }$ and convex with respect to $J$ . Note that this is because $I _ { 1 }$ is quadratic in $\pmb { F }$ while $I _ { 2 }$ is quadratic in cofF . Therefore, composition with convex non-decreasing functions is needed to retain convexity with respect to $\pmb { F }$ and cof $\pmb { F }$ [34].

Alternatively, the eigenvalues of $C$ , which are the squared of the principal stretches, $\lambda _ { i } ^ { 2 }$ , are also invariant under rotation and therefore can be used as arguments of an isotropic strain energy potential [35]. However, models in terms of principal stretches are rare. The most common constitutive model in terms of principal stretches is the Ogden model [20, 18]. Only recently have there been other efforts to propose strain energies in terms of $\lambda _ { i } ^ { 2 }$ [36]. Yet, even recent attempts to formulate $\Psi$ in terms of principal stretches are not general enough; they only depend on isotropic functions of $\mathbf { \bar { \lambda } } _ { \lambda _ { i } } ^ { 2 }$ and thus only consider convexity with respect to $\pmb { F }$ and not cofF [36, 17]. Furthermore, the square of the principal stretches $\lambda _ { i } ^ { 2 }$ or even powers $\lambda ^ { 2 \alpha }$ lead to convex functions of $C$ and not necessarily with respect to $\pmb { F }$ . Steigmann showed a general description of polyconvex energies in terms of the stretch tensor stemming from the polar decomposition of the deformation gradient [23],

$$
\boldsymbol {F} = \boldsymbol {R} \boldsymbol {U} \quad , \tag {2}
$$

with

$$
\boldsymbol {U} = \sum_ {i} \lambda_ {i} \boldsymbol {n} _ {i} \otimes \boldsymbol {n} _ {i}. \tag {3}
$$

Steigmann showed that polyconvexity of $\Psi$ can be achieved by constructing a special class of polyconvex functions of U

$$
\tilde {\Psi} (\boldsymbol {F}, \operatorname {c o f} \boldsymbol {F}, \det  \left\{\left(\boldsymbol {F}\right) \right\}) = \tilde {\Psi} (\boldsymbol {U}, \operatorname {c o f} \boldsymbol {U}, \det  \boldsymbol {U}) \quad , \tag {4}
$$

convex on the extended domain $[ U , \mathrm { c o f } U , \mathrm { d e t } U ]$ . However, the potentials explored by Steigmann were in terms of the invariants $i _ { 1 } = \operatorname { t r } U$ , $i _ { 2 } = \operatorname { t r } ( \operatorname { c o f } U )$ [23]. Namely, the potentials were of the form

$$
\tilde {\Psi} \left(i _ {1}, i _ {2}, J\right) \tag {5}
$$

convex on the three arguments. The result has been recently extended to more general functions of the principal stretches $\lambda _ { i }$ by Wiedemann and Peter [24]. Considering again Eq. (4), $\tilde { \Psi }$ has to be convex in $[ U , \mathrm { c o f } U , \mathrm { d e t } U ]$ . Consider first a convex function $g ( \pmb { U } )$ . There exists a function $\tilde { g } ( \lambda ) = g ( U )$ such that $\tilde { g } ( \bullet )$ is convex and symmetric on its arguments, with $\lambda \in \mathbb { R } ^ { d }$ is the vector of eigenvalues of $U$ for dimensions $d = 2 , 3$ [37, 25]. In our case, we consider 3-dimensional elasticity such that $\tilde { g } ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } )$ is a convex and symmetric function, i.e. invariant under permutations of the arguments.

Similarly, consider the cofactor cofU , we have the expansion in terms of the principal stretches

$$
\begin{array}{l} \operatorname {c o f} \boldsymbol {U} = \det  \left\{\left(\boldsymbol {U}\right) \right\} \boldsymbol {U} ^ {- T} = \left(\lambda_ {i} \lambda_ {2} \lambda_ {3}\right) \left(\sum_ {i} \frac {1}{\lambda_ {i}} \boldsymbol {n} _ {i} \otimes \boldsymbol {n} _ {i}\right) \tag {6} \\ = \lambda_ {2} \lambda_ {3} \boldsymbol {n} _ {1} \otimes \boldsymbol {n} _ {1} + \lambda_ {1} \lambda_ {3} \boldsymbol {n} _ {2} \otimes \boldsymbol {n} _ {2} + \lambda_ {1} \lambda_ {2} \boldsymbol {n} _ {3} \otimes \boldsymbol {n} _ {3}. \\ \end{array}
$$

Then, for a convex function of cofU we need a convex function $\tilde { h } ( \lambda _ { 1 } \lambda _ { 2 } , \lambda _ { 1 } \lambda _ { 3 } , \lambda _ { 2 } \lambda _ { 3 } )$ convex and symmetric on its three arguments, the eigenvalues of cofU .

Thus, a polyconvex material can be expressed as [24]

$$
\tilde {\Psi} \left(\lambda_ {1}, \lambda_ {2}, \lambda_ {3}, \lambda_ {1} \lambda_ {2}, \lambda_ {1} \lambda_ {3}, \lambda_ {2} \lambda_ {3}, J\right) \tag {7}
$$

convex on its arguments, and invariant under permutations of $\lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 }$ and also invariant under permutations of $\lambda _ { 1 } \lambda _ { 2 } , \lambda _ { 1 } \lambda _ { 3 } , \lambda _ { 2 } \lambda _ { 3 }$ .

# 3 Existing Hyperelastic Potentials in Terms of Principal Stretches

As mentioned before, there are very few examples of strain energies in terms of the principal stretches. Undoubtedly the most well-known is the one proposed by Ogden [16], which has remained one of the most accurate for modeling rubber mechanics [19] and has also proven useful in other domains such as modeling of soft tissue [18]. The incompressible Ogden model is

$$
\Psi_ {0} = \sum_ {1} ^ {p} \frac {2 \mu_ {p}}{\alpha_ {p} ^ {2}} \left(\lambda_ {1} ^ {\alpha_ {p}} + \lambda_ {2} ^ {\alpha_ {p}} + \lambda_ {3} ^ {\alpha_ {p}} - 3\right) - p (J - 1). \tag {8}
$$

Table 1: Studied deformation modes with relevant output   

Table (repaired from HTML)

Column map:
- c1 = Type
- c2 = Deformation
- c3 = Relevant experimental output

- row 1: c1 = Uniaxial tension (UT) ; c2 = F = [λ 0 0 / 0 1/√λ 0 / 0 0 1/√λ] ; c3 = σ1 = -λ2 ∂ψ/∂λ2 + λ1 ∂ψ/∂λ1
- row 2: c1 = Equibiaxial tension (ET) ; c2 = F = [λ 0 0 / 0 λ 0 / 0 0 1/λ2] ; c3 = σ1 = σ2 = -λ3 ∂ψ/∂λ3 + λ1 ∂ψ/∂λ1
- row 3: c1 = Pure shear stress (PS) ; c2 = F = [λ 0 0 / 0 1 0 / 0 0 1/λ] ; c3 = σ1 = -λ3 ∂ψ/∂λ3 + λ1 ∂ψ/∂λ1 / σ2 = -λ3 ∂ψ/∂λ3 + λ2 ∂ψ/∂λ2


An example of a compressible Ogden model is

$$
\Psi_ {\mathrm {O c}} \left(\lambda_ {1}, \lambda_ {2}, \lambda_ {3}\right) = \sum_ {i = 1} ^ {m} \frac {\gamma_ {i}}{\alpha_ {i}} \left(\bar {\lambda} _ {1} ^ {\alpha_ {i}} + \bar {\lambda} _ {2} ^ {\alpha_ {i}} + \bar {\lambda} _ {3} ^ {\alpha_ {i}} - 3\right) + \kappa \beta^ {- 2} \left(\beta \log J + J ^ {- \beta} - 1\right) \tag {9}
$$

with $\overline { { { \lambda } } } _ { i } = J ^ { - 1 / 3 } \lambda _ { i }$ . This strain energy is polyconvex for $\gamma _ { i } \alpha _ { i } > 0$ , $| \alpha _ { i } | > 1$ , $\kappa > 0$ , and $\beta > 0$ [38]. We also consider, for completeness, an invariant-based model of a similar polynomial expansion as in Eq. (9). This invariantbased model, commonly known as a generalized Ogden material, takes the form

$$
\Psi_ {\mathrm {O i}} = \sum_ {i = 1} ^ {m} c _ {i 0} (\bar {I} _ {1} - 3) ^ {i} + \sum_ {j = 1} ^ {n} c _ {0 j} (\bar {I} _ {2} ^ {3 / 2} - 3 \sqrt {3}) ^ {j} + \kappa (J ^ {2} + J ^ {- 2} - 2) \tag {10}
$$

where $\overline { { I } } _ { 1 } = \mathrm { t r } ( J ^ { - 2 / 3 } C )$ , $\overline { { I } } _ { 2 } = \mathrm { t r a d j } ( J ^ { - 2 / 3 } C )$ and polyconvexity requires $c _ { i 0 } \geq 0$ , $c _ { 0 j } \geq 0$ , $\kappa \geq 0$ [38]. Principal stresses follow [28],

$$
\sigma_ {a} = - p + \lambda_ {a} \frac {\partial \Psi_ {\mathrm {d e v}}}{\partial \lambda_ {a}} \tag {11}
$$

where $\Psi _ { \mathrm { d e v } }$ is the deviatoric part of the strain energy, and $p$ can be obtained from either a volumetric strain energy $p = \partial \Psi _ { \mathrm { v o l } } / \partial J$ , for compressible materials, or from boundary conditions in the case of incompressible behavior $J = 1$ . Rubber is usually treated as incompressible, thus we present the analytical expressions for the principal stresses in common loading modes considering this assumption. For uniaxial tension, equibiaxial tension, and pure shear the nonzero stresses are summarized in Table 1. For more general loading cases the pressure needs to be determined by imposing $J = 1$ through the corresponding traction boundary conditions. For compressible materials, the pressure is a function of the volumetric strain energy, $p = \partial \Psi _ { \mathrm { v o l } } / \partial J$ . In that case, there is no constraint $J = 1$ and, rather, the unknowns solved from boundary conditions are the transverse stretches. For uniaxial tension, we can define

$$
\lambda_ {1} = \lambda , \lambda_ {2} = \lambda_ {3} = \lambda_ {t}, \quad \text {w i t h} \sigma_ {2 2} = \sigma_ {3 3} = 0,
$$

$$
\text {a n d w e t h e r e f o r e o b t a i n} \quad \rightarrow \sigma_ {2 2} = 0 = - p (\lambda , \lambda_ {t}) + \frac {1}{\lambda_ {t}} \frac {\partial \Psi}{\partial \lambda_ {t}}, \tag {12}
$$

which needs to be solved for $\lambda _ { t }$ given $\lambda$ . Unfortunately, the Eq. (12) is often nonlinear and needs to be solved iteratively, e.g., using Newton-Raphson approaches. For equibiaxial tension, the nonlinear equation to solve becomes with $\lambda _ { 1 } = \lambda _ { 2 } = \lambda$ and $\sigma _ { 3 3 } = 0$

$$
0 = - p (\lambda , \lambda_ {3}) + \frac {1}{\lambda_ {3}} \frac {\partial \Psi}{\partial \lambda_ {3}}, \tag {13}
$$

where the unknown is $\lambda _ { 3 }$ . Lastly, for pure shear, i.e., $\lambda _ { 1 } = \lambda , \lambda _ { 2 } = 1$ with the constraint $\sigma _ { 3 3 } = 0$ , the equation to solve also takes the form of Eq. (13).

![](images/4dd6b3f3f71a3d5ea91ccd8b42acbe3870da0a83e0730a5d80f5be4c39cf482b.jpg)  
Figure 2: Schematic representation of the presented polyconvex physics-augmented neural network model with principal stretch inputs, $\lambda$ -PANN.

# 4 Data-driven Formulation

Following the general polyconvex requirement Eq. (7), we propose the neural network-based model illustrated in Fig. 2,

$$
\begin{array}{l} \psi = \psi^ {\mathrm {N N}} (\lambda_ {1}, \lambda_ {2}, \lambda_ {3}, \lambda_ {1} \lambda_ {2}, \lambda_ {2} \lambda_ {3}, \lambda_ {1} \lambda_ {3}, \lambda_ {1} \lambda_ {2} \lambda_ {3}, - 2 \lambda_ {1} \lambda_ {2} \lambda_ {3}) - \psi^ {\mathrm {N N}} (1, 1, 1, 1, 1, 1, 1, - 2) \\ - \sum_ {i} o _ {i} \left(\lambda_ {i} - 1\right) + \psi^ {\text {g r o w t h}} (J) \tag {14} \\ \end{array}
$$

Note that the use of $J$ and $- 2 J$ is needed to be able to obtain negative stress responses [39]. Since $- 2 J$ is convex in J, polyconvexity is preserved. We furthermore subtract the constants $o _ { a }$ to guarantee zero stresses in the undeformed state. Also, consider the growth condition

$$
\psi^ {\text {g r o w t h}} (J) = \epsilon \left(\frac {1}{J} + J ^ {2}\right), \tag {15}
$$

where we choose $\epsilon = 0 . 0 1$ and the general expression of stress

$$
\sigma_ {a} = \frac {1}{J} \lambda_ {a} \frac {\partial \psi}{\partial \lambda_ {a}} = \frac {\lambda_ {a}}{J} \left(\frac {\partial \psi^ {\mathrm {N N}}}{\partial \lambda_ {a}} - o _ {a} + \frac {\partial \psi^ {\text {g r o w t h}}}{\partial \lambda_ {a}}\right). \tag {16}
$$

Given the desired normalization of the stress $\pmb { \sigma } ( \pmb { F } = \pmb { I } ) = \mathbf { 0 }$ we obtain

$$
\begin{array}{l} \sigma_ {a} (\boldsymbol {F} = \boldsymbol {I}) = 0 = \left(\left. \frac {\partial \psi^ {\mathrm {N N}}}{\partial \lambda_ {a}} \right| _ {\boldsymbol {F} = \boldsymbol {I}} - o _ {a} + \left. \frac {\partial \psi^ {\text {g r o w t h}}}{\partial \lambda_ {a}} \right| _ {\boldsymbol {F} = \boldsymbol {I}}\right) \tag {17} \\ \rightarrow o _ {a} = \frac {\partial \psi^ {\mathrm {N N}}}{\partial \lambda_ {a}} \Big | _ {\boldsymbol {F} = \boldsymbol {I}} + \frac {\partial \psi^ {\mathrm {g r o w t h}}}{\partial \lambda_ {a}} \Big | _ {\boldsymbol {F} = \boldsymbol {I}}. \\ \end{array}
$$

To satisfy the convexity of $\psi ^ { \mathrm { N N } }$ and also the desired permutation invariances, we split $\psi ^ { \mathrm { N N } }$ into three neural networks as seen in Fig. 2. Two initial neural networks are denoted $\Psi _ { F }$ and $\Psi _ { \mathrm { c o f } F }$ and produce, as the notation suggests, convex functions of $U$ and cofU by having a permutation invariant function of the eigenvalues $\lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 }$ and $\lambda _ { 1 } \lambda _ { 2 } , \lambda _ { 1 } \lambda _ { 3 } , \lambda _ { 2 } \lambda _ { 3 }$ , respectively.

For the permutation invariant neural network we adopt the framework by Kimura et al., which is an extension of the Deep Set framework by Zaheer et al [26, 27]. The Holder’s Power Deep Sets take the form ¨

$$
g \left(x _ {1}, x _ {2}, x _ {3}\right) = \rho \left(\left[ \sum_ {i} \phi \left(x _ {i}\right) ^ {p} \right] ^ {1 / p}\right), \tag {18}
$$

where $\phi$ is an input convex neural network, which thus represents a convex function of $x _ { i }$ . Note that the $p - n o r m$ type approach gives general permutation invariant functions depending on $p$ . For $p = 1$ we get just the mean $( \phi ( x 1 ) +$ $\bar { \phi ( x _ { 2 } ) + \phi ( x _ { 3 } ) ) / 3 }$ while for $p = \infty$ you get the maximum function $\operatorname* { m a x } ( \phi ( x _ { 1 } ) , \phi ( \lambda _ { 2 } ) , \phi ( \lambda _ { 3 } ) )$ , which are two common symmetric functions. The function $\rho$ is a convex monotonically increasing function of one scalar argument. The monotonicity constraint is needed to maintain convexity with respect to $x _ { i }$ [34].

After evaluating $\Psi _ { F } , \Psi _ { c o f F }$ , we pass these outputs through an ICNN to obtain convex non-decreasing functions of U and cofU. In addition to taking $\Psi _ { F } a n d \Psi _ { \mathrm { c o f } F }$ as inputs, this last ICNN also takes in $J$ and $- 2 J$ to capture arbitrary convex functions of $J$ . Thus, the $\lambda$ -PANN architecture in Fig. 2 describes a broad space of polyconvex functions in terms of principal stretches.

# 5 Results

We first test whether the data-driven formulation is able to capture synthetic Ogden models based on the strain energy Eq. (9). We randomly sampled parameters for Eq. (9) and reported them in Table 2. The parameters are sampled from the following uniform distributions $\beta \sim \mathcal { U } ( 1 , 2 )$ , $\mu \sim \mathcal { U } ( - 5 , 5 )$ and $\alpha \sim \mathcal { U } \left( [ - 5 , - 1 ] \bigcup [ 1 , 5 ] \right)$ and the sign of the $\mu _ { i } , \alpha _ { i }$ pairs matched to ensure the polyconvex conditions $\mu _ { i } \alpha _ { i } > 0$ , $\left| \alpha _ { i } \right| > 1$ , $\kappa > 0$ , and $\beta > 0$ .

Table 2: Ogden parameters   

Table (repaired from HTML)

| μ1 | μ2 | μ3 | α1 | α2 | α3 | κ | β |
| --- | --- | --- | --- | --- | --- | --- | --- |
| -2.933 | 0.101 | 2.832 | -1.019 | 3.711 | 2.08 | 47.592 | 1.963 |
| 0.621 | -1.396 | 0.775 | 4.878 | -3.244 | 1.075 | 53.929 | 1.241 |
| 1.786 | -2.949 | 1.163 | 1.263 | -1.174 | 2.581 | 37.179 | 1.206 |
| 3.62 | -2.375 | -1.244 | 1.268 | -1.29 | -1.796 | 17.555 | 1.109 |
| -0.866 | 0.375 | 0.491 | -1.672 | 3.934 | 2.634 | 13.146 | 1.938 |
| 1.827 | -2.39 | 0.563 | 2.061 | -1.537 | 2.208 | 15.135 | 1.325 |
| 0.294 | 0.963 | -1.258 | 2.62 | 1.593 | -3.729 | 12.592 | 1.652 |
| -1.544 | 2.315 | -0.771 | -2.943 | 1.548 | -2.374 | 22.143 | 1.307 |
| -0.195 | -2.232 | 2.427 | -3.508 | -1.861 | 1.604 | 27.666 | 1.109 |
| -0.052 | -2.509 | 2.561 | -1.535 | -1.568 | 1.874 | 22.642 | 1.256 |


To generate the data we then randomly sample deformation gradients F. To fill a broad deformation space we do rejection sampling in the space of deformation gradients,

$$
F _ {i j} \in \left\{ \begin{array}{l l} 1 + \mathcal {U} (- \delta , \delta), & \text {i f} \quad i = j \\ \mathcal {U} (- \delta , \delta), & \text {e l s e}, \end{array} \right. \tag {19}
$$

where a sample is accepted if

$$
- 4 i _ {1} ^ {3} i _ {3} + i _ {1} ^ {2} i _ {2} ^ {2} + 1 8 i _ {1} i _ {2} i _ {3} - 4 i _ {2} ^ {3} - 2 7 i _ {3} ^ {2} \geq 0, \tag {20}
$$

with

$$
i _ {1} = \lambda_ {1} + \lambda_ {2} + \lambda_ {3}, \quad i _ {2} = \lambda_ {1} \lambda_ {2} + \lambda_ {1} \lambda_ {3} + \lambda_ {2} \lambda_ {3} \quad i _ {3} = \lambda_ {1} \lambda_ {2} \lambda_ {3}. \tag {21}
$$

The latter is to ensure that the deformation is physical, i.e., $J > 0$ and all principal stretches positive [40]. We generate 200 points for training with $\delta = 0 . 2$ and 500 points for testing with $\delta = 0 . 3$ . After sampling the deformation gradient,

![](images/e5a12d59c12211bd5048e5cf938d3cfdf69b756b1deed0e80c7225d34ad2097f.jpg)  
(a) Training loss δ = 0.2

![](images/de2ff5a942828701a4f20ad94da11b879a2d0e2cac8044806f52617defad106b.jpg)  
(b) Extrapolation loss δ = 0.3   
Figure 3: Ogden model median losses over 10 random models as specified in Table 2. a) Training loss; b) Extrapolation loss.

we evaluate the strain energy and stresses according to Eqs. (9). This allows us to build datasets for training and testing

$$
\mathcal {D} = \left\{\boldsymbol {F} _ {i}, \boldsymbol {\sigma} _ {i} \right\} _ {i = 1} ^ {N}. \tag {22}
$$

Each of the three networks that make up the $\lambda$ -PANN architecture uses two layers with 10 neurons and a Softplus activation function. This results in 1285 parameters. We utilize the Adam optimizer [41] with a learning rate of $1 { \dot { 0 } } ^ { - 3 }$ . The median training performances of the proposed data-driven architectures $\lambda$ -PANN) across all 10 sampled Ogden models Eq. (9), with parameters in Table 2, are depicted in Fig. 8a. We tested the effect of the power $p$ in the $p$ -normlike expression at the core of the permutation invariant neural network, the Holder’s power deep sets Eq. (18). Over ¨ 100k epochs, the training loss sharply drops and stabilizes at a minimum, indicating good convergence to an accurate fit with losses $\sim 1 0 ^ { - 4 }$ . The best performance is achieved with the higher exponent $p = 3$ . For comparison, Fig. 8a also shows the training loss of our (and others’) previously developed invariant-based polyconvex neural network ( $\mathcal { T }$ -PANN) [39, 42]. To be consistent with the $\lambda$ -PANN architecture we choose two layers with 23 neurons in the $\mathcal { T }$ -PANN with a Softplus activation function. This results in 1243 parameters and therefore around the same as used for the $\lambda$ -PANN. We use the same learning rate as before.

While the $\mathcal { T }$ -PANN performs well in the training set, the losses are higher compared to the $\lambda$ -PANN model. Interestingly, tested on an extrapolation dataset (deformations beyond the training region), the architecture based on principal stretches, $\lambda$ -PANN, performs better than the invariant-based architecture, $\mathcal { T }$ -PANN. Specifically, the invariant approach, $\mathcal { T }$ -PANN, shows signs of over-fitting: the extrapolation loss first decays but then rises as training progresses (Fig. 3b).

Fig. 4 shows the evaluation of the trained $\lambda$ -PANN model corresponding to the Ogden material Dataset 5 in Table 2. Results for the two hyper-parameter values, $p = 1$ and $p = 3$ , are shown, together with the ground truth evaluation. Even though from Fig. 3, the higher exponent in the permutation invariant neural network, $p = 3$ , leads to better than the case $p = 1$ , visualizing the results in terms of stress-strain responses under deformations within and outside the training region in Fig. 8b, both models accurately describe the true Ogden model from Dataset 5 with no apparent difference between the two.

We next investigated if the principal stretch data-driven model would perform equally well in a synthetic dataset generated with an invariant model. We used the generalized Ogden model in Eq. (10) and generated stress-strain data by first randomly sampling material parameters reported in Table 3. We uniformly sample the number of active terms to be either two or three, i.e., $m \sim \bar { \mathcal { U } } _ { D } ( 2 , 3 )$ and $\overline { { n } } \sim \mathcal { U } _ { D } ( 2 , 3 )$ where $\boldsymbol { \mathcal { U } } _ { D }$ is the discrete uniform distributions. We then sample the coefficient values with $c _ { i 0 } \sim \mathcal { U } ( 0 . 1 , 3 . 0 )$ and $c _ { 0 j } \sim \mathcal { U } ( 0 . 1 , 3 . 0 )$ as well as $\kappa \sim \mathcal { U } ( 0 . 1 , 1 . 0 )$ . We used the same deformation gradients for training and testing sampled with Eq. (21) for the $\lambda$ -Ogden dataset. All other (hyper)parameters, such as the number of parameters of the two networks and the learning rate, were also left unchanged.

We trained again the same $\lambda$ -PANNs as before, with this new dataset. That is, we kept the same architecture (two layers with 10 neurons for each of the networks ), and the three p-norm exponents $( p = 1 , 2 , 3 )$ , and trained for 100k epochs (Fig. 5a). For comparison, we also trained the invariant-based data-driven model $\mathcal { T }$ -PANN [43, 39, 44]. Because the ground truth data comes from an invariant base, the $\mathcal { T }$ -PANN model outperforms the $\lambda$ -PANNs during training. Nevertheless, both models achieve excellent losses on the order of $1 0 ^ { - 5 }$ . Interestingly, in the extrapolation

![](images/21618d7097a4c4573fa791fe420784079384d232782d5b788917ed0dc1edc293.jpg)  
(a) p = 1

![](images/3eb2b121f4f9b082c93ce71d088f0f44b9d464b404b41b2d0de80164d2e1936e.jpg)  
$( { \bf b } ) p = 3$   
Figure 4: Visualizing response of $\lambda$ -PANNs on Dataset 5 of $\lambda$ -Ogden set. Dotted green lines indicate the training domain of $2 0 \%$ . Dashed lines denote model predictions and solid lines denote ground truth response.

Table 3: Generalized Ogden parameters   

Table (repaired from HTML)

| c10 | c20 | c30 | c01 | c02 | c03 | K |
| --- | --- | --- | --- | --- | --- | --- |
| 1.583 | 0.133 | - | 2.9 | 0.342 | 0.248 | 0.873 |
| 1.302 | 0.261 | 0.246 | 0.668 | 0.245 | 0.143 | 0.831 |
| 0.875 | 0.181 | - | 1.433 | 0.312 | 0.229 | 0.804 |
| 0.786 | 0.577 | - | 1.268 | 1.334 | - | 0.86 |
| 1.221 | 0.126 | - | 2.874 | 0.228 | - | 0.493 |
| 0.909 | 0.318 | 0.18 | 2.604 | 0.238 | - | 0.743 |
| 2.892 | 0.248 | - | 0.869 | 0.312 | 0.246 | 0.931 |
| 0.567 | 0.533 | 0.408 | 0.253 | 0.236 | - | 0.954 |
| 0.967 | 0.906 | 0.241 | 0.341 | 0.185 | - | 0.968 |
| 2.234 | 0.13 | - | 2.762 | 0.109 | - | 0.391 |


dataset, with deformations in which the maximum principal stretch exceeds 1.2, the $\lambda$ -PANNs with $p = 2 , 3$ show notably lower losses compared to the $\mathcal { T }$ -PANN model. None of the models show signs of over-fitting.

Having established the ability of the proposed $\lambda$ -PANN architecture to capture stress-strain data synthetically generated with the Ogden model or the generalized invariant model, we further evaluated the effect of hyperparameter tuning and ablation of the various architecture components. The exponent in the $p$ -norm evaluation at the center of the permutation-invariant neural network was already evaluated in Figs. 3 and 5, which showed that $p = 3$ had the best performance in both training and validation datasets.

Fig. 6 shows the effect of nesting multiple permutation invariant and input-convex neural networks. The more general framework illustrated in Fig. 2 consists of two permutation invariant neural networks, one for capturing convex functions of U and one for capturing convex functions of cofU. These permutation invariant neural networks are based on Holder’s power deep sets Eq. (18) in which an ICNN ¨ $\phi$ is nested within another ICNN $\rho$ which is also non-decreasing. Thus, one of the ablation studies we performed was to disregard the $\phi$ network but otherwise keep the rest of the architecture. The $\lambda$ -PANN with no $\phi$ network has a much slower convergence than the original $\lambda$ -PANN, as seen in Fig. 6a. Nevertheless, after $1 0 0 \mathrm { k }$ epochs, the loss in the $\lambda$ -PANN with no $\phi$ network approaches values seen in the original $\lambda$ -PANN. Similar trends can be seen in the validation loss, Fig. 6b. Thus, the $\phi$ network in Eq. (18) provides flexibility to the architecture that helps it attain lower training and validation losses.

A second ablation study explored the relevance of the last ICNN, $\psi ^ { N N } ( \psi _ { F } , \psi _ { \mathrm { c o f } F } , J , - 2 J )$ , which takes in as inputs the outputs of the permutation invariant networks $\psi _ { F }$ and $\psi _ { \mathrm { c o f } F }$ . We tested whether such nonlinear nesting would be required for performance. Thus, as an alternative, we tested an additive framework of the form $\psi _ { F } + \psi _ { \mathrm { c o f } F } + \psi _ { J } ( J )$ for which $\psi _ { J }$ is an ICNN which is just a function of $J$ . The performance of this additive strain energy function is shown in Fig. 6. Both training and validation losses of the additive neural network are significantly worse than the proposed $\lambda$ -PANN which includes the nonlinear nesting $\psi ^ { N N } ( \psi _ { F } , \psi _ { \mathrm { c o f } F } , J , - 2 J )$ .

![](images/839ef6a78f5420a9b3c50a343e21711e290b8c64e18e5f4d9a1af4377fbed652.jpg)  
(a) Training loss

![](images/bcdb7862cfb872471f169730701d325c57aa90c625a06c10bbad9b9c0ce9303a.jpg)  
(b) Extrapolation loss

![](images/88f472c221aabf0775295ceb0c170af572575bef2577f019773a2b27eb96ea45.jpg)  
Figure 5: Generalized Ogden model median losses over 10 random models as specified in Table 3. a) Training loss; b) Extrapolation loss.   
$\mathrm { ( a ) } p = 3$

![](images/acb39ae0752f8cfff86fc22bdb529e67225be78e17dcf017a7eee58369da370b.jpg)  
$( { \bf b } ) p = 3$   
Figure 6: Influence of network architecture for $p = 3$ for the Generalized Ogden data

The last hyperparameter tuning we investigated was to vary the number of parameters by changing the number of layers to $\{ 1 , 2 , 3 , 4 \}$ . As seen in Fig. 7, when each of the neural networks of the $\lambda$ -PANN has only one layer, the training loss is the minimum, but the extrapolation loss is at its maximum. Four layers seems to be optimal for the cases considered. However, all four cases had satisfactory training losses $\leq 1 0 ^ { - 4 }$ and extrapolation losses $\leq 1 0 ^ { 0 }$ .

We used the optimal $\lambda$ -PANN architecture identified with the synthetic datasets and applied it to the experimental rubber datasets from Treloar [45] and Heuillet [46]. To regularize our networks and prevent overfitting due to the limited number of experimental data points, we have used $\mathbf { \bar { L } } ^ { 0 }$ -regularization, see [47, 10]. We have used the same hyperparameters for this regularization as in our previous work [48] and a regularization factor of $1 0 ^ { - 4 }$ between the data loss and the $\mathrm { ~ L ~ } ^ { 0 }$ -loss term.

These datasets contain stress-strain curves under uniaxial tension (UT), pure shear (PS), and equibiaxial tension (ET). We use the UT and ET data to train the model and the PS data to validate its ability to generalize. The $\lambda$ -PANN accurately captured the experimental data, with a loss on the order of $\sim 1 0 ^ { 0 }$ and $\sim 1 0 ^ { - 1 }$ for the Treloar and Heulliet datasets respectively (Figs. 8b and 8d). The number of active parameters in the final network is shown in blue. These are reduced due to $\dot { \mathrm { ~ L ~ } } ^ { 0 }$ -regularization.

As a further indication of the accurate fit, we report $R ^ { 2 }$ values of the fits in Figs. 8a and 8c. In all cases $R ^ { 2 } > 0 . 9 9$ , highlighting that the trained constitutive model is also able to generalize well to unseen deformation modes (PS case).

# 5.1 Finite element analysis

We implemented the $\lambda$ -PANN architecture $\dot { p } = 3$ ) trained on the first parameter set of the Ogden model (see Table 3) into the open source finite element package Florence [49]. Fig. 9 shows the benchmark boundary value problem known as Cook’s membrane, which we chose to test our implementation of the $\lambda$ -PANN model.

![](images/edd113aa894e5e043c22c3a6903a74946a1edee3fe73b48313acc368461a2eed.jpg)  
Figure 7: Impact of increasing the network size of $\lambda$ -PANNs for $p = 3$ for the Ogden dataset described in Table 2. Each of the three subnetworks has 20 neurons per layer where the number of layers sees an increase from 1 to 4.

![](images/b4b555239678ff3bec5cae524f38fc7dcaeee66fd1910af0dec73f9806d34977.jpg)

![](images/c00efaa5622397b397ab065769e66d17afbc114c1d1262e10794b1be1173c595.jpg)  
(a) Treloar dataset response   
(c) Heuillet dataset response

![](images/215b9bd80cb7955a35ab41796948daed2b0b2f02ae051776f0d66514879d05d7.jpg)

![](images/4d0e9970d7f1bacce00ce7f57af55034b91e1edce38f51c96a71fd702f17e574.jpg)  
(b) Treloar dataset training evolution   
(d) Heillet dataset training evolution   
Figure 8: Applying $\lambda$ -PANNs $\mathrm { \Delta } p = 3 \mathrm { \Delta }$ ) on experimental rubber data. (a,b) Treloar data set [45] stress response and loss and parameter evolution over training iterations, (c,d) Heuillet data set [46] stress response and loss and parameter evolution over training iterations

![](images/17fc698e681d6fec054df748435d212391eeadd9b99251ab4fe536eb585df26f.jpg)  
Figure 9: Structural Cook’s membrane benchmark.   
Fig. 10 shows side by side the stress contour prediction for the Cook’s membrane problem using either the closed-form Ogden model Eq. (10) or the $\lambda$ -PANN architecture. Fig. 11 further shows an accuracy plot between the stresses $\sigma _ { x x }$ obtained from either the closed-form Ogden model or the $\lambda$ -PANN model trained on the Ogden data. With $R ^ { 2 } = 0 . 9 9 9$ it is clear that the implementation into the finite element package is correct.

# 6 Discussion

In this manuscript, we present a physics-augmented data-driven constitutive model framework for hyperelastic materials in terms of principal stretches. By working with the eigenvalues of the right stretch tensor U, the framework can satisfy objectivity. To satisfy polyconvexity, a sufficient condition for the existence of minimizers of the strain energy in boundary value problems (pending some growth conditions on the strain energy), the framework relies on the nesting of input-convex functions of U, its cofactor cofU, and its determinant det U. To guarantee isotropy and objectivity, we rely on permutation-invariant neural networks known as Holder deep power sets. In particular, we embed input-convex neural networks into the deep-set formulation, yielding symmetric convex functions of the eigenvalues of U, and of its cofactor cofU. The framework accurately captures synthetic and experimental data, both within and outside of the training range of deformations. The framework can be readily implemented into finite element packages such as Jax-FEM [50] or Florence, as we do here [49].

In recent years, numerous data-driven constitutive models have been proposed, primarily formulated in terms of the invariants of the right Cauchy-Green deformation tensor, C. Notable exceptions include the constitutive artificial neural networks by St. Pierre et al. [17] and the automated model discovery framework EUCLID [14]. However, these approaches extend the Ogden model by expressing the strain energy as a linear combination of multiple Ogden terms [16, 19], rather than providing a truly general material representation in terms of principal stretches. While such an Ogden-like expansion can describe a broad class of materials, it remains a specialized form and may fail in certain cases [51]. Furthermore, the commonly used expansions, Eq. (9), completely disregard the dependence on cofF.

![](images/2c831799d9e55ace8eacb976201011a8b53e3066071fc96405ef914abe05cc13.jpg)  
Figure 10: $\sigma _ { x x }$ in the Cook’s membrane model for the ground truth Ogden model (left) and the trained $\lambda$ -PANN (right).

Interestingly, the general Ogden material [21, 22], includes both contributions from C and AdjC (closely related to cofF),

$$
\Psi (\boldsymbol {F}) = \sum_ {i = 1} ^ {m} a _ {i} \operatorname {t r} \left(\boldsymbol {C} ^ {a _ {i} / 2}\right) + \sum_ {j = 1} ^ {n} b _ {j} \operatorname {t r} \left(\left(\operatorname {A d j} \boldsymbol {C}\right) ^ {b _ {j} / 2}\right) + \Gamma (\det  \boldsymbol {F}), \tag {23}
$$

with

$$
\operatorname {t r} \left(\boldsymbol {C} ^ {a / 2}\right) = \lambda_ {1} ^ {a} + \lambda_ {2} ^ {a} + \lambda_ {3} ^ {a}
$$

$$
\operatorname {t r} \left((\operatorname {A d j} \boldsymbol {C}) ^ {b / 2}\right) = \left(\lambda_ {1} \lambda_ {2}\right) ^ {b} + \left(\lambda_ {1} \lambda_ {3}\right) ^ {b} + \left(\lambda_ {2} \lambda_ {3}\right) ^ {b}. \tag {24}
$$

However, this general expression is almost never used by practitioners. Our additive expansion, explored in Fig. 6, is closely related to Eq. (23), but instead of powers of the eigenvalues of U and cofU we employ the more general ICNN functions $\psi _ { { \bf F } } , \psi _ { \mathrm { c o f } { \bf F } }$ . The results in Fig. 6 show that this additive decomposition is still limiting because it is unable to capture other nonlinear coupling terms. A fully nested structure was necessary to obtain a general functional form with excellent performance across all cases (see Fig. 6).

Invariant-based data-driven models have proven effective in representing a wide range of materials. However, it remained unexplored whether similarly flexible formulations could be formulated in terms of principal stretches. By capturing arbitrary convex symmetric functions with the convolution of deep Holder sets and ICNNs, it is unsurprising that the $\lambda$ -PANN model performs comparably to the invariant-based $\mathcal { T }$ -PANN when tested against synthetic and

![](images/2434222828971029a01e0cc34873931524be63943494c41e8b029ab7f2e1e514.jpg)  
Figure 11: $R ^ { 2 }$ between true $\sigma _ { x x }$ coming from the ground truth Ogden model and the predicted $\sigma _ { x x }$ obtained by using the trained $\lambda$ -PANN over all nodes of the Cook’s membrane problem.

experimental data. Notably, $\lambda$ -PANNs matched the performance of $\mathcal { T }$ -PANN even when trained on data generated from an invariant-based model. However, when the data originated from an Ogden model, $\lambda$ -PANNs outperformed the $\mathcal { T }$ -PANN, particularly in extrapolation tasks. The $\lambda$ -PANN architecture also captured the experimental data with high accuracy and generalized well to unseen loading modes. This suggests that while both frameworks are highly flexible and capable of capturing complex material behavior, $\lambda$ -PANNs may offer a slight advantage

The performance of the $\lambda$ -PANN was sensitive to the choice of hyperparameters. As mentioned above, the additive structure was unable to capture the synthetic examples, and a fully nested architecture was needed. For the fully nested $\lambda$ -PANN, performance was influenced by the deep power set exponent $p = 1 , 2 , 3$ and whether the $p$ -norm operated on the convex function $\phi$ . Our results indicate that $p = 3$ with $\phi$ led to the best performance, achieving faster convergence compared to cases without $\phi$ and lower $p$ . This raises the question of whether even larger values of $p$ could further improve performance. As $p$ increases, the formulation approaches the max norm, which is somewhat counterintuitive as it suggests that emphasizing the largest eigenvalue could yield the best constitutive model, but this remains to be tested.

While a fully nonlinear architecture was required, this did not imply an excessively large number of parameters. The intrinsic dimensionality of the data is relatively low. This is clear in synthetic data cases where the ground truth is represented with a small number of parameters, but it is expected in the experimental data cases as well [10, 13]. In the synthetic cases, Fig. 2 shows that even using a single layer in each of $\psi _ { \mathbf { F } } , \psi _ { \mathrm { c o f } \mathbf { F } } , \psi ^ { N N }$ achieves a low loss. This is likely related to the nonlinear nesting of functions in the architecture. In the experimental case, for which we used the architecture with two layers in each neural network, we applied $L _ { 0 }$ regularization to enforce sparsity [10], reducing the number of parameters to approximately $1 0 ^ { 1 }$ . Thus, while fully nonlinear nesting is essential, achieving strong performance with a relatively small number of parameters is still possible.

We implemented the $\lambda$ -PANN model into a finite element package. However, caution is required when computing the tangent stiffness, as it involves derivatives of the eigenvectors, which may not be uniquely defined when eigenvalues are repeated. This challenge is inherent not only to data-driven models but also to analytical models in terms of the principal stretches. Nevertheless, our finite element implementation showed no issues due to the usage of automatic differentiation on the strain energy function evaluated on numerically perturbed eigenvalues.

This work is not without limitations. One limitation is the restriction to isotropic functions, whereas many soft materials, including biological tissues, exhibit anisotropy. Invariant-based models offer a natural advantage in this regard, as pseudo-invariants that account for material symmetries can be readily identified. Moving forward, an important direction would be to establish a corresponding set of invariants in terms of eigenvalues and structural tensors. Even within the isotropic setting, however, the present formulation represents the most general principal-stretch-based model, go-

ing even beyond the general Ogden expansion Eq. (23), which has remained the most common principal-stretch model for over fifty years. We anticipate that this work will stimulate further exploration of eigenvalue-based constitutive models, expand the use of data-driven strain energy functions, and lead to extensions accounting for dissipative mechanisms such as damage and viscoelasticity.

# 7 Conclusion

In this study, we introduced a physics-augmented, data-driven constitutive model framework for hyperelastic materials formulated in terms of principal stretches. By leveraging input-convex and permutation-invariant neural networks, we ensured polyconvexity, objectivity, and isotropy in our proposed $\lambda$ -PANN architecture. Our model demonstrated strong performance across synthetic and experimental datasets, accurately capturing stress-strain relationships while generalizing well to unseen deformation modes. Notably, $\lambda$ -PANNs outperformed invariant-based neural network models in extrapolation tasks, particularly when trained on Ogden-generated data.

Our finite element implementation further validated the efficacy of the $\lambda$ -PANN model, yielding stress predictions nearly identical to those of the ground truth Ogden model in the Cook’s membrane benchmark. This highlights the practical applicability of the proposed architecture in real-world computational mechanics problems.

Ultimately, this study advances the use of polyconvex, data-driven approaches in computational mechanics, providing a flexible and physically consistent alternative to existing invariant-based formulations. We anticipate that this work will inspire further research into eigenvalue-based constitutive models, enhancing our ability to model complex material behavior with data-driven methods.

# Data and Code

After the acceptance of this manuscript the code and data will be made available under https://github.com/ FuhgJan/polyConvexPrincipalStrain.

# References

[1] Hanxun Jin, Enrui Zhang, and Horacio D Espinosa. Recent advances and applications of machine learning in experimental solid mechanics: A review. Applied Mechanics Reviews, 75(6):061001, 2023.   
[2] Jan N Fuhg, Govinda Anantha Padmanabha, Nikolaos Bouklas, Bahador Bahmani, WaiChing Sun, Nikolaos N Vlassis, Moritz Flaschel, Pietro Carrara, and Laura De Lorenzis. A review on data-driven constitutive laws for solids. Archives of Computational Methods in Engineering, pages 1–43, 2024.   
[3] Vahidullah Tac¸, Kevin Linka, Francisco Sahli-Costabal, Ellen Kuhl, and Adrian Buganza Tepole. Benchmarking physics-informed frameworks for data-driven hyperelasticity. Computational mechanics, 73(1):49–65, 2024.   
[4] Jamshid Ghaboussi and Djoni Eka Sidarta. New nested adaptive neural networks (nann) for constitutive modeling. Computers and Geotechnics, 22(1):29–52, 1998.   
[5] Trenton Kirchdoerfer and Michael Ortiz. Data-driven computational mechanics. Computer Methods in Applied Mechanics and Engineering, 304:81–101, 2016.   
[6] Yousef Heider, Kun Wang, and WaiChing Sun. So (3)-invariance of informed-graph-based deep neural network for anisotropic elastoplastic materials. Computer Methods in Applied Mechanics and Engineering, 363:112875, 2020.   
[7] Kailai Xu, Daniel Z Huang, and Eric Darve. Learning constitutive relations using symmetric positive definite neural networks. Journal of Computational Physics, 428:110072, 2021.   
[8] Arif Hussain, Amir Hosein Sakhaei, and Mahmood Shafiee. Machine learning-based constitutive modelling for material non-linearity: A review. Mechanics of Advanced Materials and Structures, pages 1–19, 2024.   
[9] Faisal As’ ad, Philip Avery, and Charbel Farhat. A mechanics-informed artificial neural network approach in data-driven constitutive modeling. International Journal for Numerical Methods in Engineering, 123(12):2738– 2759, 2022.   
[10] Jan Niklas Fuhg, Reese Edward Jones, and Nikolaos Bouklas. Extreme sparsification of physics-augmented neural networks for interpretable model discovery in mechanics. Computer Methods in Applied Mechanics and Engineering, 426:116973, 2024.

[11] Vahidullah Tac, Francisco Sahli Costabal, and Adrian B Tepole. Data-driven tissue mechanics with polyconvex neural ordinary differential equations. Computer Methods in Applied Mechanics and Engineering, 398:115248, 2022.   
[12] Vahidullah Tac¸, Manuel K Rausch, Ilias Bilionis, Francisco Sahli Costabal, and Adrian Buganza Tepole. Generative hyperelasticity with physics-informed probabilistic diffusion fields. Engineering with Computers, pages 1–19, 2024.   
[13] Kevin Linka, Markus Hillgartner, Kian P Abdolazizi, Roland C Aydin, Mikhail Itskov, and Christian J Cyron. ¨ Constitutive artificial neural networks: A fast and general approach to predictive data-driven constitutive modeling by deep learning. Journal of Computational Physics, 429:110010, 2021.   
[14] Moritz Flaschel, Huitian Yu, Nina Reiter, Jan Hinrichsen, Silvia Budday, Paul Steinmann, Siddhant Kumar, and Laura De Lorenzis. Automated discovery of interpretable hyperelastic material models for human brain tissue with euclid. Journal of the Mechanics and Physics of Solids, 180:105404, 2023.   
[15] Peiyi Chen and Johann Guilleminot. Polyconvex neural networks for hyperelastic constitutive models: A rectification approach. Mechanics Research Communications, 125:103993, 2022.   
[16] Raymond William Ogden. Large deformation isotropic elasticity–on the correlation of theory and experiment for incompressible rubberlike solids. Proceedings of the Royal Society of London. A. Mathematical and Physical Sciences, 326(1567):565–584, 1972.   
[17] Sarah R St Pierre, Kevin Linka, and Ellen Kuhl. Principal-stretch-based constitutive neural networks autonomously discover a subclass of ogden models for human brain tissue. Brain Multiphysics, 4:100066, 2023.   
[18] Matthew J Lohr, Gabriella P Sugerman, Sotirios Kakaletsis, Emma Lejeune, and Manuel K Rausch. An introduction to the ogden model in biomechanics: benefits, implementation tools and limitations. Philosophical Transactions of the Royal Society A, 380(2234):20210365, 2022.   
[19] Michel Destrade, Luis Dorfmann, and Giuseppe Saccomandi. The ogden model of rubber mechanics: 50 years of impact on nonlinear elasticity. Philosophical Transactions of the Royal Society A, 380(2234):20210332, 2022.   
[20] Paul Steinmann, Mokarram Hossain, and Gunnar Possart. Hyperelastic models for rubber-like materials: consistent tangent operators and suitability for treloar’s data. Archive of Applied Mechanics, 82:1183–1217, 2012.   
[21] H Le Dret. Incompressible limit behaviour of slightly compressible nonlinear elastic materials. ESAIM: Mathematical Modelling and Numerical Analysis, 20(2):315–340, 1986.   
[22] Philippe G Ciarlet. Three-dimensional elasticity. Elsevier, 1988.   
[23] David J Steigmann. On isotropic, frame-invariant, polyconvex strain-energy functions. Quarterly Journal of Mechanics and Applied Mathematics, 56(4):483–491, 2003.   
[24] David Wiedemann and Malte A Peter. Characterization of polyconvex isotropic functions. arXiv preprint arXiv:2304.08385, 2023.   
[25] Adrian S Lewis. Convex analysis on the hermitian matrices. SIAM Journal on Optimization, 6(1):164–177, 1996.   
[26] Masanari Kimura, Ryotaro Shimizu, Yuki Hirakawa, Ryosuke Goto, and Yuki Saito. On permutation-invariant neural networks. arXiv preprint arXiv:2403.17410, 2024.   
[27] Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Poczos, Russ R Salakhutdinov, and Alexander J Smola. Deep sets. Advances in neural information processing systems, 30, 2017.   
[28] Gerhard A Holzapfel. Nonlinear solid mechanics: a continuum approach for engineering science, 2002.   
[29] Alan N Gent. A new constitutive relation for rubber. Rubber chemistry and technology, 69(1):59–61, 1996.   
[30] Hubert M James and Eugene Guth. Theory of the elastic properties of rubber. The Journal of Chemical Physics, 11(10):455–481, 1943.   
[31] Ellen M Arruda and Mary C Boyce. A three-dimensional constitutive model for the large stretch behavior of rubber elastic materials. Journal of the Mechanics and Physics of Solids, 41(2):389–412, 1993.   
[32] John M Ball. Convexity conditions and existence theorems in nonlinear elasticity. Archive for rational mechanics and Analysis, 63:337–403, 1976.   
[33] Matti Schneider. Beyond polyconvexity: an existence result for a class of quasiconvex hyperelastic materials. Mathematical Methods in the Applied Sciences, 40(6):2084–2089, 2017.   
[34] Stephen Boyd and Lieven Vandenberghe. Convex optimization. Cambridge university press, 2004.

[35] Ch Miehe. Aspects of the formulation and finite element implementation of large strain isotropic elasticity. International journal for numerical methods in engineering, 37(12):1981–2004, 1994.   
[36] Husn ¨ u Dal, Funda Aksu Denli, Alp Ka ¨ gan Ac¸an, and Michael Kaliske. Data-driven hyperelasticity, part i: ˘ A canonical isotropic formulation for rubberlike materials. Journal of the Mechanics and Physics of Solids, 179:105381, 2023.   
[37] Phoebus Rosakis. Characterization of convex isotropic functions. Journal of elasticity, 49:257–267, 1997.   
[38] Stefan Hartmann and Patrizio Neff. Polyconvexity of generalized polynomial-type hyperelastic strain energy functions for near-incompressibility. International journal of solids and structures, 40(11):2767–2791, 2003.   
[39] Lennart Linden, Dominik K Klein, Karl A Kalina, Jorg Brummund, Oliver Weeger, and Markus K ¨ astner. Neural ¨ networks meet hyperelasticity: A guide to enforcing physics. Journal of the Mechanics and Physics of Solids, 179:105363, 2023.   
[40] Jan N Fuhg and Nikolaos Bouklas. On physics-informed data-driven isotropic and anisotropic constitutive models through probabilistic machine learning and space-filling sampling. Computer Methods in Applied Mechanics and Engineering, 394:114915, 2022.   
[41] Diederik P Kingma. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.   
[42] Asghar A Jadoon, Karl A Kalina, Manuel K Rausch, Reese Jones, and Jan N Fuhg. Inverse design of anisotropic microstructures using physics-augmented neural networks. arXiv preprint arXiv:2412.13370, 2024.   
[43] Dominik K Klein, Mauricio Fernandez, Robert J Martin, Patrizio Neff, and Oliver Weeger. Polyconvex ´ anisotropic hyperelasticity with neural networks. Journal of the Mechanics and Physics of Solids, 159:104703, 2022.   
[44] Jan N Fuhg, Nikolaos Bouklas, and Reese E Jones. Learning hyperelastic anisotropy from data via a tensor basis neural network. Journal of the Mechanics and Physics of Solids, 168:105022, 2022.   
[45] Leslie RG Treloar. Stress-strain data for vulcanized rubber under various types of deformation. Rubber Chemistry and Technology, 17(4):813–825, 1944.   
[46] P Heuillet and L Dugautier. Modelisation du comportement hyper ´ elastique des caoutchoucs et ´ elastom ´ eres ther- ` moplastiques, compacts ou cellulaires. Genie m ´ ecanique des caoutchoucs et des ´ elastom ´ eres thermoplastiques ` , 1997.   
[47] Christos Louizos, Max Welling, and Diederik P Kingma. Learning sparse neural networks through l 0 regularization. arXiv preprint arXiv:1712.01312, 2017.   
[48] Jan N. Fuhg, Asghar Jadoon, Oliver Weeger, D. Thomas Seidl, and Reese E. Jones. Polyconvex neural network models of thermoelasticity. Journal of the Mechanics and Physics of Solids, 192:105837, 2024.   
[49] florence. https://github.com/romeric/florence, 2025.   
[50] Tianju Xue, Shuheng Liao, Zhengtao Gan, Chanwook Park, Xiaoyu Xie, Wing Kam Liu, and Jian Cao. Jaxfem: A differentiable gpu-accelerated 3d finite element solver for automatic inverse design and mechanistic data science. Computer Physics Communications, page 108802, 2023.   
[51] Afshin Anssari-Benam, Michel Destrade, and Giuseppe Saccomandi. Modelling brain tissue elasticity with the ogden model and an alternative family of constitutive models. Philosophical Transactions of the Royal Society A, 380(2234):20210325, 2022.