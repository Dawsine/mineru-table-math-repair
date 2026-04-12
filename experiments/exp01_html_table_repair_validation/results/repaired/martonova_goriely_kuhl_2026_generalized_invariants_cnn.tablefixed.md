<link rel="stylesheet" href="../../../../node_modules/katex/dist/katex.min.css">

# Generalized invariants meet constitutive neural networks: A novel framework for hyperelastic materials

![](images/e2d5017a7d531203342a3a55d67fa416d06062f5d11ac37195e923c2db1b7ee1.jpg)

Denisa Martonová a ,∗, Alain Goriely b , Ellen Kuhl a,c

a Institute of Applied Mechanics, Friedrich-Alexander-Universität Erlangen-Nürnberg, Erlangen, Germany

b Mathematical Institute, University of Oxford, Oxford, United Kingdom

c Department of Mechanical Engineering, Stanford University, Stanford, CA, United States

## A R T I C L E I N F O

Dataset link: https://github.com/LivingMatterL ab/CANN

Keywords:   
Constitutive modeling   
Machine learning   
Neural networks   
Constitutive neural networks   
Automated model discovery   
Generalized invariants   
Isotropic material

## A B S T R A C T

The major challenge in determining a hyperelastic model for a given material is the choice of invariants and the selection how the strain energy function depends functionally on these invariants. Here we introduce a new data-driven framework that simultaneously discovers appropriate invariants and constitutive models for isotropic incompressible hyperelastic materials. Our approach identifies both the most suitable invariants in a class of generalized invariants and the corresponding strain energy function directly from experimental observations. Unlike previous methods that rely on fixed invariant choices or sequential fitting procedures, our method integrates the discovery process into a single neural network architecture. By looking at a continuous family of possible invariants, the model can flexibly adapt to different material behaviors. We demonstrate the effectiveness of this approach using popular benchmark datasets for rubber and brain tissue. For rubber, the method recovers a stretch-dominated formulation consistent with classical models. For brain tissue, it identifies a formulation sensitive to small stretches, capturing the nonlinear shear response characteristic of soft biological matter. Compared to traditional and neural-network-based models, our framework provides improved predictive accuracy and interpretability across a wide range of deformation states. This unified strategy offers a robust tool for automated and physically meaningful model discovery in hyperelasticity.

## 1. Introduction

The accurate characterization of hyperelastic materials is essential in both engineering and biomechanics, particularly for materials such as rubber, silicone, and soft biological tissues. These materials undergo large deformations, and capturing their mechanical response requires constitutive models that accurately describe stress–strain behavior under a wide range of loading conditions. Modeling this behavior is critically important in soft robotics, wearable devices, automotive components, and personalized biomedical simulations, where predictive fidelity under multiaxial stress states is essential.

The mechanical behavior of hyperelastic solids is typically encoded in a strain energy function ?? whose derivatives can be used to map the deformation gradient onto the local stress state. For isotropic incompressible hyperelastic materials, classical models commonly express the strain energy function ?? in terms of the first and second invariants $I _ { 1 }$ and $I _ { 2 }$ of the right Cauchy–Green deformation tensor. Several commonly used isotropic hyperelastic models rely on different combinations of these invariants. The neo-Hookean model depends solely on $I _ { 1 }$ (Rivlin, 1948), the Blatz–Ko model on $I _ { 2 }$ (Blatz and Ko, 1962), the Mooney–Rivlin model combines $I _ { 1 }$ and $I _ { 2 }$ (Mooney, 1940), and the Yeoh model incorporates only $I _ { 1 } ,$ but uses it in a higher-order polynomial expansion (Yeoh, 1993). While these models offer analytical convenience and they are useful for moderate deformations, they often generalize poorly to multiaxial or shear-dominated loading regimes, particularly at large strains (Guo and Sluys, 2013; Melly et al., 2021).

To improve the expressivity and predictive power of constitutive models, recent advances have focused on data-driven approaches, such as neural networks trained to approximate the strain energy function directly from experimental observations. These strategies include constitutive artificial neural networks (CANNs) (Linka et al., 2021; Linka and Kuhl, 2023; Linka et al., 2023), physics-informed neural networks (PINNs) (Raissi et al., 2019; Henkes et al., 2022), or physics-augmented neural networks (PANNs) (Linden et al., 2023) and encode physical constraints such as material frame indifference throughout the careful selection of invariant-based inputs and network architecture. In principal-stretch-based models, neural networks use principal stretches as input (St. Pierre et al., 2023; Tepole et $\mathrm { a l . , }$ 2025). This formulation allows for a high degree of flexibility and has proven effective in modeling soft tissues, where mechanical responses are strongly nonlinear. Very recently, material fingerprinting, a novel technology that abandons the use of neural networks and avoids solving nonlinear optimization problems, has been proposed as an effective alternative model discovery (Flaschel et al., 2025).

A notable limitation of these model discovery approaches is the reliance on a fixed invariant or a fixed principal stretch basis. This assumption constrains model expressiveness and may introduce bias, particularly when critical deformation modes are underrepresented in the calibration dataset. An alternative is the use of generalized invariants (Anssari-Benam et al., 2024),

<a id="eq-1"></a>
$$
\mathcal { J } _ { \alpha } = \sum _ { i = 1 } ^ { 3 } \lambda _ { i } ^ { \alpha } , \quad \mathrm { a n d } \quad \kappa _ { \alpha } = \prod _ { i = 1 } ^ { 3 } \lambda _ { i } ^ { \alpha }\tag{1}
$$

where the generalized invariants are parameterized in terms of a continuous exponent $\alpha \in \mathbb { R }$ . This formulation allows for both compressible materials, for which the set $\{ \mathcal { I } _ { \alpha } , \mathcal { I } _ { - \alpha } , \mathcal { K } _ { \alpha } \}$ forms a complete set of invariants and for incompressible materials, where we can use $\{ \mathcal { I } _ { \alpha } , \mathcal { I } _ { - \alpha } \}$ and, naturally, $\mathcal { K } _ { \alpha } = I _ { 3 } = 1$ . In the incompressible case, we recover the classical formulation with $\alpha = 2$ yielding the first invariant $\mathcal { I } _ { 2 } = I _ { 1 }$ and $\alpha = - 2$ yielding the second invariant $\begin{array} { r } { J _ { - 2 } = I _ { 2 } . } \end{array}$ This concept holds the potential to discover new generalized-invariant–based models that better match experimental data. A notable widely used example is the Ogden model (Ogden, 1972), which expresses the strain energy function as a weighted sum of powers of the principal stretches, hence a sum of generalized invariants. Indeed, we can rewrite

<a id="eq-2"></a>
$$
\psi = \sum _ { j = 1 } ^ { n } \frac { \mu _ { j } } { \alpha _ { j } } \left( \lambda _ { 1 } ^ { \alpha _ { j } } + \lambda _ { 2 } ^ { \alpha _ { j } } + \lambda _ { 3 } ^ { \alpha _ { j } } - 3 \right) = \sum _ { j = 1 } ^ { n } \frac { \mu _ { j } } { \alpha _ { j } } \left( \mathcal { I } _ { \alpha _ { j } } - 3 \right) .\tag{2}
$$

A recent study proposed a two-step procedure to identify the optimal exponent ?? and subsequently fit the corresponding strain energy function (Anssari-Benam et al., 2024). While the resulting model is physically interpretable, this strategy demands full and accurate stress–stretch measurements across multiple loading configurations. Moreover, this method requires the strain energy function to be defined a priori in terms of the generalized invariants. At the same time, another study proposed a comprehensive analysis of how the choice of invariants affects model robustness in PANNs and classical neural network formulations (Dammaß et al., 2025). Findings from this study revealed that a model built solely on $I _ { 1 }$ generalizes poorly under multiaxial tests, even if it fits uniaxial data well. These observations align with earlier experimental comparisons (Rosen and Jiang, 2019) and underscore the necessity of using both $I _ { 1 }$ and $I _ { 2 }$ to construct stable and predictive constitutive models.

Despite these insights, important questions remain unresolved: Can we discover constitutive models that depend on a single generalized invariant and sufficiently explain the data? If such models exist, what is the appropriate form of the generalized invariant, and how does it enter the strain energy definition? If not, what is the best set of generalized invariants that capture essential features of the material response and allow for a compact formulation of the strain energy function?

To address these questions, we propose a novel framework that simultaneously discovers the best generalized invariant, the best strain energy format, and the best parameters. Our approach generalizes previous constitutive neural networks and extends generalized-invariant–based strategies by making the parameter ?? a trainable variable within the neural network. This flexibility allows the network to adaptively explore a continuous space of invariant formulations and fit a physically consistent strain energy function, all directly from experimental stretch–stress data. Importantly, unlike the traditional two-step procedure, our approach discovers the generalized invariant and the format of the strain energy function simultaneously. We validate our method on benchmark data for rubber and brain tissue as examples of engineering and biological soft isotropic materials.

## 2. Methods

## 2.1. Generalized invariant framework for constitutive model discovery

We frame constitutive model discovery within the theory of finite hyperelasticity. For a deformation described by a smooth mapping $\varphi : B _ { 0 } \to B ,$ the deformation gradient is defined as $\mathbf { F } = \nabla \varphi ,$ mapping line elements from the reference configuration $\scriptstyle B _ { 0 }$ to the current configuration . The right Cauchy–Green deformation tensor $\mathbf { C } = \mathbf { F } ^ { \top }$ ⋅ ?? characterizes the local stretch and distortion independent of rigid body motions. In the following, we consider constitutive models for incompressible isotropic hyperelastic materials. In the classical theory, we express the strain energy function ?? in terms of the classical invariants of the right Cauchy–Green deformation tensor,

<a id="eq-3"></a>
$$
\begin{array} { r } { I _ { 1 } = \operatorname { t r } ( \mathbf { C } ) \quad \mathrm { a n d } \quad I _ { 2 } = \frac { 1 } { 2 } [ \operatorname { t r } ^ { 2 } ( \mathbf { C } ) - \operatorname { t r } ( \mathbf { C } ^ { 2 } ) ] . } \end{array}\tag{3}
$$

However, recent work introduces a more flexible family of invariant measures (Anssari-Benam et al., 2024),

<a id="eq-4"></a>
$$
\mathcal { I } _ { \alpha } = \sum _ { i = 1 } ^ { 3 } \lambda _ { i } ^ { \alpha } ,\tag{4}
$$

where $\lambda _ { i }$ are the principal stretches and $\alpha \in \mathbb { R }$ is a trainable material parameter. This formulation elegantly generalizes the classical invariants: We recover $I _ { 1 }$ for $\alpha = 2$ and $I _ { 2 }$ for $\alpha = - 2$

## 2.1.1. Two-step approach

The initial method relies on a two-step approach that first identifies an optimal exponent ?? in (4) and then fits a specific strain energy function $\psi = \psi ( \mathcal { I } _ { \alpha } )$ to the data (Anssari-Benam et al., 2024). In the first step, an optimal generalized invariant exponent ?? is found independently of any specific choice of strain energy function $\psi$ via so-called pseudo-universal relationships. This is accomplished by leveraging the fact that, under certain loading conditions, such as biaxial extension, a strain-energy-independent stress quotient can be formulated when the strain energy function depends on a single invariant. To illustrate this strategy, we start from the general expression for the Cauchy stress tensor ?? in terms of a generalized invariant ${ \mathcal { I } } _ { \alpha }$ ,

<a id="eq-5"></a>
$$
\boldsymbol { \sigma } = \frac { \partial \psi } { \partial \mathcal { T } _ { \alpha } } \frac { \partial \mathcal { I } _ { \alpha } } { \partial \mathbf { F } } \cdot \mathbf { F } ^ { \intercal } - p \mathbf { I } ,\tag{5}
$$

where $p$ is the hydrostatic pressure and ?? is the identity tensor. In the specific case of a biaxial extension with stretches $\lambda _ { 1 }$ and $\lambda _ { 2 }$ in two orthogonal directions and zero traction in the out-of-plane direction, $\sigma _ { 3 3 } = 0 ;$ , the deformation gradient takes the following explicit form

<a id="eq-6"></a>
$$
\mathbf { F } = \mathrm { d i a g } \{ \lambda _ { 1 } , \lambda _ { 2 } , ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 } \} ,\tag{6}
$$

based on the plane-stress assumption. Under these loading conditions, the principal components of the Cauchy stress tensor become

<a id="eq-7"></a>
$$
\sigma _ { 1 1 } = \frac { \partial \psi } { \partial J _ { \alpha } } \alpha [ \lambda _ { 1 } ^ { \alpha } - ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - \alpha } ] \quad \mathrm { a n d } \quad \sigma _ { 2 2 } = \frac { \partial \psi } { \partial J _ { \alpha } } \alpha [ \lambda _ { 2 } ^ { \alpha } - ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - \alpha } ] .\tag{7}
$$

In the ratio of the two stress components, the unknown derivative $\partial \psi / \partial { \mathcal { I } } _ { \alpha }$ cancels, and the quotient depends only on ?? and the stretches $\lambda _ { 1 }$ and $\lambda _ { 2 } ,$

<a id="eq-8"></a>
$$
\frac { \sigma _ { 1 1 } } { \sigma _ { 2 2 } } = \frac { \lambda _ { 1 } ^ { \alpha } - ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - \alpha } } { \lambda _ { 2 } ^ { \alpha } - ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - \alpha } } .\tag{8}
$$

Alternatively, we could use the chain rule by first computing the derivatives of the generalized invariants with respect to the classical first and second invariants (Anssari-Benam et al., 2024). The expression in (8) is entirely independent of the form of the strain energy function, making it suitable to directly estimate the power ??. For a dataset of measured stress components $\hat { \sigma } _ { 1 1 } , \hat { \sigma } _ { 2 2 }$ and corresponding stretches $\lambda _ { 1 } , \lambda _ { 2 }$ , the loss function is defined as

<a id="eq-9"></a>
$$
L _ { 1 } \left( \boldsymbol { \alpha } ; \mathbf { F } \right) = \frac { 1 } { n _ { \mathrm { d a t a } } } \sum _ { i = 1 } ^ { n _ { \mathrm { d a t a } } } \left\| \frac { \sigma _ { 1 1 } ( \mathbf { F } _ { i } , \boldsymbol { \alpha } ) } { \sigma _ { 2 2 } ( \mathbf { F } _ { i } , \boldsymbol { \alpha } ) } - \frac { \hat { \sigma } _ { 1 1 } } { \hat { \sigma } _ { 2 2 } } \right\| _ { 2 } ^ { 2 } \quad \longrightarrow \quad \operatorname* { m i n } .\tag{9}
$$

Minimizing this loss with respect to ?? yields the optimal exponent $\alpha ^ { * }$ that captures the material’s generalized invariance behavior based purely on experimental stress data. Importantly, this identification of ?? is performed without any assumption about the specific form of the strain energy function $\psi .$ . In the second step, the optimal exponent $\alpha ^ { * }$ is identified and the stress quotient method in the first step is used to select and fit arbitrary stress–strain data to a closed-form strain energy function ?? that only depends on the generalized invariant $\begin{array} { r } { \mathcal { I } _ { \alpha ^ { * } } = \sum _ { i = 1 } ^ { 3 } \lambda _ { i } ^ { \alpha ^ { * } } } \end{array}$ . There are two possible choices (Anssari-Benam et al., 2024), the one-term Ogden-type strain energy (Ogden, 1972),

<a id="eq-10"></a>
$$
\psi ^ { \mathrm { O G } } = \frac { \mu _ { j } } { \alpha ^ { * } } \left( \mathcal { I } _ { \alpha ^ { * } } - 3 \right) ,\tag{10}
$$

where $\mu > 0$ is a stress-like material constant, and the one-term Anssari-Benam strain energy (Anssari-Benam, 2023),

<a id="eq-11"></a>
$$
\psi ^ { \mathrm { A B } } = \frac { 3 ( n - 1 ) } { 2 n } \mu N \left[ \frac { 1 } { 3 N ( n - 1 ) } \left( \mathcal { I } _ { \alpha ^ { * } } - 3 \right) - \ln \left( \frac { \mathcal { I } _ { \alpha ^ { * } } - 3 N } { 3 - 3 N } \right) \right] ,\tag{11}
$$

where $n > 0$ and $N > 0$ are additional dimensionless model parameters. Notably, when $N \to \infty$ , we recover the one-term Ogden model in (10). Given a fixed $\alpha ^ { * }$ from the first step, we identify the model parameters $\mathbf { w } = \{ \mu \} \ \mathrm { o r } \ \mathbf { w } = \{ n , N \}$ , by minimizing the loss function,

<a id="eq-12"></a>
$$
L _ { 2 } ( \mathbf { w } ; \mathcal { I } _ { \alpha ^ { * } } ( \mathbf { F } ) ) = \frac { 1 } { n _ { \mathrm { d a t a } } } \sum _ { i = 1 } ^ { n _ { \mathrm { d a t a } } } \| \boldsymbol { \sigma } ^ { \alpha } ( \mathcal { I } _ { \alpha ^ { * } } ( \mathbf { F } _ { i } ) , \mathbf { w } ) - \hat { \boldsymbol { \sigma } } _ { i } \| _ { 2 } ^ { 2 }  \operatorname* { m i n } .\tag{12}
$$

where $\pmb { \sigma } ^ { \alpha }$ are the modeled Cauchy stresses according to (5) for a specific strain energy function $\psi ^ { \mathrm { O G } }$ in (10) or $\psi ^ { \tt A B }$ in (11) and $\hat { \pmb { \sigma } } _ { i }$ denote the measured data.

![](images/33675b70da216bde0fa54f7d4c75079a6241d334d49c4f24ee6cfb5a05d36b12.jpg)  
<a id="fig-1"></a>
Fig. 1. GI-CANN network architecture, where  is the set of all exponents $\alpha _ { k }$ of stretches $\lambda _ { i } ; { \mathcal { M } }$ is the set of all powers of generalized invariants $\mathcal { I } _ { \alpha _ { k } } ; \mathcal { N }$ is the set of all functions applied to powers of generalized invariants; ?? are all network weights or model parameters.

Overview of isotropic and incompressible constitutive neural network types. The table contrasts how each model type determines its invariant feature set , processes these invariants as input, applies transformations in layered neural architectures, and produces the final form of the strain energy function ??. Our proposed method (bottom row) learns the generalized exponent ?? and strain energy function ?? simultaneously, enabling autonomous model discovery.
Table (repaired from HTML)

| Isotropic incompressible CANN/model type | S determination | Input (generalized invariants) | 1st layer M (powers) | 2nd layer $\mathcal { N }$ (functions) | Output (strain energy function) |
| --- | --- | --- | --- | --- | --- |
| SI-CANN (Linka and Kuhl, 2023) | a priori given $S = \{ - 2 , 2 \}$ | $\begin{array} { r } { \mathcal { I } _ { 2 } = I _ { 1 } , } \end{array}$ $\mathcal { I } _ { - 2 } = I _ { 2 }$ | {1,2} | {id, exp, ln} | $\psi ( \mathcal { I } _ { 2 } , \mathcal { I } _ { - 2 } , \mathbf { w } )$ |
| PS-CANN (St. Pierre et al., 2023) | a priori given $S = \{ - n , \dots , n \}$ | $\mathcal { I } _ { - 3 0 } , \ldots , \mathcal { I } _ { 1 0 }$ | {1} | {id} | $\psi ( { \mathcal { I } } _ { - n } , \ldots , { \mathcal { I } } _ { n } , \mathbf { w } )$ |
| two-step approach (Anssari-Benam et al., 2024) | via minimization in step $1 , S = \{ \alpha ^ { * } \}$ | ${ \mathcal { I } } _ { \alpha ^ { * } }$ | {1} | $\{ \operatorname { i d } , f _ { \mathrm { A B } } \}$ | $\psi ^ { \mathrm { O G } } ( { \mathcal { I } } _ { \alpha ^ { * } } ) \ \mathrm { o r }$ $\psi ^ { \mathrm { A B } } ( { \mathcal { I } } _ { \alpha ^ { * } } )$ |
| GI-CANN | α trainable parameter ${ \mathcal { S } } = \mathbb { R }$ | $\{ \mathcal { I } _ { \alpha _ { k } } \} _ { \alpha _ { k } \in \mathbb { R } }$ | {1} | {id, exp, ln} | $\psi ( \mathcal { I } _ { \alpha ^ { * } } , \mathbf { w } , \alpha ^ { * } )$ |


## 2.2. Constitutive neural networks for model discovery

To circumvent the need for a predefined strain energy function form and a sequential two-step identification procedure, we propose the generalized-invariant-based CANN (GI-CANN), which enables simultaneous learning of both, the optimal input invariants and the corresponding strain energy function directly from stress–strain data measured during arbitrary deformations. [Fig. 1](#fig-1) sketches the generalized architecture of the GI-CANN proposed in this study.

In a preprocessing step, we specify a set of exponents $S \subset \mathbb { R }$ that are either fixed or that the network discovers during training. From the measured deformation modes, characterized by the deformation gradient ??, we then evaluate the generalized invariants $\begin{array} { r } { \mathcal { I } _ { \alpha _ { k } } = \sum _ { i = 1 } ^ { 3 } \lambda _ { i } ^ { \alpha _ { k } } } \end{array}$ for every $\alpha _ { k } \in S .$ . The first network layer ensures a stress-free reference state by first subtracting the trace of the identity tensor, $\operatorname { t r } ( \mathbf { I } ) = 3 ,$ , and then applying powers to these corrected invariants. The second layer subjects these quantities to convex functions $\mathrm { f _ { n } }$ with $n \in \mathcal N _ { : }$ , for example the identity $\mathbf { f } _ { \mathrm { i d } } ( \circ ) = \circ _ { \mathrm { : } }$ , the natural logarithm $\mathrm { f _ { l n } } = \ln ( 1 - \circ ) ;$ , or the exponential function $\mathrm { f _ { e x p } = e x p ( o ) - 1 } .$ . Subsequently, the layers combine the transformed features and yield the generalized strain energy function,

<a id="eq-13"></a>
$$
\psi = \sum _ { \alpha _ { k } \in S } \mathrm { w } _ { k } ^ { \mathrm { i d } } \left[ \mathcal { I } _ { \alpha _ { k } } - 3 \right] + \mathrm { w } _ { k , 2 } ^ { \mathrm { e x p } } \left[ \exp \left( \mathrm { w } _ { k , 1 } ^ { \mathrm { e x p } } \left[ \mathcal { I } _ { \alpha _ { k } } - 3 \right] \right) - 1 \right] + \mathrm { w } _ { k , 2 } ^ { \mathrm { l n } } \left[ \mathrm { l n } \left( 1 - \mathrm { w } _ { k , 1 } ^ { \mathrm { l n } } \left[ \mathcal { I } _ { \alpha _ { k } } - 3 \right] \right) \right] .\tag{13}
$$

Here, we treat both the weights $\mathbf { w } = \{ \mathbf { w } _ { k } ^ { \mathrm { i d } } , \mathbf { w } _ { k , 1 } ^ { \mathrm { e x p } } , \mathbf { w } _ { k , 2 } ^ { \mathrm { e x p } } , \mathbf { w } _ { k , 1 } ^ { \mathrm { l n } } , \mathbf { w } _ { k , 2 } ^ { \mathrm { l n } } \}$ and the exponents $S = \{ \alpha _ { k } \}$ as trainable parameters, subject to the following loss function,

<a id="eq-14"></a>
$$
L ( \alpha , { \bf w } ; { \bf F } ) = \frac { 1 } { n _ { \mathrm { d a t a } } } \sum _ { i = 1 } ^ { n _ { \mathrm { d a t a } } } \| \sigma ^ { \alpha } ( \mathcal { I } _ { \alpha } ( \mathbf { F } _ { i } ) , { \bf w } ) - \hat { \sigma } _ { i } \| _ { 2 } ^ { 2 } + r \| { \bf w } \| _ { 1 }  \mathrm { m i n } ,\tag{14}
$$

We add an $L _ { 1 }$ -type regularization term, ${ r } \| \mathbf { w } \| _ { 1 }$ , to our loss function to induce model sparsity and increase interpretability (McCulloch et al., 2024). In the following, we set $r = 0 . 0 1$ (Martonová et al., 2025, 2024; Vervenne et al., 2025). By learning the exponent ?? directly from the data, the GI-CANN eliminates the sequential procedure of the two-step approach (Anssari-Benam et al., 2024) and dispenses with any a priori assumption on the form of the strain energy function. Moreover, the GI-CANN subsumes earlier constitutive neural network approaches as special cases. If we restrict the exponent set to the classical values, $s ~ = ~ \{ - 2 , 2 \}$ , the architecture reduces to the standard-invariant-based CANN (SI-CANN) (Linka and Kuhl, 2023; Linka et al., 2023). Conversely, prescribing a large discrete grid of integer exponents, $S = \{ - n , \dots , n \}$ , while exclusively activating $\mathrm { f _ { i d } }$ in the second layer recovers the principal-stretch-based CANN (PS-CANN) (St. Pierre et al., 2023). Table 1 summarizes the key differences between these architectures and highlights how our new GI-CANN integrates and generalizes both by unifying invariant selection and strain energy function identification in a single, data-driven optimization procedure. The GI-CANN naturally provides a flexible framework that generalizes well to common isotropic constitutive models by expressing their strain energy functions as specific cases of the strain energy function in (13), see [Table 2](#table-2) for an overview.

<a id="table-2"></a>
Table 2  
Common isotropic incompressible constitutive models expressed as specific cases of GI-CANN strain energy function, see [Eq. (13)](#eq-13).
Table (repaired from HTML)

| Model | Strain energy function ψ | Exponents S | Powers M | Functions $\mathcal { N }$ |
| --- | --- | --- | --- | --- |
| Blatz-Ko | $\mathrm { w } _ { 1 } ^ { \mathrm { i d } } [ \mathcal { I } _ { - 2 } - 3 ]$ | {−2} | {1} | id |
| Demiray | $\mathbf { w } _ { 1 } ^ { \mathrm { e x p } } \left[ \mathrm { e x p } \left( \mathbf { w } _ { 2 } ^ { \mathrm { e x p } } [ \mathcal { I } _ { 2 } - 3 ] \right) - 1 \right]$ | {2} | {1} | exp |
| Gent | $\mathbf { w } _ { 1 } ^ { \mathrm { i n } } \ln \left( 1 - \mathbf { w } _ { 2 } ^ { \mathrm { i n } } [ \mathcal { I } _ { 2 } - 3 ] \right) ^ { \prime }$ | {2} | {1} | ln |
| Holzapfel | $\begin{array} { r } { \ w _ { 1 } ^ { \mathrm { { e x p } } } \left[ \mathrm { { e x p } } \left( { \mathrm { w } } _ { 2 } ^ { \mathrm { { e x p } } } [ { \mathcal { I } } _ { 2 } - 3 ] ^ { 2 } \right) - 1 \right] } \end{array}$ | {2} | {2} | exp |
| Mooney-Rivlin | $\mathrm { w } _ { 1 } ^ { \mathrm { i d } } [ \mathcal { J } _ { 2 } - 3 ] + \mathrm { w } _ { 2 } ^ { \mathrm { i d } } [ \mathcal { J } _ { - 2 } - 3 ]$ | {2, −2} | {1} | id |
| neo-Hookean | $\mathrm { w } _ { 1 } ^ { \mathrm { i d } } [ \mathcal { I } _ { 2 } - 3 ]$ | {2} | {1} | id |
| one-term Ogden | $\mathrm { w } _ { 1 } ^ { \mathrm { i d } } [ \mathcal { I } _ { \alpha } - 3 ]$ | {α} | {1} | id |


## 2.3. Benchmarking

We demonstrate the features of the proposed approach on two representative experimentally measured datasets for isotropic incompressible materials, rubber (Treloar, 1944) and brain (Budday et al., 2017), see Table A.5 for the specific stress–strain data used in our work. For the rubber dataset, we train the network using uniaxial and equibiaxial extension data and test it on pure shear data. For the brain dataset, we train the model on uniaxial tension and compression data and test it on simple shear data. The generalized invariants and Cauchy stress have the following formats. For uniaxial extension or compression with the principal stretches $\lambda _ { 1 }$ and $\lambda _ { 2 } = \lambda _ { 3 } = \lambda _ { 1 } ^ { 1 / 2 }$ , we obtain

<a id="eq-15"></a>
$$
\mathcal { I } _ { \alpha } = \lambda _ { 1 } ^ { \alpha } + 2 \lambda _ { 1 } ^ { - \alpha / 2 } \quad \mathrm { a n d } \quad \sigma _ { 1 1 } = \alpha \frac { \partial \psi } { \partial \mathcal { I } _ { \alpha } } \left( \lambda _ { 1 } ^ { \alpha } - \lambda _ { 1 } ^ { - \alpha / 2 } \right) .\tag{15}
$$

In the equibiaxial extension where $\lambda _ { 1 } = \lambda _ { 2 }$ and $\lambda _ { 3 } = ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 }$ , Eqs. ([15](#eq-15)) and ([7](#eq-7)) simplify to

<a id="eq-16"></a>
$$
\mathcal { I } _ { \alpha } = 2 \lambda _ { 1 } ^ { \alpha } + \lambda _ { 1 } ^ { - 2 \alpha } \quad \mathrm { a n d } \quad \sigma _ { 1 1 } = \sigma _ { 2 2 } = \alpha \frac { \partial \psi } { \partial J _ { \alpha } } \left( \lambda _ { 1 } ^ { \alpha } - \lambda _ { 1 } ^ { - 2 \alpha } \right) ,\tag{16}
$$

whereas for pure shear deformation where $\lambda _ { 2 } = 1$ and $\lambda _ { 3 } = \lambda _ { 1 } ^ { - 1 }$ , we obtain

<a id="eq-17"></a>
$$
\mathcal { I } _ { \alpha } = \lambda _ { 1 } ^ { \alpha } + 1 + \lambda _ { 1 } ^ { - \alpha } \quad \mathrm { a n d } \quad \sigma _ { 1 1 } = \alpha \frac { \partial \psi } { \partial \mathcal { I } _ { \alpha } } \left( \lambda _ { 1 } ^ { \alpha } - \lambda _ { 1 } ^ { - \alpha } \right) .\tag{17}
$$

Finally, the simple shear test with shear strain ?? results in

<a id="eq-18"></a>
$$
\mathcal { J } _ { \alpha } = 2 \sqrt { 1 + \frac { \gamma ^ { 2 } } { 4 } } + 1 \quad \mathrm { a n d } \quad \sigma _ { 1 2 } = \frac { \alpha } { 2 ^ { \alpha } } \frac { \partial \psi } { \partial \mathcal { J } _ { \alpha } } \frac { \left( \gamma + \sqrt { \gamma ^ { 2 } + 4 } \right) ^ { \alpha } - \left( - \gamma + \sqrt { \gamma ^ { 2 } + 4 } \right) ^ { \alpha } } { \sqrt { \gamma ^ { 2 } + 4 } } .\tag{18}
$$

For both materials, rubber and brain, we conduct model discovery in a staged manner to identify the most relevant generalized invariants. We begin by restricting the strain energy function to depend on a single generalized invariant ${ \mathcal { I } } _ { \alpha _ { + } }$ with a positive exponent $\alpha _ { + } ,$ , corresponding to an $I _ { 1 }$ -like formulation, represented by reddish colors in the visualizations. In a second discovery run, we allow the model to use only a single invariant with a negative exponent $\alpha _ { - } ,$ yielding an $I _ { 2 }$ -like formulation, represented by bluish colors in the visualizations. Finally, we perform model discovery with two generalized invariants simultaneously, one with $\alpha _ { + }$ and one with $\alpha _ { - } ,$ allowing the network to learn a mixed formulation that captures both types of mechanical response. This progression enables us to systematically uncover the generalized invariant most suitable for each material.

To evaluate model performance, we compare the computationally predicted and experimentally measured responses using the coefficient of determination $R ^ { 2 }$ , which quantifies the goodness of fit. We assess and compare the goodness of fit across various approaches, including SI-CANN, PI-CANN and our proposed GI-CANN as well as results from (Dammaß et al., 2025) comparing unconstrained feedforward neural networks (FNN) and fully input convex neural networks (FICNN) using the same training and testing data. We minimize the loss function (14) using the Adam algorithm (Kingma and Ba, 2017).

## 3. Results and discussion

Across both rubber and human brain tissue, models based on generalized invariants $\mathcal { I } _ { \alpha }$ consistently outperform traditional approaches that rely solely on classical invariants such as $I _ { 1 }$ or $I _ { 2 }$ . This performance advantage is apparent in the stress response plots in Figs. 2 and $^ { 3 , }$ and is quantitatively confirmed by the accuracy metrics in Tables 3 and 4. The specific model parameters for rubber and brain are reported in Tables B.6 and B.7.

For the rubber data, the mechanical response is best described by models with positive exponents $\alpha _ { + }$ . These values correspond to an $I _ { 1 } { \mathrm { - } } \mathbf { \Delta } \mathbf { r } \mathbf { p } \mathbf { e }$ behavior, and models based on this formulation yield significantly higher fidelity in reproducing experimental stress–stretch data. In particular, the best model

<a id="eq-19"></a>
$$
\psi = \mathrm { f _ { i d } } \left( \mathcal { I } _ { 1 , 6 7 5 } \right) + \mathrm { f _ { e x p } } \left( \mathcal { I } _ { 1 , 6 7 5 } \right) = 0 . 2 2 7 \mathrm { M P a } \cdot \left( \mathcal { I } _ { 1 , 6 7 5 } - 3 \right) + 0 . 2 9 7 \mathrm { M P a } \cdot \left[ \exp \left( 0 . 1 0 7 \cdot \left( \mathcal { I } _ { 1 , 6 7 5 } - 3 \right) \right) - 1 \right] .\tag{19}
$$

combines an identity function and an exponential term, both formulated on the same generalized invariant $\boldsymbol { \mathcal { I } } _ { \alpha _ { + } ^ { * } }$ with $\alpha _ { + } ^ { * } = 1 . 6 7 5$ . This formulation results in an excellent fit across all deformation modes, achieving an average coefficient of determination $R ^ { 2 } = 0 . 9 9 8 _ { \mathrm { \scriptsize ~ \cdot ~ } }$ , as detailed in [Table 3](#table-3). The visual evidence of this accuracy is confirmed by the first row of Fig. $^ { 2 , }$ particularly in columns three through six, where the modeled responses closely align with the experimental data shown as white circles. Red-shaded regions dominate the visualizations, indicating a strong influence of positive $\alpha _ { + }$ terms on the overall Cauchy stress components. These regions highlight the model’s reliance on $I _ { 1 }$ -like effects. The relative error plots in [Fig. 4](#fig-4) further confirm the accuracy of the discovered model in (19), which outperforms the discovered standard-invariant-based model, $\psi ( I _ { 1 } ) = \mathrm { f _ { i d } } ( I _ { 1 } ) { + } \mathrm { f _ { e x p } } ( I _ { 1 } )$ , with the best performance achieved under uniaxial tension. Compared to the error plots of the Anssari-Benam model (11), our discovered model produces smaller errors at low stretches but larger errors at high stretches. Nevertheless, the strength of the proposed approach lies in its ability to automatically identify a suitable model rather than relying on a priori assumptions about the strain energy function. We can further improve the model predictions by including both positive and negative exponents ??. In these cases, the regularization embedded in the GI-CANN architecture selectively activates only those components that contribute meaningfully to the stress response. This selective activation is particularly evident in models that use the combined invariant set $\{ \mathcal { I } _ { \alpha _ { + } } , \mathcal { I } _ { \alpha _ { - } } \}$ . The two-invariant model achieves a near-perfect fit $R ^ { 2 } = 0 . 9 9 9$ , as shown in the bottom section of [Table 3](#table-3), demonstrating the advantage of incorporating flexible representations of the strain energy function. In contrast, models that use only negative exponents $\alpha _ { - } ,$ intended to reflect $I _ { 2 }$ -like behavior, perform poorly for rubber. These models fail to capture the dominant stretch-induced behavior and yield low accuracy, with average $R ^ { 2 }$ values as low as 0.195 for the FICNN and 0.264 for the GI-CANN. The corresponding visualizations show faint or absent blue regions, confirming the minimal contribution of negative ?? terms to the stress response.

![](images/ddd99818a9fcc944457666e4318b5986606bc12e3d9dadeeab1fd68730e2ddeb.jpg)

![](images/21701ad2ea1c3a4bc0fdf9bd190eb278f3b18411590945e31e941bf40fb64179.jpg)

![](images/18f1055e99dddc9515fe2859bcc3f39243ac1a74e18dfca27a5a5a951f4c9f1c.jpg)

![](images/0cbece5c4fd466d340ccaba89a81def3eadf8dfaf81b782544326474e47526ee.jpg)

![](images/a8dd35c655d097950a5f3ae39ebb4c0ec4e1e6b8516ae9bd0dd42d8ebf7bf6da.jpg)

![](images/1300d76e15caf765f131d8fd1d9e26287129639337693508bedf34bbff03ec9c.jpg)

![](images/37efa41e39db3df6406fdc7e4b957817bedd7c173ab0511d519c83438b9f4ed9.jpg)

![](images/564d6d25c6911a0cdfc0cc1fd2c69040763a4ef22ba3a6f3107612fa78753c16.jpg)

![](images/470b2216118882c8113f5b2d3c3ad97ef792509080f185dae502aa485dda842c.jpg)

![](images/60d1e00546cd8639a120849e9c4a21f15dc0415846a386e5cb343b50cadb9337.jpg)

![](images/de1981909cf79cc2564b2f69a0c322d606e3fb034da668ef31eb3573f6c6f70c.jpg)

![](images/ff3d6faa536fb43ec4367a682f6df3945d3accbbc078eda791149e0af4185fcf.jpg)

![](images/c7c365c1c0612d184499ee9136d58c36b07718b05b028246ddfbe0d8a2fbf141.jpg)

![](images/12c7e577b27210fb7da24e7befbf61d3cb6ed6802f6d988e7091a35b7dd458da.jpg)

![](images/5f47070309b0b40afa28abb6cbcc60d67af69c24a8c5c06a6215ef7abae2549d.jpg)

![](images/47f3f06b07abe449d8a34584273dce113e100a6f50e1e455962a214516483ed8.jpg)

![](images/ccb3550ddecd3b5aed3bfd48ccc98c0474663b8b89727b32147f21c4375c4169.jpg)

![](images/f5f8a4dfd85eb96ebe9f5ecdde1e4799b4c566f53ee4e7e1d90dc7aeed572bd6.jpg)  
<a id="fig-2"></a>
Fig. 2. Stress–stretch response of rubber. Training under uniaxial tension (ut) and equibiaxial tension (bt), and testing under pure shear (ps) yields different strain energy functions ??. Each column represents a loading mode (ut, bt, ps), and each row corresponds to a different set of input generalized invariants . Experimental data are shown as white circles, and colored regions indicate the contributions of the specific terms to the overall modeled Cauchy stress components. The color scale reflects the influence of the parameter ?? used in the definition of $J _ { \alpha } ,$ with blue for negative $\alpha ,$ red for positive $\alpha ,$ and lighter tones indicating smaller values, see legend in Fig. 3.

![](images/18ec031faafec4ff93503ce6d8614eca9e5717349849e60d1e19c895e72cac05.jpg)

![](images/c9d7aec214b123f773b63e28bd88927e80b3732585560144e7b5a306c174b4b9.jpg)

![](images/ca3ef187d7035d978dd8555f2be5bfd383583dff3ebc41decf3336f281603fec.jpg)

![](images/45345879fc205cb81735053c876dba60aa702667002ae6c6f91401f192778c95.jpg)

![](images/23f53c22536302253194d403d6b77efd80fb522e155332dac3e8ad23492e9a44.jpg)

![](images/9d4e87a8d7260973f3a86ae53f3f99abb9e00fe5f14ffbee718a40a13ceee8e3.jpg)

![](images/933deddc40c88d327c7f47b60b02b62b9a0b6f2272150060dd44cc3d2e38adf9.jpg)

![](images/6e78c3d45dbf245adb5a47b3ffd23e3694465a34b60e79511bddc697ff381b11.jpg)

![](images/f65549ae32267edb3bc180aaa91c8e864ea34d14d4c2c3d2c28893054f5a1201.jpg)

![](images/398ecc31711350ba329b7f4c9662ae72152791ea327fb377d5324a5924a4c03a.jpg)

![](images/6e4f88af2d296bf1e14ac0b4130afe39b9f063f8d945849429be62d801425ba1.jpg)

![](images/27ea919e1c5b3788e2f450bc0c7fdaa15be190e184d64308a4f6c87a2a520fdd.jpg)

![](images/adb8fe9b9910aa76e882ecb3f0d9c4e12b62d80f8168be1e90a7300dfbc605e9.jpg)

![](images/3bd5f581fede5443586c3cf8cb63f3eaf6fe5ca1d1614762b2195c61928b781d.jpg)

![](images/7003fe9b67f01489bedfbd0f0f1e64533dc8cf4909034c1bbb6722a2cede2da2.jpg)

![](images/5b810e722f7c30ae42dada8ba7fad75788b33c603416c551c074c906a5afc6a4.jpg)

![](images/c4d33cf38f2e40eacbb0a22d3ff112a8e8d42a0722b9da6072fdb7132bab2354.jpg)

![](images/1d520a20133655ba7966172659d398897ee8597db426791cdac5567d323bd5d6.jpg)

![](images/68b332796a17bcab3af862f8277b94cbe3c1299a29195ea3cb6c046531b099f2.jpg)

![](images/4a4481c2bd580683bcf9696d4df1aeb0670fde9ce104b9afe1b83787196c6977.jpg)

![](images/db3281dc4be5b8a2f204eab73aff51e73455d1dbd67d74574917fb62b2ddc1dd.jpg)  
<a id="fig-3"></a>
Fig. 3. Stress–stretch response of brain tissue. Trained under uniaxial tension (ut) and uniaxial compression (uc), and testing under simple shear (ss) yields different strain energy functions $\psi .$ . Each column represents a loading mode (ut, uc, ss), and each row corresponds to a different set of input generalized invariants . Experimental data are shown as white circles, and colored regions indicate the contributions of the specific terms to the overall modeled Cauchy stress components. The color scale reflects the influence of the parameter ?? used in the definition of $J _ { \alpha } ,$ with blue for negative $\alpha ,$ red for positive $\alpha ,$ and lighter tones indicating smaller values.

<a id="table-3"></a>
Table 3  
Comparison of neural networks performance for rubber (Treloar, 1944) with different neural network approaches and generalized invariants. Training is performed on uniaxial extensions (ut) and equibiaxial extensions (bt), while testing is conducted on pure shear (ps) data.
Table (repaired from HTML)

| neural network type | invariants | exponent | $\overline { { R _ { \mathrm { u t } } ^ { 2 } } }$ | $\overline { { R _ { \mathrm { b t } } ^ { 2 } } }$ | $\overline { { R _ { \mathrm { p s } } ^ { 2 } } }$ | average $\overline { { R ^ { 2 } } }$ |
| --- | --- | --- | --- | --- | --- | --- |
| SI-CANN (Linka and Kuhl, 2023) | $\overline { { J _ { \alpha _ { + } } } }$ | $\overline { { \alpha _ { + } = 2 } }$ | 0.992 | 0.960 | 0.996 | 0.982 |
| FICNN (Damma et al., 2025) | $\mathcal { I } _ { \alpha _ { + } }$ | $\alpha _ { + } = 2$ | 0.987 | 0.966 | 0.954 | 0.969 |
| FNN (Damma et al., 2025) | $\mathcal { I } _ { \alpha _ { + } }$ | $\alpha _ { + } = 2$ | 0.983 | 0.984 | 0.968 | 0.978 |
| GI-CANN | ${ \mathcal { I } } _ { \alpha _ { + } }$ | $\alpha _ { + } ^ { * } = 1 . 6 7 5$ | 0.999 | 0.997 | 0.998 | 0.998 |
| SI-CANN (Linka and Kuhl, 2023) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0 | 0.954 | 0 | 0.318 |
| FICNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0 | 0.585 | 0 | 0.195 |
| FNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0 | 0.790 | 0.589 | 0.460 |
| GI-CANN | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { _ - } ^ { * } = 0 . 1 5 5$ | 0.166 | 0 | 0.627 | 0.264 |
| SI-CANN (Linka and Kuhl, 2023) | ${ \mathcal { I } } _ { \alpha _ { + } } , { \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { + } = 2$ $\alpha _ { - } = - 2$ | 0.994 | 0.984 | 0.952 | 0.977 |
| FICNN (Damma et al., 2025) | $\mathcal { I } _ { \alpha _ { + } } , \mathcal { I } _ { \alpha _ { - } }$ | $\alpha _ { + } = 2$ $\alpha _ { - } = - 2$ | 0.996 | 0.991 | 0.993 | 0.993 |
| FNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { + } } , { \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { + } = 2$ $\alpha _ { - } = - 2$ | 0.997 | 0.998 | 0.958 | 0.984 |
| GI-CANN | ${ \mathcal { I } } _ { \alpha _ { + } } , { \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { \mathrm { + } } ^ { \ast } = 1 . 7 9 7$ $\alpha _ { _ - } ^ { * } = - 0 . 8 7 9$ | 0.998 | 0.999 | 1.000 | 0.999 |


![](images/93bcf0952af33d3f7fb3bbaf7ec56af59ef6f52ed7e2ca0417cfbf93f5469ef9.jpg)

![](images/a3af3a1edfb0c08ab047aea0d37bfc98857577f17a11d7b03a1893c9ca57e7b5.jpg)

![](images/919f2ec06f39e100f5567c06a96bd21f34b9e3817d22ede96b57f56b3d0b2287.jpg)  
<a id="fig-4"></a>
Fig. 4. Relative error plots for rubber models. Comparison between the generalized-invariant-based model $\psi ( \mathcal { I } _ { \alpha } )$ in (19) and a model $\psi ( I _ { 1 } )$ based on the standard invariant $I _ { 1 } .$ . The relative error is computed as $\begin{array} { r } { \big \vert \frac { \sigma _ { i j } ^ { \alpha } - \hat { \sigma } _ { i j } } { \hat { \sigma } _ { i j } } \big \vert \times 1 0 0 , } \end{array}$ , where $\sigma _ { i j } ^ { \alpha }$ and $\hat { \sigma } _ { i j }$ denote the modeled and measured Cauchy stress components, respectively. From left to right: uniaxial tension (ut), equibiaxial tension (bt), and pure shear (ps).

<a id="table-4"></a>
Table 4  
Comparison of neural network performance for brain tissue with different neural network approaches and generalized invariants. Training is performed on uniaxial extension (ut) and uniaxial compression (uc) data, whereas testing is performed on simple shear (ss) data.
Table (repaired from HTML)

| neural network type | invariants | exponent | $\frac { \overline { { R _ { \mathrm { u t } } ^ { 2 } } } } { \mathrm { u t } }$ | $\overline { { R _ { \mathrm { u c } } ^ { 2 } } }$ | $\overline { { R _ { \mathrm { e s } } ^ { 2 } } }$ | average $\overline { { R ^ { 2 } } }$ |
| --- | --- | --- | --- | --- | --- | --- |
| SI-CANN (Linka and Kuhl, 2023) | $\mathcal { I } _ { \alpha _ { + } }$ | $\overline { { \alpha _ { + } = 2 } }$ | 0 | $\overline { { { \bf 0 . 7 0 6 } } }$ | $\overline { { { \bf 0 . 8 7 5 } } }$ | 0.527 |
| FICNN (Damma et al., 2025) | $\mathcal { I } _ { \alpha _ { + } }$ | $\alpha _ { + } = 2$ | 0 | 0.884 | 0 | 0.294 |
| FNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { + } }$ | $\alpha _ { + } = 2$ | 0 | 0.889 | 0 | 0.296 |
| GI-CANN | $\mathcal { I } _ { \alpha _ { + } }$ | $\alpha _ { + } ^ { * } = 2 . 9 7 1$ | 0 | 0.700 | 0.879 | 0.526 |
| SI-CANN (Linka and Kuhl, 2023) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0.120 | 0.836 | 0.879 | 0.610 |
| FICNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0.021 | 0.927 | 0.929 | 0.625 |
| FNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0.213 | 0.926 | 0.943 | 0.694 |
| GI-CANN | ${ \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { _ - } ^ { \ast } = - 1 8 . 0 1 6$ $\alpha _ { + } = 2$ | 0.930 | 0.998 | 0.970 | 0.966 |
| SI-CANN (Linka and Kuhl, 2023) | $\mathcal { I } _ { \alpha _ { + } } , \mathcal { I } _ { \alpha _ { - } }$ | $\alpha _ { - } = - 2$ | 0.140 | 0.832 | 0.878 | 0.617 |
| FICNN (Damma et al., 2025) | ${ \mathcal { I } } _ { \alpha _ { + } } , { \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { + } = 2$ $\alpha _ { - } = - 2$ | 0.368 | 0.948 | 0 | 0.439 |
| FNN (Damma et al., 2025) | $\mathcal { I } _ { \alpha _ { + } } , \mathcal { I } _ { \alpha _ { - } }$ | $\alpha _ { + } = 2$ $\alpha _ { - } ^ { \mathrm { ~ ~ } } = - 2$ | 0.999 | 1.000 | 0.948 | 0.982 |
| PS-CANN (St. Pierre et al., 2023) | $\mathcal { I } _ { - 3 0 } , \ldots , \mathcal { I } _ { 3 0 }$ | $\alpha \in \{ - 3 0 , \ldots , 3 0 \}$ | 0.926 | 0.998 | 0.988 | 0.974 |
| GI-CANN | ${ \mathcal { I } } _ { \alpha _ { + } } , { \mathcal { I } } _ { \alpha _ { - } }$ | $\alpha _ { + } ^ { * } = 0 . 7 4 1$ $\alpha _ { - } ^ { \mathrm { i } } = - 1 8 . 2 2 3$ | 0.930 | 0.997 | 0.972 | 0.966 |


For the brain data, a different mechanical behavior emerges. Human brain cortex, which deforms under much smaller strains and exhibits shear-dominant and pressure-sensitive characteristics, responds best to generalized invariants with large negative exponent values. These values correspond to an $I _ { 2 } .$ -like behavior. Remarkably, even a single invariant ${ \mathcal { I } } _ { \alpha _ { - } } ^ { * }$ with an optimally chosen negative exponent $\alpha _ { _ - } ^ { \ast } = - 1 8 . 0 1 6$ proves sufficient to accurately describe the tissue’s response under all loading conditions, uniaxial tension, uniaxial compression, and previously unseen simple shear. The resulting one-term strain energy function,

![](images/9a8593f210ab6fa4e5524b5e3c35dc61831f41650c1394f134b4d37efeb7f5e9.jpg)

![](images/399ec050a4b160a3fc25bf596258e72fed8cc62e9d8bf7b18715e52296190a80.jpg)

![](images/5308fcba0702bbff50b233947ad02253a8f163f6ac3e1b68e1dafae40bd49087.jpg)  
<a id="fig-5"></a>
Fig. 5. Relative error plots for brain cortex models. Comparison between the generalized-invariant-based model $\psi ( \mathcal { I } _ { \alpha } )$ in (20) and a model ??(??2) based on the standard invariant $I _ { 2 } .$ . The relative error is computed as $\begin{array} { r } { \big \vert \frac { \sigma _ { i j } ^ { \alpha } - \hat { \sigma } _ { i j } } { \hat { \sigma } _ { i j } } \big \vert \times 1 0 0 ; } \end{array}$ , where $\sigma _ { i j } ^ { \alpha }$ and $\hat { \sigma } _ { i j }$ denote the modeled and measured Cauchy stress components, respectively. From left to right: uniaxial tension (ut), uniaxial compression (uc), and simple shear (ss).

<a id="eq-20"></a>
$$
\psi = \mathrm { f _ { i d } } \left( \mathcal { I } _ { - 1 8 . 0 1 6 } \right) = 0 . 0 0 9 \mathrm { k P a } \cdot \left( \mathcal { I } _ { - 1 8 . 0 1 6 } - 3 \right) ,\tag{20}
$$

produces an average $R ^ { 2 } = 0 . 9 6 6$ , significantly surpassing traditional models built around $I _ { 1 }$ or $I _ { 2 } ,$ . As shown in [Fig. 3](#fig-3), the third row visualizes the dominance of negative $\alpha _ { - }$ contributions through strong blue regions in the stress maps. These patterns emphasize the model’s reliance on $I _ { 2 }$ -like deformation measures and the negligible role of any positive $\alpha _ { + }$ values, which are effectively pruned by the model’s sparsity-promoting regularization. Indeed, in the columns corresponding to $\alpha _ { + } > 0 ;$ the red-shaded regions vanish, confirming the absence of positive $\alpha _ { + }$ contributions. Among $2 ^ { 3 } - 1$ possible isotropic models based on a single generalized invariant, our automatically discovered model in (20) exactly aligns with findings in previous studies (Budday et al., 2017; Mihai et al., 2015; Miller et al., 2000; Mihai et al., 2017) where the models have been manually selected. For example, among five traditional models, neo-Hookean, Mooney–Rivlin, Demiray, Gent, and Ogden, the one-term Ogden model with a high negative exponent was identified as the only model that best represents the response of human brain tissue under different loading conditions (Budday et al., 2017). Moreover, the identified model parameters are close to the parameters recently identified via the efficient unsupervised constitutive law identification EUCLID (Flaschel et al., 2021, 2023). Notably, the SI-CANN does not have the flexibility to discover the Ogden model for arbitrary exponent values, whereas the PS-CANN cannot identify models involving exponential or logarithmic functions. Our new GI-CANN inherently eliminates both these limitations. The relative error plots in [Fig. 5](#fig-5) show that the discovered model in (20) again produces significantly smaller errors than the discovered standard-invariant-based model $\psi ( I _ { 2 } ) = \mathbf { f } _ { \mathrm { l n } } ( I _ { 2 } )$ , which corresponds to the Gent model. Despite the small-strain regime and the complexity of soft tissue mechanics, these results slightly outperform, or at least match, those of the Anssari-Benam model (Anssari-Benam, 2023). The strength of the proposed method is again evident: It automatically discovers a well-suited model without a priori assumptions about the strain energy function and naturally adapts to the tissue’s shear-dominant and pressure-sensitive response.

Due to the relatively small deformation during the brain experiments, the classical invariants $I _ { 1 }$ and $I _ { 2 }$ have nearly identical values. As a result, standard models based on either of these invariants produce similar fitting results. This behavior is reflected in the first and second rows of [Fig. 3](#fig-3), where the visualizations across the $I _ { 1 } \mathrm { \cdot }$ and $I _ { 2 }$ -like inputs appear nearly indistinguishable. [Table 4](#table-4) corroborates this finding, with models using ?? = 2 or ?? = −2 both yielding moderate $R ^ { 2 }$ values, but falling short of the high fidelity achieved with the optimized negative-exponent model. This observation aligns well with previous findings (Dammaß et al., 2025) and underscores the power of generalized invariants, significantly improving the goodness of fit compared to standard-invariant-based models. Although the FNN model achieves the highest average $R ^ { 2 } = 0 . 9 8 2$ when combining both positive and negative invariants with fixed exponents, this result does not translate into a structurally interpretable formulation. Instead, the GI-CANN model demonstrates nearly the same accuracy with $R ^ { 2 } = 0 . 9 6 6$ , while maintaining interpretability and sparsity. The network naturally suppresses less relevant inputs, a fact confirmed by the absence of the red-shaded stress contributions in the third row of [Fig. 3](#fig-3). Moreover, the PS-CANN model with a dense range of discrete exponents from −30 to 30 also performs competitively, but lacks the efficiency and interpretability of GI-CANN’s learned invariant representations.

Taken together, our findings corroborate prior insights reported in the literature. For example, previous work suggested that the optimal exponents in generalized-invariant-based models differ noticeably across different materials (Anssari-Benam et al., 2024), but this study required a two-step fitting process and full stress–stretch datasets. Our GI-CANN achieves comparable and often superior results with single-step training and reduced data requirements. The model’s predictive power, evaluated by the coefficient of determination $R ^ { 2 } ,$ , consistently outperforms standard invariant neural models, constitutive neural networks (Linka and Kuhl, 2023), unconstrained feedforward neural networks, and fully input convex neural network (Dammaß et al., 2025) across all test configurations.

## 4. Conclusion and outlook

In this study, we propose a new class of constitutive neural networks that integrates standard-invariant-based and principal-stretchbased constitutive artificial neural networks as special cases: generalized-invariant-based constitutive artificial neural networks or

GI-CANNs. We demonstrate the performance of our new GI-CANNs using two complementary datasets for rubber and for human brain tissue. Our results highlight the versatility and robustness of the proposed GI-CANN framework in discovering interpretable and accurate constitutive models across different material classes. By relying on generalized invariants $\mathcal { I } _ { \alpha }$ (Anssari-Benam et al., 2024), GI-CANN circumvents the limitations of previous approaches that require an a priori specification of the strain energy function and manual selection of relevant invariants. Instead, both the structure of the invariants and the form of the strain energy function are discovered directly from data. This approach proves particularly effective for soft matter, such as rubber and brain tissue.

Our findings align well with the trends of recent studies that also reported the advantage of a flexible invariant design in capturing the complex behavior of soft materials (Kumar and Brassart, 2023; Dammaß et al., 2025). Our results extend this observation by directly comparing different classes of neural network formulations and by optimizing the invariant exponents to adapt to the material-specific responses.

For rubber, our findings confirm that the optimal invariant structure is closely aligned with the classical first invariant $I _ { 1 } ,$ , consistent with well-established models including the neo-Hookean or Mooney–Rivlin formulations, that reflect the general notion that rubber exhibits an entropic elasticity, meaning that the majority of its elastic response arises from changes in chain conformational entropy, rather than from changes in internal energy (Treloar, 1975). At the macroscopic level, the first invariant captures the average chain extension (Kuhl and Goriely, 2024) and the elastic energy in rubber is mostly stored through entropic effects related to molecular chain extension (Treloar, 1975). The best-performing GI-CANN models feature positive exponents $\alpha _ { + } ,$ suggesting that stretch-dominant behaviors are well captured by ${ \mathcal { I } } _ { \alpha _ { \perp } }$ + -type invariants. For brain tissue, in contrast, the data are better represented using ${ \mathcal { I } } _ { \alpha _ { - } }$ with large negative exponents. This suggests that the molecular origin of elasticity in brain tissue is fundamentally different than in rubber.

Despite these promising results, several limitations remain, opening the door for further investigations. First, our current implementation is restricted to isotropic materials and assumes incompressibility. Extending the GI-CANN to anisotropic or compressible formulations would require careful adaptation of the invariant structures and associated input features. Second, although the GI-CANN discovers optimal exponents $\alpha ^ { * }$ during training, the physical interpretation of highly negative values can be challenging (Anssari-Benam et al., 2022). However, similar exponents have been reported in previous studies (Budday et al., 2017; Mihai et al., 2015; Miller et al., 2000; Mihai et al., 2017; Flaschel et al., 2023), indicating that such values are commonly used to capture nonlinear material behavior. While these exponents improve predictive accuracy, their mechanistic meaning is still partially open, and future work could incorporate physics-informed constraints (Raissi et al., 2019) or Bayesian priors (Linka et al., 2025) to guide ?? toward more interpretable ranges. Third, the training process, while automated, still requires hyperparameter tuning of both the network architecture and the regularization process. The current choices were selected empirically based on validation performance and motivated by previous works to ensure comparability. Finally, while GI-CANN performs well even with limited experimental data, the accuracy of discovered models depends on the quality and diversity of the training data. In particular, if the loading conditions fail to sufficiently excite the relevant deformation modes, the learned invariants may not generalize. This issue is especially pertinent for biological tissues, where experimental datasets are often sparse or noisy. However, at present, no universal protocol exists, but we chose the deformation modes reported here to ensure comparability with prior studies (Linka and Kuhl, 2023; Linka et al., 2023; Dammaß et al., 2025).

Overall, generalized-invariant-based constitutive artificial neural networks provide a compelling tool to discover interpretable models for soft matter systems by combining physical insight with data-driven flexibility. Future work will explore extensions to time-dependent behavior, anisotropy, and uncertainty quantification to broaden the applicability, robustness, and adaptation of the approach.

## CRediT authorship contribution statement

Denisa Martonová: Writing – review & editing, Writing – original draft, Visualization, Validation, Software, Methodology, Investigation, Formal analysis, Data curation, Conceptualization. Alain Goriely: Writing – review & editing, Writing – original draft, Methodology, Conceptualization. Ellen Kuhl: Supervision, Methodology, Funding acquisition, Conceptualization.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgments

The authors acknowledge support from the National Science Foundation (NSF), United States Grant CMMI 2320933 and the European Research Council (ERC) Grant 101141626 DISCOVER. Funded by the European Union. Views and opinions expressed are however those of the authors only and do not necessarily reflect those of the European Union or the European Research Council Executive Agency. Neither the European Union nor the granting authority can be held responsible for them. The authors utilized ChatGPT and HAWKI, a large language model interface provided by Friedrich-Alexander-Universität Erlangen-Nürnberg, to enhance the writing style in certain sections of the manuscript. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

Cauchy stress data for rubber and brain cortex under various deformation modes. Rubber is tested in uniaxial tension (ut), equibiaxial tension (bt), and pure shear (ps), with stress in MPa (Treloar, 1944) Brain cortex is tested in uniaxial tension (ut), uniaxial compression (uc), and simple shear (ss), with stress in kPa (Budday et al., 2017).
<table><tr><td colspan="6">Rubber (MPa)</td><td colspan="6">Brain cortex (kPa)</td></tr><tr><td>ut</td><td></td><td colspan="2">bt</td><td colspan="2">ps</td><td colspan="2">ut</td><td colspan="2">uc</td><td colspan="2">SS</td></tr><tr><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mn>1</mn></msub></mrow><annotation encoding="application/x-tex">\lambda _ { 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">λ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mn>11</mn></msub></mrow><annotation encoding="application/x-tex">\sigma _ { 1 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">σ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">11</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mn>1</mn></msub></mrow><annotation encoding="application/x-tex">\lambda _ { 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">λ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mn>11</mn></msub></mrow><annotation encoding="application/x-tex">\sigma _ { 1 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">σ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">11</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mn>1</mn></msub></mrow><annotation encoding="application/x-tex">\lambda _ { 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">λ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mn>11</mn></msub></mrow><annotation encoding="application/x-tex">\sigma _ { 1 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">σ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">11</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mn>1</mn></msub></mrow><annotation encoding="application/x-tex">\lambda _ { 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">λ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mn>11</mn></msub></mrow><annotation encoding="application/x-tex">\sigma _ { 1 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">σ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">11</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>λ</mi><mn>1</mn></msub></mrow><annotation encoding="application/x-tex">\lambda _ { 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">λ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>σ</mi><mn>11</mn></msub></mrow><annotation encoding="application/x-tex">\sigma _ { 1 1 }</annotation></semantics></math></span><span aria-hidden="true" class="katex-html"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">σ</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">11</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> </td><td>γ</td><td>σ12</td></tr><tr><td>1.00</td><td>0.00</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.00</td><td>1.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>1.13</td><td>0.15</td><td>1.08</td><td>0.17</td><td>1.05</td><td>0.07</td><td>1.01</td><td>0.03</td><td>0.99</td><td>-0.03</td><td>0.01</td><td>0.01</td></tr><tr><td>1.41</td><td>0.47</td><td>1.15</td><td>0.26</td><td>1.13</td><td>0.18</td><td>1.01</td><td>0.05</td><td>0.98</td><td>-0.08</td><td>0.03</td><td>0.03</td></tr><tr><td>1.89</td><td>0.98</td><td>1.21</td><td>0.40</td><td>1.20</td><td>0.28</td><td>1.02</td><td>0.07</td><td>0.97</td><td>-0.13</td><td>0.04</td><td>0.05</td></tr><tr><td>2.45</td><td>1.67</td><td>1.32</td><td>0.58</td><td>1.33</td><td>0.44</td><td>1.03</td><td>0.08</td><td>0.97</td><td>-0.18</td><td>0.05</td><td>0.06</td></tr><tr><td>3.06</td><td>2.65</td><td>1.43</td><td>0.74</td><td>1.45</td><td>0.61</td><td>1.03</td><td>0.10</td><td>0.96</td><td>-0.23</td><td>0.06</td><td>0.08</td></tr><tr><td>3.62</td><td>3.83</td><td>1.70</td><td>1.12</td><td>1.86</td><td>1.10</td><td>1.04</td><td>0.12</td><td>0.96</td><td>-0.28</td><td>0.08</td><td>0.13</td></tr><tr><td>4.06</td><td>5.03</td><td>1.95</td><td>1.51</td><td>2.40</td><td>1.84</td><td>1.05</td><td>0.16</td><td>0.95</td><td>-0.33</td><td>0.10</td><td>0.15</td></tr><tr><td>4.82</td><td>7.71</td><td>2.50</td><td>2.42</td><td>2.99</td><td>2.83</td><td>1.06</td><td>0.19</td><td>0.94</td><td>-0.40</td><td>0.11</td><td>0.18</td></tr><tr><td>5.41</td><td>10.50</td><td>3.04</td><td>3.82</td><td>3.50</td><td>3.39</td><td>1.06</td><td>0.21</td><td>0.94</td><td>-0.47</td><td>0.13</td><td>0.22</td></tr><tr><td>5.79</td><td>13.30</td><td>3.44</td><td>5.07</td><td>3.98</td><td>5.16</td><td>1.07</td><td>0.24</td><td>0.93</td><td>-0.53</td><td>0.14</td><td>0.26</td></tr><tr><td>6.23</td><td>16.70</td><td>4.03</td><td>7.95</td><td>4.39</td><td>6.50</td><td>1.08</td><td>0.27</td><td>0.92</td><td>-0.61</td><td>0.15</td><td>0.31</td></tr><tr><td>6.96</td><td>26.40</td><td>4.26</td><td>9.50</td><td>4.72</td><td>7.76</td><td>1.09</td><td>0.33</td><td>0.91</td><td>-0.70</td><td>0.16</td><td>0.37</td></tr><tr><td>7.25</td><td>32.60</td><td>4.45</td><td>10.90</td><td>4.99</td><td>9.08</td><td>1.09</td><td>0.37</td><td>0.91</td><td>-0.80</td><td>0.18</td><td>0.45</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td>1.10</td><td>0.45</td><td>0.90</td><td>-1.03</td><td>0.20</td><td>0.54</td></tr></table>


Table B.6

Model specification for rubber. Discovered material parameters for SI-CANN and GI-CANN in the general strain energy function in (13). The corresponding values of the exponents ?? and goodness of fit are given in [Table 3](#table-3).
Table (repaired from HTML)

| Network weights | Model term | SI-CANN S = {2} | GI-CANN S = {R+} | SI-CANN = {−2} | GI-CANN S = {R−} | SI-CANN S = {−2,2} | GI-CANN S = {R} |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wid [MPa] | $[ \mathcal { I } _ { \alpha _ { + } } - 3 ]$ | 0.137 | 0.227 |  |  |  | 0.175 |
| $w _ { \gamma } ^ { \mathrm { i d } } \ [ \mathbf { M P a } ]$ | $[ \mathcal { I } _ { \alpha _ { - } } - 3 ]$ |  |  | 0.015 | 108.744 | 0.015 | 0.025 |
| $w _ { 1 . 1 } ^ { \mathrm { { e x p } } } [ - ] , \ w _ { 1 . 2 } ^ { \mathrm { { e x p } } }$ [MPa] | $\exp ( [ \mathcal { I } _ { \alpha _ { + } } - 3 ] ) - 1$ | 0.048, 0.355 | 0.107, 0.297 |  |  | 0.007, 0.132 |  |
| $w _ { 2 , 1 } ^ { \mathrm { e x p } } [ - ] , \ w _ { 2 , 2 } ^ { \mathrm { e x p } }$ [MPa] | $\exp ( [ \mathcal { I } _ { \alpha _ { - } } - 3 ] ) - 1$ |  | - |  |  | 0.050, 0.057 | 0.304, 0.303 |
| $w _ { 1 , 1 } ^ { \mathrm { l n } } [ - ] , w _ { 1 , 2 } ^ { \mathrm { l n } }$ [MPa] | $\ln ( 1 - [ J _ { \alpha _ { + } } - 3 ] )$ | - |  |  |  |  |  |
| $w _ { 2 , 1 } ^ { \mathrm { l n } } [ - ] , \ w _ { 2 , 2 } ^ { \mathrm { l n } }$ [MPa] | ln(1 − [Jα_ − 3]) |  |  |  |  |  |  |


Model specification for brain cortex. Discovered material parameters for SI-CANN and GI-CANN in the general strain energy function (13). The corresponding values of the exponents ?? and goodness of fit are given in [Table 4](#table-4).
Table (repaired from HTML)

| Network weights | Model term | SI-CANN S = {2} | GI-CANN S = {R+} | SI-CANN S = {−2} | GI-CANN S = {R− } | SI-CANN $S = \{ - 2 , 2 \}$ | GI-CANN S = {R} |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wid [kPa] | $[ \mathcal { I } _ { \alpha _ { + } } - 3 ]$ | 0.997 |  |  |  |  |  |
| $w _ { \gamma } ^ { \mathrm { i d } } \ [ \bf k P a ]$ | $[ \mathcal { I } _ { \alpha _ { - } } - 3 ]$ |  | - |  | 0.009 |  |  |
| $w _ { 1 , 1 } ^ { \mathrm { \tilde { e x p } } } [ - ] , \ w _ { 1 , 2 } ^ { \mathrm { e x p } } \ [ \mathrm { k P a } ]$ | $\exp ( [ \mathcal { I } _ { \alpha _ { + } } - 3 ] ) - 1$ |  | 0.703, 0.626 |  |  |  |  |
| $w _ { 2 , 1 } ^ { \mathrm { e x p } } [ - ] , \ w _ { 2 , 2 } ^ { \mathrm { e x p } }$ [kPa] | $\exp ( [ \mathcal { I } _ { \alpha _ { - } } - 3 ] ) - 1$ |  |  |  |  |  | 0.096, 0.096 |
| $w _ { 1 . 1 } ^ { \mathrm { l n } } [ - ] , ~ w _ { 1 . 2 } ^ { \mathrm { l n } } ~ [ \mathrm { k P a } ]$ | $\ln ( 1 - [ J _ { \alpha _ { + } } - 3 ] )$ |  |  |  |  |  | - |
| $w _ { 2 , 1 } ^ { \mathrm { l n } } [ - ] , \ w _ { 2 , 2 } ^ { \mathrm { l n } } \ [ \mathrm { k P a } ]$ | $\ln ( 1 - [ J _ { \alpha _ { - } } - 3 ] )$ |  |  | 1.090, 0.921 |  | 1.064, 0.941 |  |


## Appendix A. Experimental stress–strain and stress–stretch data

See Table A.5.

## Appendix B. Discovered model parameters

See Tables B.6 and B.7.

Data availability

Our source code, data, and examples are available at https://github.com/LivingMatterLab/CANN.

## References

Anssari-Benam, A., 2023. Large isotropic elastic deformations: On a comprehensive model to correlate the theory and experiments for incompressible rubber-like materials. J. Elasticity 153, 219–244. http://dx.doi.org/10.1007/s10659-022-09982-5.

Anssari-Benam, A., Destrade, M., Saccomandi, G., 2022. Modelling brain tissue elasticity with the Ogden model and an alternative family of constitutive models. Philos. Trans. R. Soc. A: Math. Phys. Eng. Sci. 380, 20210325. http://dx.doi.org/10.1098/rsta.2021.0325, URL: https://royalsocietypublishing.org/doi/10. 1098/rsta.2021.0325.

Anssari-Benam, A., Goriely, A., Saccomandi, G., 2024. Generalised invariants and pseudo-universal relationships for hyperelastic materials: A new approach to constitutive modelling. J. Mech. Phys. Solids 193, 105883. http://dx.doi.org/10.1016/j.jmps.2024.105883, URL: https://linkinghub.elsevier.com/retrieve/pii/ S0022509624003491.

Blatz, P.J., Ko, W.L., 1962. Application of finite elastic theory to the deformation of rubbery materials. Trans. Soc. Rheol. 6, 223–252. http://dx.doi.org/10. 1122/1.548937, URL: https://pubs.aip.org/jor/article/6/1/223/417746/Application-of-Finite-Elastic-Theory-to-the.

Budday, S., Sommer, G., Birkl, C., Langkammer, C., Haybaeck, J., Kohnert, J., Bauer, M., Paulsen, F., Steinmann, P., Kuhl, E., Holzapfel, G., 2017. Mechanical characterization of human brain tissue. Acta Biomater. 48, 319–340. http://dx.doi.org/10.1016/j.actbio.2016.10.036, URL: https://linkinghub.elsevier.com/ retrieve/pii/S1742706116305633.

Dammaß, F., Kalina, K.A., Kästner, M., 2025. When invariants matter: The role of I1 and I2 in neural network models of incompressible hyperelasticity. Mech. Mater. 105443. http://dx.doi.org/10.1016/j.mechmat.2025.105443, URL: https://www.sciencedirect.com/science/article/pii/S0167663625002054.

Flaschel, M., Kumar, S., De Lorenzis, L., 2021. Unsupervised discovery of interpretable hyperelastic constitutive laws. Comput. Methods Appl. Mech. Engrg. 381, 113852. http://dx.doi.org/10.1016/j.cma.2021.113852.

Flaschel, M., Martonová, D., Veil, C., Kuhl, E., 2025. Material fingerprinting: A shortcut to material model discovery without solving optimization problems. http://dx.doi.org/10.48550/arXiv.2508.07831.

Flaschel, M., Yu, H., Reiter, N., Hinrichsen, J., Budday, S., Steinmann, P., Kumar, S., D. Lorenzis, L., 2023. Automated discovery of interpretable hyperelastic material models for human brain tissue with EUCLID. J. Mech. Phys. Solids 180, 105404. http://dx.doi.org/10.1016/j.jmps.2023.105404.

Guo, Z., Sluys, L.J., 2013. Constitutive modelling of hyperelastic rubber-like materials. Eur. J. Comput. Mech. 22, 111–130.

Henkes, A., Wessels, H., Mahnken, R., 2022. Physics informed neural networks for continuum micromechanics. Comput. Methods Appl. Mech. Engrg. 393, 114790. http://dx.doi.org/10.1016/j.cma.2022.114790.

Kingma, D.P., Ba, J., 2017. Adam: A method for stochastic optimization. http://dx.doi.org/10.48550/arXiv.1412.6980, arXiv:1412.6980.

Kuhl, E., Goriely, A., 2024. I too ♡ I2: A new class of hyperelastic isotropic incompressible models based solely on the second invariant. J. Mech. Phys. Solids 188, 105670. http://dx.doi.org/10.1016/j.jmps.2024.105670, URL: https://www.sciencedirect.com/science/article/pii/S0022509624001364.

Kumar, G., Brassart, L., 2023. On tube models of rubber elasticity: fitting performance in relation to sensitivity to the invariant I2. Mech. Soft Mater. 5, 6. http://dx.doi.org/10.1007/s42558-023-00054-9.

Linden, L., Klein, D.K., Kalina, K.A., Brummund, J., Weeger, O., Kästner, M., 2023. Neural networks meet hyperelasticity: A guide to enforcing physics. J. Mech. Phys. Solids 179, 105363. http://dx.doi.org/10.1016/j.jmps.2023.105363, URL: https://www.sciencedirect.com/science/article/pii/S0022509623001679.

Linka, K., Hillgärtner, M., Abdolazizi, K.P., Aydin, R.C., Itskov, M., Cyron, C.J., 2021. Constitutive artificial neural networks: A fast and general approach to predictive data-driven constitutive modeling by deep learning. J. Comput. Phys. 429, 110010. http://dx.doi.org/10.1016/j.jcp.2020.110010, URL: https://www.sciencedirect.com/science/article/pii/S0021999120307841.

Linka, K., Holzapfel, G.A., Kuhl, E., 2025. Discovering uncertainty: Bayesian constitutive artificial neural networks. Comput. Methods Appl. Mech. Engrg. 433, 117517. http://dx.doi.org/10.1016/j.cma.2024.117517.

Linka, K., Kuhl, E., 2023. A new family of constitutive artificial neural networks towards automated model discovery. Comput. Methods Appl. Mech. Engrg. 403, 115731. http://dx.doi.org/10.1016/j.cma.2022.115731, URL: https://www.sciencedirect.com/science/article/pii/S0045782522006867.

Linka, K., St. Pierre, S.R., Kuhl, E., 2023. Automated model discovery for human brain using constitutive artificial neural networks. Acta Biomater. 160, 134–151. http://dx.doi.org/10.1016/j.actbio.2023.01.055, URL: https://www.sciencedirect.com/science/article/pii/S1742706123000661.

Martonová, D., Leyendecker, S., Holzapfel, G.A., Kuhl, E., 2025. Discovering dispersion: How robust is automated model discovery for human myocardial tissue? http://dx.doi.org/10.1101/2025.05.15.651144.

Martonová, D., Peirlinck, M., Linka, K., Holzapfel, G.A., Leyendecker, S., Kuhl, E., 2024. Automated model discovery for human cardiac tissue: Discovering the best model and parameters. Comput. Methods Appl. Mech. Engrg. 428, 117078. http://dx.doi.org/10.1016/j.cma.2024.117078, URL: https://linkinghub. elsevier.com/retrieve/pii/S0045782524003347.

McCulloch, J.A., St. Pierre, S.R., Linka, K., Kuhl, E., 2024. On sparse regression, Lp-regularization, and automated model discovery. Int. J. Numer. Methods Eng. 125, e7481. http://dx.doi.org/10.1002/nme.7481, URL: https://onlinelibrary.wiley.com/doi/abs/10.1002/nme.7481.

Melly, S.K., Liu, L., Liu, Y., Leng, J., 2021. A review on material models for isotropic hyperelasticity. Int. J. Plast. 140, 102926. http://dx.doi.org/10.1016/j. ijplas.2021.102926, URL: https://www.sciencedirect.com/science/article/pii/S074964192100111X.

Mihai, L.A., Budday, S., Holzapfel, G.A., Kuhl, E., Goriely, A., 2017. A family of hyperelastic models for human brain tissue. J. Mech. Phys. Solids 106, 60–79. http://dx.doi.org/10.1016/j.jmps.2017.05.015.

Mihai, L.A., Chin, L., Janmey, P.A., Goriely, A., 2015. A comparison of hyperelastic constitutive models applicable to brain and fat tissues. J. R. Soc. Interface 12, 20150486. http://dx.doi.org/10.1098/rsif.2015.0486, URL: https://royalsocietypublishing.org/doi/10.1098/rsif.2015.0486.

Miller, K., Chinzei, K., Orssengo, G., Bednarz, P., 2000. Mechanical properties of brain tissue in-vivo: Experiment and computer simulation. J. Biomech. 33, 1369–1376. http://dx.doi.org/10.1016/S0021-9290(00)00120-2, URL: https://www.sciencedirect.com/science/article/pii/S0021929000001202.

Mooney, M., 1940. A theory of large elastic deformation. J. Appl. Phys. 11, 582–592. http://dx.doi.org/10.1063/1.1712836.

Ogden, R.W., 1972. Large deformation isotropic elasticity— on the correlation of theory and experiment for incompressible rubberlike solids. Proc. R. Soc. A 326, 565–584. http://dx.doi.org/10.1098/rspa.1972.0026.

Raissi, M., Perdikaris, P., Karniadakis, G.E., 2019. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. J. Comput. Phys. 378, 686–707. http://dx.doi.org/10.1016/j.jcp.2018.10.045.

Rivlin, R.S., 1948. Large elastic deformations of isotropic materials. i. fundamental concepts. Philos. Trans. R. Soc. Lond. Ser. A, Math. Phys. Sci. 240, 459–490. http://dx.doi.org/10.1098/rsta.1948.0002.

Rosen, D.P., Jiang, J., 2019. A comparison of hyperelastic constitutive models applicable to shear wave elastography (swe) data in tissue-mimicking materials. Phys. Med. Biol. 64, 035011. http://dx.doi.org/10.1088/1361-6560/ab0137.

St. Pierre, S.R., Linka, K., Kuhl, E., 2023. Principal-stretch-based constitutive neural networks autonomously discover a subclass of Ogden models for human brain tissue. Brain Multiph. 4, 100066. http://dx.doi.org/10.1016/j.brain.2023.100066, URL: https://www.sciencedirect.com/science/article/pii/ S2666522023000047.

Tepole, A.B., Jadoon, A.A., Rausch, M., Fuhg, J.N., 2025. Polyconvex physics-augmented neural network constitutive models in principal stretches. Int. J. Solids Struct. 320, 113469. http://dx.doi.org/10.1016/j.ijsolstr.2025.113469, URL: https://linkinghub.elsevier.com/retrieve/pii/S0020768325002550.

Treloar, L.R.G., 1944. Stress-strain data for vulcanised rubber under various types of deformation. Trans. Faraday Soc. 40, 59. http://dx.doi.org/10.1039/ tf9444000059.

Treloar, L.R.G., 1975. The Physics of Rubber Elasticity. Oxford University Press, Oxford.

Vervenne, T., Peirlinck, M., Famaey, N., Kuhl, E., 2025. Constitutive neural networks for main pulmonary arteries: discovering the undiscovered. Biomech. Model. Mechanobiol. http://dx.doi.org/10.1007/s10237-025-01930-1.

Yeoh, O.H., 1993. Some forms of the strain energy function for rubber. Rubber Chem. Technol. 66, 754–771. http://dx.doi.org/10.5254/1.3538343.