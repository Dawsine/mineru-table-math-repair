# Constitutive Kolmogorov–Arnold Networks (CKANs): Combining Accuracy and Interpretability in Data-Driven Material Modeling

Kian P. Abdolazizia, Roland C. Aydina,b, Christian J. Cyrona,b,∗, Kevin Linkaa,∗∗

aInstitute for Continuum and Material Mechanics, Hamburg University of Technology, Eißendorfer Straße 42, 21073 Hamburg, Germany bInstitute of Material Systems Modeling, Helmholtz-Zentrum Hereon, Max-Planck-Straße 1, 21502 Geesthacht, Germany

## Abstract

Hybrid constitutive modeling integrates two complementary approaches for describing and predicting a material’s mechanical behavior: purely data-driven black-box methods and physically constrained, theory-based models. While black-box methods offer high accuracy, they often lack interpretability and extrapolability. Conversely, physics-based models provide theoretical insight and generalizability but may not capture complex behaviors with the same accuracy. Traditionally, hybrid modeling has required a trade-off between these aspects. In this paper, we show how recent advances in symbolic machine learning—specifically Kolmogorov–Arnold Networks (KANs)—help to overcome this limitation. We introduce Constitutive Kolmogorov–Arnold Networks (CKANs) as a new class of hybrid constitutive models. By incorporating a post-processing symbolification step, CKANs combine the predictive accuracy of data-driven models with the interpretability and extrapolation capabilities of symbolic expressions, bridging the gap between machine learning and physical modeling.

Keywords: Kolmogorov–Arnold Networks, data-driven mechanics, physics-informed machine learning, Constitutive Artificial Neural Networks, soft materials, symbolic regression, interpretable machine learning

![](images/f20ea4c2105b06d54f57bd263ffcebdf1a94608b03bc53e78b169a46034fdbd9.jpg)

![](images/f240214c3165c3f585c24a587187760689d6ad050c5d4185cd79948f11284697.jpg)

![](images/6f111d0cd521e24aaed11e334d5ff4939535cd9c98f1c8080dd15ca05488f531.jpg)  
Figure 1: Constitutive Kolmogorov-Arnold Networks (CKANs). Given experimental stretch λ and stress P data and potentially also non-mechanical data f (such as microstructural imaging data or information on materials processing), a CKAN learns the strain energy function Ψ of a hyperelastic material. It inherently satisfies essential mathematical or physical requirements, such as objectivity, symmetry properties, or thermodynamic consistency. Its activation functions are univariate (partially monotonic) splines adapting during training. Combined with sparsification techniques, this leads to an accurate and efficient model. Finally, the activation functions are symbolized, yielding an interpretable and compact symbolic expression for the strain energy function Ψ.

## 1. Introduction

To describe the mechanical behavior of a material—specifically, the relationship between mechanical stress and strain—a constitutive model is required. Developing constitutive models that are accurate, predictive, and interpretable remains a persistent challenge. Historically, these models have primarily consisted of manually derived symbolic expressions that define functions or functionals mapping stress to strain or vice versa [1, 2, 3, 4, 5, 6]. However, this approach has three significant shortcomings. First, manually deriving symbolic expressions is both complex and time-consuming. Second, the limited complexity of manually tractable expressions often fails to capture the intricate behavior of materials. Third, while these symbolic expressions can describe known materials, they generally struggle to predict the behavior of new materials.

To overcome these shortcomings of traditional constitutive modeling, data-driven methods have attracted increasing attention over the last decade. The distance-minimizing method [7, 8], black-box neural networks [9, 10] or methods based on spline interpolations [11, 12, 13, 14, 15, 16] were suggested. They overcome the need for manual derivation of symbolic equations. However, such purely data-driven approaches have great difficulties in extrapolating beyond known material data or predicting the behavior of new materials. Moreover, they are typically not directly interpretable. This lack of interpretability limits the applicability in particular in safety-critical areas where it is crucial to understand the precise nature of an applied model and to prove also certain bounds within which its output will remain under certain conditions to prevent situations where a model failure could cause major damage [17].

Therefore, hybrid constitutive models were recently introduced to bridge the gap between theory-based symbolic models and data-driven approaches [18]. These models often embed domain knowledge into machine learning (ML) frameworks using physics-based loss functions or hard constraints. Examples include Physics-Augmented Neural Networks (PANNs), which integrate hyperelastic constraints into neural architectures [19], neural ordinary differential equations that enforce physical plausibility [20], and models explicitly designed to ensure polyconvexity [21]. Constitutive Artificial Neural Networks (CANNs) further expand the scope of data-driven constitutive modeling by incorporating mechanical and non-mechanical inputs [22, 23]. Hybrid constitutive models offer several key advantages. First, like all data-driven models, they eliminate the need for manual model derivation. Second, their flexible architectures allow them to accurately capture highly complex material behavior, given sufficient data is available. Third, integrating theoretical principles improves extrapolation capabilities significantly compared to classical black-box models. Fourth, certain hybrid models, such as CANNs [24], can leverage non-mechanical data—such as microstructural imaging or processing parameters—to predict the behavior of novel materials. Despite these strengths, hybrid constitutive models still face a critical limitation. While embedding physical knowledge makes them more transparent than purely data-driven blackbox models, they often retain extensive, uninterpretable parts—such as deep neural networks. This residual opacity remains a significant drawback, particularly in high-stakes fields like biomedical or aerospace engineering, where reliability and traceability are crucial [17].

To address this challenge, a complementary trend has focused on interpretable data-driven modeling, aiming to derive constitutive laws directly from experimental data. One approach combines large libraries of physicsinspired building blocks with sparse regression to identify relevant terms efficiently [25]. Another strategy employs specialized neural networks that embed fundamental constitutive structures [26, 27, 28, 29, 30], enabling the automatic selection of dominant terms. Additionally, symbolic regression, particularly through genetic programming, has gained traction for generating concise, human-readable equations [31, 32]. While these methods enhance model interpretability, they come with drawbacks. Limited expressiveness can hinder their ability to capture complex material behavior, while high computational costs and sensitivity to data quality pose significant challenges.

This paper aims to merge the strengths of hybrid constitutive models, such as Constitutive Artificial Neural Networks (CANNs), with the benefits of interpretable symbolic data-driven methods. To achieve this, we employ Kolmogorov–Arnold Networks (KANs), which bridge the gap between purely data-driven approaches and symbolic interpretation by enabling the extraction of interpretable features, modular structures, and closed-form expressions [33]. KANs are particularly well-suited for discovering constitutive laws, as they provide functionally simple yet expressive representations of complex nonlinear behavior [34]. KANs leverage the Kolmogorov–Arnold representation theorem, which states that any continuous multivariate function can be represented as a composition of univariate functions and the addition operation. This property allows them to function as powerful universal approximators while maintaining interpretability. Building on these principles, we propose a novel framework that integrates the symbolic capabilities of KANs with the flexibility of CANNs, thereby overcoming the persistent trade-off between interpretability and performance.

In this paper, we introduce Constitutive Kolmogorov–Arnold Networks (CKANs), a novel approach to datadriven constitutive modeling that leverages Kolmogorov–Arnold Networks (KANs) within a hybrid modeling framework. By systematically incorporating physically inspired constraints and pruning strategies, our method attains high predictive accuracy while generating transparent, symbolic constitutive laws. The overall workflow of the CKAN framework is illustrated in Figure 1. This paper is organized as follows: Section 2 introduces the necessary background from continuum mechanics. In Section 3, we present the theoretical foundations of the CKAN framework, while Section 4 details the sparsification and symbolification process necessary for deriving compact and interpretable symbolic expressions. We then demonstrate the effectiveness of our methodology through various numerical experiments and real-world data in Section 5. Finally, Section 6 summarizes the main findings and suggests possible future directions. To reduce the complexity of the discussion herein, we focus in this paper on isotropic hyperelastic materials. However, the ideas developed herein can easily be transferred to much broader classes of materials.

## 2. Continuum mechanics

## 2.1. Kinematics

Herein, we rely on the general framework of nonlinear continuum mechanics as outlined, for example, in [35]. We consider a continuum body composed of material points X in the undeformed reference configuration. During a motion, the material points are mapped at time t to the current position x(X, t) in the deformed current configuration. To quantify the deformation of the material in the body, one often uses the so-called deformation gradient F and its spectral decomposition:

<a id="eq-1"></a>
$$
\mathbf { F } = \frac { \partial \mathbf { x } } { \partial \mathbf { X } } = \sum _ { \alpha = 1 } ^ { 3 } \lambda _ { \alpha } \pmb { n } _ { \alpha } \otimes \pmb { N } _ { \alpha } .\tag{1}
$$

Here $\lambda _ { \alpha } > 0$ are the principal stretches of the material, and $N _ { \alpha }$ and $\mathbf { \Omega } _ { \mathbf { \Omega } ^ { n _ { \alpha } } }$ are the corresponding principal stretch directions in the reference and current configuration. The larger $\lambda _ { \alpha }$ , the more the material is stretched in the corresponding principal stretch direction. The Jacobian (determinant) $J = \operatorname* { d e t } ( \mathbf { F } ) = \lambda _ { 1 } \lambda _ { 2 } \lambda _ { 3 }$ characterizes local volume changes. For incompressible materials $J = 1$ Based on the deformation gradient, one can define the so-called right Cauchy–Green deformation tensor C with its cofactor cof(C):

<a id="eq-2"></a>
$$
\mathbf { C } = \mathbf { F } ^ { \mathrm { T } } \mathbf { F } = \sum _ { \alpha = 1 } ^ { 3 } \lambda _ { \alpha } ^ { 2 } N _ { \alpha } \otimes N _ { \alpha } , \qquad \mathrm { c o f } ( \mathbf { C } ) = \operatorname* { d e t } ( \mathbf { C } ) \mathbf { C } ^ { - \mathrm { T } } = \sum _ { \alpha = 1 } ^ { 3 } \nu _ { \alpha } ^ { 2 } N _ { \alpha } \otimes N _ { \alpha } ,\tag{2}
$$

For an undeformed body, the deformation gradient and Cauchy-Green deformation tensor are identity tensors; $\nu _ { \alpha } = J / \lambda _ { \alpha }$ is the stretch of the area orthogonal to the α-direction and can be computed as

<a id="eq-3"></a>
$$
\nu _ { 1 } = \lambda _ { 2 } \lambda _ { 3 } , \quad \nu _ { 2 } = \lambda _ { 1 } \lambda _ { 3 } , \quad \nu _ { 3 } = \lambda _ { 1 } \lambda _ { 2 } .\tag{3}
$$

The principal invariants of C, in terms of the principal stretches, are

<a id="eq-4"></a>
$$
I _ { 1 } = \operatorname { t r } ( { \mathbf { C } } ) = \lambda _ { 1 } ^ { 2 } + \lambda _ { 2 } ^ { 2 } + \lambda _ { 3 } ^ { 2 } , \qquad I _ { 2 } = \operatorname { t r } ( \operatorname { c o f } { \mathbf { C } } ) = \nu _ { 1 } ^ { 2 } + \nu _ { 2 } ^ { 2 } + \nu _ { 3 } ^ { 2 } , \qquad I _ { 3 } = \operatorname* { d e t } { \mathbf { C } } = J ^ { 2 } = \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } ^ { 2 } \lambda _ { 3 } ^ { 2 } .\tag{4}
$$

To describe the behavior of rubber-like materials, it was found that using other sets of kinematic variables can help to bridge the gap between the kinematics on the micro- and macro-scale. For instance, the modified invariants

<a id="eq-5"></a>
$$
\iota _ { 1 } = \sqrt { \frac { \lambda _ { 1 } ^ { 2 } + \lambda _ { 2 } ^ { 2 } + \lambda _ { 3 } ^ { 2 } } { 3 } } = \sqrt { \frac { I _ { 1 } } { 3 } } , \qquad \iota _ { 2 } = \sqrt { \frac { \nu _ { 1 } ^ { 2 } + \nu _ { 2 } ^ { 2 } + \nu _ { 3 } ^ { 2 } } { 3 } } = \sqrt [ 3 ] { \frac { I _ { 2 } } { 3 } } ,\tag{5}
$$

can be interpreted as representing the rubber network’s average stretch and tube contraction, respectively [15, 36, 37].

Each of the above-introduced three sets of kinematic variables, i.e., $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \} , \{ I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ , and $\{ \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } \}$ provides a sufficient functional basis to characterize the local deformation of a solid body completely. However, depending on which functional basis one uses, the functions required to describe a specific physical phenomenon may take on a relatively complex or rather simple form. This is illustrated in Figure 2 by considering three specific deformation modes of a thin incompressible material sample, namely, uniaxial tension, equibiaxial tension, and pure shear (see Figure A.14 for details). Using $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \}$ as a functional basis, equibiaxial tension and pure shear can be expressed as linear functions, whereas uniaxial tension and simple shear require more complex functional forms. By contrast, using $\{ I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ , pure and simple shear can be represented by linear functions, whereas uniaxial and equibiaxial tension require more complex functional forms.

![](images/a957beb65c457d4676d82827fa3a051042f792f99ae6dbae820a3ed6d0016b7c.jpg)  
(a)

![](images/af61a7196d24730c3af309e4db8b96162a8085d48f2d42c5552e0cb7ce21059f.jpg)  
(b)

![](images/f12d2ddad50d92f282e40752a069ead5fc2aef0e926a03ce140bd62d28d4c199.jpg)  
(c)  
Figure 2: Representation of special planar modes of deformation of a thin incompressible membrane using three different functional bases: the complexity of the functional forms required to represent uniaxial tension, equibiaxial tension, and pure or simple shear vastly differs depending on whether one relies on representing them in terms of (a) principal stretches $\{ \lambda _ { 1 } , \lambda _ { 2 } \}$ (b) principal invariants $\{  { \dot { I } } _ { 1 } , I _ { 2 } \}$ , (c) modified invariants $\{ \iota _ { 1 } , \iota _ { 2 } \}$ . The markers indicate identical deformation states. Notably, not all the deformation states plotted in the left panel fit into the range plotted in the center panel so that there fewer symbols are visible.

This article is devoted to the automated derivation of simple and yet accurate symbolic expressions to characterize the mechanical behavior of materials. Apparently, it is worth examining how the results of the framework developed herein depend on the functional basis chosen $( \{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \} , \{ I _ { 1 } , I _ { 2 } , I _ { 3 } \} \mathrm { o r } \{ \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } \} )$ . This comparison thus forms an integral part of the discussion below.

## 2.2. Isotropic hyperelasticity

The primary objective of this work is to illustrate how Kolmogorov–Arnold Networks can be applied to hybrid constitutive modeling of materials. For clarity, we focus on isotropic hyperelastic materials, exhibiting the same properties in all directions.

Strain energy function and stress. Hyperelasticity postulates the existence of a strain energy function $\Psi = \Psi ( \mathbf { F } )$ . The constitutive equation for the first Piola-Kirchhoff stress P of a hyperelastic material directly follows from the second law of thermodynamics generally as [38]

<a id="eq-6"></a>
$$
\mathbf { P } = { \frac { \partial \Psi ( \mathbf { F } ) } { \partial \mathbf { F } } } .\tag{6}
$$

Objectivity of the strain energy function is inherently ensured by using the reduced formulation [39]

<a id="eq-7"></a>
$$
\Psi = \Psi ( \mathbf { F } ) = \Psi ( \mathbf { C } ) ,\tag{7}
$$

which is based on C and can thus be shown to be observer-independent (objective). The (symmetric) so-called second Piola-Kirchhoff stress tensors S is related to the first Piola-Kirchhoff stress tensor P and the strain energy through [35]:

<a id="eq-8"></a>
$$
{ \bf P } = { \bf F } { \bf S } , \qquad { \bf S } = 2 \frac { \partial \Psi ( { \bf C } ) } { \partial { \bf C } } .\tag{8}
$$

Functional bases. The strain energy function of an isotropic hyperelastic material must be a scalar-valued isotropic tensor function of C [38]. The principal invariants $I _ { i } ,$ the principal stretches $\lambda _ { i } ,$ and the modified invariants $\iota _ { i }$ form so-called functional bases, in terms of which all scalar-valued isotropic tensor functions of C can be expressed [38]. Thus, the strain energy function can be written as:

<a id="eq-9"></a>
$$
\Psi = \Psi ( I _ { 1 } , I _ { 2 } , I _ { 3 } ) = \Psi ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } ) = \Psi ( \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } ) .\tag{9}
$$

The appropriate functional form of Ψ for a specific material generally depends on material features, such as the composition, microstructure, or processing parameters. This information may be expressed in terms of some feature vector $f ,$ , leading to

<a id="eq-10"></a>
$$
\Psi = \Psi \big ( I _ { 1 } , I _ { 2 } , I _ { 3 } , { \pmb f } \big ) = \Psi \big ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \pmb f } \big ) = \Psi \big ( \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } , { \pmb f } \big ) .\tag{10}
$$

Incompressibility. Many important materials can be regarded as incompressible so that $J = 1$ . In this case, one has only two independent deformation variables, that is, $( \{ \lambda _ { 1 } , \lambda _ { 2 } \} , \{ I _ { 1 } , I _ { 2 } \} \mathrm { o r } \{ \iota _ { 1 } , \iota _ { 2 } \} )$ , while the respective third one is determined via the $J = I _ { 3 } = 1$ and thus $\lambda _ { 3 } = ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 }$ . For incompressible isotropic hyperelastic materials, the strain energy functions can be postulated as

<a id="eq-11"></a>
$$
\Psi = \hat { \Psi } ( I _ { 1 } , I _ { 2 } , \mathbf { f } ) - \frac { p } { 2 } ( I _ { 3 } - 1 ) = \hat { \Psi } ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , \mathbf { f } ) - p ( J - 1 ) = \hat { \Psi } ( \iota _ { 1 } , \iota _ { 2 } , \mathbf { f } ) - \frac { p } { 2 } ( I _ { 3 } - 1 ) ,\tag{11}
$$

where $p$ denotes the hydrostatic pressure in the material determined from the boundary conditions. For the remainder of this work, the overset hat $\hat { \left( \cdot \right) }$ explicitly denotes strain energy functions for the incompressible case. In equation (11), we use the same symbol p for the Lagrange multiplier ensuring incompressibility for all three different functional bases. However, the value that results for $p$ differs for these three cases even if the same boundary value problem is considered.

Separable principal stretch-based strain energy functions. Since the properties of isotropic materials do not depend on direction, principal stretch-based strain energy functions $\Psi ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , f )$ must be symmetric with respect to the principal stretches. However, the space of all symmetric functions is vast, making it challenging to design suitable candidate functions. This complexity is significantly reduced by adopting a separable form, which is symmetric by definition and has proven effective in practice [40]:

<a id="eq-12"></a>
$$
\Psi = \Psi ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \pmb f } ) = \sum _ { \alpha = 1 } ^ { 3 } \omega _ { 1 } ( \lambda _ { \alpha } , { \pmb f } ) + \sum _ { \alpha = 1 } ^ { 3 } \omega _ { - 1 } ( \nu _ { \alpha } , { \pmb f } ) + \Omega ( \lambda _ { 1 } \lambda _ { 2 } \lambda _ { 3 } , { \pmb f } ) ,\tag{12}
$$

where $\omega _ { 1 } , \omega _ { - 1 } .$ and Ω are univariate strain energy functions related to the changes in line, area, and volume elements, respectively. For incompressible materials, this simplifies further to:

<a id="eq-13"></a>
$$
\Psi = \hat { \Psi } ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \bf f } ) - p ( J - 1 ) = \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { 1 } ( \lambda _ { \alpha } , { \bf f } ) + \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { - 1 } ( \lambda _ { \alpha } ^ { - 1 } , { \bf f } ) - p ( J - 1 ) .\tag{13}
$$

Often, even $\hat { \omega } _ { - 1 }$ is discarded, reducing the strain energy function to a sum of a single scalar function $\hat { \omega } _ { 1 }$ evaluated at the three principal stretches. This additive separability of the strain energy function is known as the Valanis–Landel hypothesis [41], and has been widely adopted [3, 42, 43, 44].

Mixed invariant- and principal stretch-based strain energy functions. Any principal invariant-based strain energy function may be expressed in terms of principal stretches and vice versa [45]. That is, in principle, one has the freedom to represent strain energy either in terms of $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \} , \{ I _ { 1 } , I _ { 2 } , I _ { 3 } \} \mathrm { o r } \{ \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } \}$ . However, representations relying on just one of these functional bases may be complicated and sometimes lead to numerical instabilities [40]. To overcome this problem, it can be helpful to rely on a fourth mixed functional basis $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ . Using this basis, one often assumes an additive decomposition of the strain energy function [46, 47, 48]:

<a id="eq-14"></a>
$$
\Psi ( I _ { 1 } , I _ { 2 } , I _ { 3 } , \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , f ) = \Psi _ { I } ( I _ { 1 } , I _ { 2 } , I _ { 3 } , { \pmb f } ) + \Psi _ { \lambda } ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \pmb f } ) .\tag{14}
$$

While the first three functional bases we introduced are irreducible, the mixed fourth basis introduced in the context of (14) is reducible [49], meaning it contains more elements than strictly necessary to span the space of interest.

## 3. Constitutive-Kolmogorov–Arnold Networks (CKANs)

This section summarizes the fundamentals of Kolmogorov–Arnold Networks (KANs) and introduces the Constitutive Kolmogorov–Arnold Network (CKAN) framework for interpretable and predictive material modeling.

Standard types of neural networks like feedforward neural networks (FFNNs), recurrent neural networks (RNNs), convolutional neural networks (CNNs), and others are powerful approximators. However, their black-box nature limits interpretability and complicates adherence to physical constraints. KANs address these challenges by leveraging the Kolmogorov–Arnold representation theorem and representing the strain energy function using B-spline curves with learnable control points of local B-spline basis functions. This low-dimensional parameterization enables efficient training and direct incorporation of physical prior knowledge [33, 34].

## 3.1. Kolmogorov–Arnold Networks (KANs)

Kolmogorov–Arnold Networks (KANs) draw inspiration from the Kolmogorov–Arnold representation theorem (KART), which states that any continuous multivariate function $f : [ 0 , 1 ] ^ { n } \to$ R can be represented as a finite composition of univariate continuous functions and addition operations:

<a id="eq-15"></a>
$$
f ( \pmb { x } _ { 0 } ) = f ( x _ { 0 , 1 } , x _ { 0 , 2 } , \ldots , x _ { 0 , n } ) = \sum _ { j = 1 } ^ { 2 n + 1 } \phi _ { 1 , 1 , j } \left( \sum _ { i = 1 } ^ { n } \phi _ { 0 , j , i } ( x _ { 0 , i } ) \right) ,\tag{15}
$$

where the $x _ { 0 , 1 }$ are the elements of the vector $\scriptstyle { \pmb x } _ { 0 }$ , and the $\phi _ { 0 , j , i } : [ 0 , 1 ] \to \mathbb { R }$ and $\phi _ { 1 , 1 , j } : \mathbb { R } \to \mathbb { R }$ are univariate continuous functions. [Equation (15)](#eq-15) can be understood as a sort of neural network with n input nodes, a middle layer with $2 n + 1$ nodes, and a single output node. The functions $\phi _ { 0 , j , i }$ connect the input nodes to the nodes in the middle layer, and the functions $\phi _ { 1 , j , i }$ connect the nodes in the middle layer to the output nodes, with a summation performed at each node over all incoming inputs. Interpreting equation ([15](#eq-15)) as a neural network directly leads to the concept of Kolmogorov–Arnold Networks (KANs). Generally, a KAN may consist of L layers, each containing $n _ { l }$ nodes with $l = 1 , . . . , L$ . Its topology can thus be characterized by the vector

<a id="eq-16"></a>
$$
\ N = [ n _ { 0 } , n _ { 1 } , \ldots , n _ { L } ] .\tag{16}
$$

The output of layer l is denoted by the vector xl. Specifically, its element $x _ { l , i }$ is the output of node i of layer l and forms after passing through the function $\phi _ { l , j , i }$ an input for node $j$ in layer l + 1. The output of node j in layer l + 1 is the sum of all the inputs it receives from layer l, that is:

<a id="eq-17"></a>
$$
x _ { l + 1 , j } = \sum _ { i = 1 } ^ { n _ { l } } \phi _ { l , j , i } ( x _ { l , i } ) , \qquad j = 1 , 2 , \ldots , n _ { l + 1 } .\tag{17}
$$

In the context of KANs, the functions $\phi _ { l , j , i }$ are usually referred to as activation functions. For the ease of notation, one can arrange them in a matrix $\Phi _ { l }$ so that

<a id="eq-18"></a>
$$
\pmb { x } _ { l + 1 } = \underbrace { \left[ \begin{array} { c c c c c } { \phi _ { l , 1 , 1 } ( \cdot ) } & { \phi _ { l , 1 , 2 } ( \cdot ) } & { \cdot \cdot \cdot } & { \phi _ { l , 1 , n _ { l } } ( \cdot ) } \\ { \phi _ { l , 2 , 1 } ( \cdot ) } & { \phi _ { l , 2 , 2 } ( \cdot ) } & { \cdot \cdot \cdot } & { \phi _ { l , 2 , n _ { l } } ( \cdot ) } \\ { \vdots } & { \vdots } & { \ddots } & { \vdots } \\ { \phi _ { l , n _ { l + 1 } , 1 } ( \cdot ) } & { \phi _ { l , n _ { l + 1 } , 2 } ( \cdot ) } & { \ldots } & { \phi _ { l , n _ { l + 1 } , n _ { l } } ( \cdot ) } \end{array} \right] } _ { \Phi _ { l } : = } \pmb { x } _ { l } ,\tag{18}
$$

Generally, a KAN with L layers then maps its input $\scriptstyle { \mathbf { { \mathit { x } } } } _ { 0 }$ to its output $\scriptstyle { \mathbf { \mathcal { x } } } _ { L }$ via

<a id="eq-19"></a>
$$
\pmb { x } _ { L } = \mathrm { K A N } ( \pmb { x } ) = \left( \Phi _ { L - 1 } \circ \Phi _ { L - 2 } \circ . . . \circ \Phi _ { 1 } \circ \Phi _ { 0 } \right) ( \pmb { x } _ { 0 } ) .\tag{19}
$$

Figure 3 compares the architecture of a KAN to the one of a feedforward neural network (FFNN) with the same topology. Both have in common that they consist of layers of neurons, where, in general, each neuron in one layer may provide input to each neuron in the subsequent layer. However, while in the FFNN this input is simply multiplied with a scalar weight $w _ { l , j , i } ,$ in the KAN, it passes through a function $\phi _ { l , j , i }$ This equips KANs with a capability of approximating nonlinear relationships that allows them to eliminate the intra-neural activation function σ required in FFNNs to this end. The FFNN and KAN share a similar training process in which the $w _ { l , j , i }$ and $\phi _ { l , j , i }$ , respectively, are adjusted such that, after training, the FFNN or KAN captures a certain input-output relation as well as possible. A scalar weight $w _ { l , j , i }$ can be interpreted as a constant function, whereas in KANs the $\phi _ { l , j , i }$ are usually chosen as spline functions of higher order. In this sense, a KAN can be viewed as a generalization of an FFNN, where the weights are no longer simple constant values (spline functions of order zero) but rather spline functions of higher order. This gives KANs much greater flexibility to approximate nonlinear relationships between subsequent layers. As a result, KANs can eliminate the need for intra-neural nonlinear activation functions $\sigma ,$ effectively choosing σ as an identity function and removing it from the equations. Formally, the input-output relation of a KAN is given by equation (19), while for an FFNN with L layers, it is described by the following equation:

![](images/3a43d7ab4673743f2f3f072d3297c8e8e7d697202b879ab239d7a26ebdbb5efe.jpg)  
Figure 3: Comparison of a Kolmogorov–Arnold Network (KAN) and a feedforward neural network (FFNN). A KAN (a) can be interpreted as a generalization of an FFNN (b) where the weights are no longer constants but nonlinear functions, typically spline functions of higher order, and where as a consequence the intra-neural (typically nonlinear) activation function σ is no longer needed. While in an FFNN the weights $w _ { l , j , i }$ are adjusted in a training process to learn a specific input-output relation, in a KAN the functions $\phi _ { l , j , i }$ are. Orange nodes represent input and output nodes.

<a id="eq-20"></a>
$$
\mathrm { F F N N } ( \pmb { x } _ { L } ) = \left( \sigma \circ W _ { L - 1 } \circ \sigma \circ W _ { L - 2 } \circ . . . \circ \sigma \circ W _ { 1 } \circ \sigma \circ W _ { 0 } \right) ( \pmb { x } _ { 0 } ) ,\tag{20}
$$

where the matrices $W _ { l }$ assemble the scalar weights $w _ { l , j , i }$ , analogous to how the matrices $\Phi _ { l }$ in KANs assemble the functions $\phi _ { l , j , i }$

## 3.2. Constitutive modeling with KANs

In this work, we aim to learn the strain energy function of an isotropic hyperelastic material from experimental data. To achieve this, we develop Constitutive Kolmogorov–Arnold Networks (CKANs), a machine learning architecture tailored to model the constitutive behavior of hyperelastic materials. Figure 4 provides a schematic overview of the CKAN architecture.

The first design choice in constructing CKANS is selecting an appropriate functional basis $\mathcal { F }$ to describe the deformation state as input. In this paper, we compare the four functional bases introduced in Section $\mathrm { 2 } \colon \{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \} , \{ I _ { 1 } , I _ { 2 } , I _ { 3 } \} , \{ \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } \}$ , and $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ . Further, we include any additional material features f into the input space. For example, f may contain information about the processing conditions or microstructure of a material, or about certain properties that are not measured in a classical strain-stress test, such as the material’s hardness. The output of the CKAN should be an approximation of the material’s stress response derived from the strain energy function ΨCKAN, which completely characterizes the nonlinear hyperelasticity of the material. This strain energy function is defined by:

<a id="eq-21"></a>
$$
\Psi ^ { \mathrm { C K A N } } ( \mathcal { F } , \pmb { f } ) : = \Psi ^ { \mathrm { K A N } } ( \mathcal { F } , \pmb { f } ) + \Psi ^ { \sigma } ( J , \pmb { f } ) + \Psi ^ { \varepsilon } ( \pmb { f } ) .\tag{21}
$$

The strain energy contribution $\Psi ^ { \mathrm { K A N } }$ is represented by a KAN and captures the basic constitutive behavior of the material. To ensure that both stress and strain energy vanish in the undeformed reference configuration, the correction terms $\Psi ^ { \sigma }$ and $\Psi ^ { \varepsilon }$ are introduced. These terms are not modeled by a KAN but instead depend on $\Psi ^ { \mathrm { K A N } }$ and its derivatives with respect to the elements of the functional basis, evaluated in the undeformed state, see Figure 4. Details on each contribution to the total strain energy function $\Psi ^ { \mathrm { C K A N } }$ are provided below.

The CKAN framework with its resulting total strain energy function $\Psi ^ { \mathrm { C K A N } }$ inherently ensures thermodynamic consistency, objectivity, material symmetry, symmetry of the second Piola–Kirchhoff stress tensor, as well as zero stress and zero strain energy in the undeformed state.

![](images/6948bd06d94ed0b4880d2db2c024e107d35465fc7909e01f3af6dd7284038f45.jpg)  
Figure 4: Schematic overview of the Constitutive Kolmogorov–Arnold Network (CKAN) framework: The right Cauchy Green deformation tensor C and the feature vector f serve as input to the CKAN. Depending on the chosen functional basis $\mathcal { F }$ (principal stretches, principal invariants, modified invariants, mixed basis) and the feature vector, the strain energy function $\overset { \cdot \mathrm { * } } { \Psi } ^ { \mathrm { K A N } }$ is represented by a KAN. For example, in a principal invariant-based CKAN, one of the KANs from Figure 5 can be substituted in the box KAN . The correction terms $\Psi ^ { \sigma }$ and $\Psi ^ { \varepsilon }$ ensure the normalization of the stress and strain energy function in the undeformed configuration $( \mathbf { C } = \mathbf { I } )$ , yielding the total strain energy function $\Psi ^ { \mathrm { C K A N } }$ . The correction terms depend on ΨKAN and its derivatives with respect to the elements of the functional basis ${ \partial \Psi ^ { \mathrm { K A N } } } / { \partial \mathcal { F } } ,$ , evaluated in the undeformed configuration. They iteratively adapt during training. Finally, the stress S is obtained as the gradient of ΨCKAN with respect to C.

Training of CKANs. As mentioned above, only the contribution $\Psi ^ { \mathrm { K A N } }$ is represented by a KAN. As a result, the only trainable parameters of the total strain energy function $\Psi ^ { \mathrm { C K A N } }$ are the control points of the univariate spline activation functions associated with ΨKAN. Training the CKAN is thus reduced to optimizing these control points. In practice, direct measurements of the strain energy are typically unavailable. Instead, only stress data corresponding to specific tested strain states are accessible. As a result, the loss function for training the CKAN cannot be based on a direct comparison between $\Psi ^ { \mathrm { C K A N } }$ and experimentally measured strain energies. Instead, it must rely on comparing their derivatives—i.e., the stresses. This requires differentiation of $\Psi ^ { \mathrm { C K A N } }$ yielding the stress tensors via (8), see Figure 4. Detailed expressions for these stress tensors, corresponding to the different functional bases, are provided in Appendix A.1. Since all mathematical operations in a CKAN are fully differentiable, the equations from Appendix A.1 can be directly applied using automatic differentiation. The computed stresses are then compared with experimentally obtained stress values. Training is performed by minimizing the loss function ${ \mathcal { L } } _ { \mathrm { d a t a } } ,$ which is defined in Appendix D.1.

Basic strain energy represented by KAN. The basic constitutive behavior of the material is captured by the strain energy contribution $\Psi ^ { \mathrm { K A N } }$ represented by a KAN of arbitrary width and depth. The KAN takes as input the elements of the functional basis F and the feature vector f. For example, Figure 5 shows two possible KAN architectures, both using the principal invariants as the functional basis. For a strain energy function relying on the principal stretches as the functional basis, a more intricate architecture is required to ensure that $\Psi ^ { \mathrm { K A N } }$ remains symmetric with respect to its arguments. This architecture is built upon the separable ansatz (12) and (13). Further details are provided in Appendix B. The only parameters optimized during training are the control points of the spline activation functions in the KAN representing $\Psi ^ { \mathrm { K A \hat { N } } }$

Normalization of stress. It can be expected that $\Psi ^ { \mathrm { K A N } }$ will approximate stresses with reasonable quality. Minor inaccuracies are generally acceptable for most practical applications. However, there is an important exception: at zero strain, the stresses should be exactly zero to avoid numerical problems in computer simulations using CKAN-based strain energy functions. Therefore, from a practical point of view, it is advantageous to add a correction term $\Psi ^ { \sigma }$ to $\Psi ^ { \mathrm { K A N } }$ to ensure that the stress at zero strain is also zero within numerical precision. To determine $\Psi ^ { \sigma }$ , one can simply compute the stress that would result from $\Psi ^ { \mathrm { K A N } }$ at zero strain, and then construct a potential $\Psi ^ { \sigma }$ such that the stresses resulting from its first derivatives exactly cancel those resulting from $\Psi ^ { \mathrm { K A N } }$ at zero strain, cf. [15, 19]. Appendix C demonstrates that $\Psi ^ { \sigma }$ generally takes on the form

<a id="eq-22"></a>
$$
\Psi ^ { \sigma } ( J , \pmb { f } ) : = - \Xi ( \pmb { f } ) ( J - 1 ) .\tag{22}
$$

Notably, $\Psi ^ { \sigma } ( J , f )$ is zero in the undeformed state, where $J = 1$ . Furthermore, Appendix C provides equations for computing $\Xi$ depending on the chosen functional basis. However, it is important to note that $\Xi$ depends on the derivative of $\Psi ^ { \mathrm { K A N } }$ with respect to the functional basis, evaluated in the reference configuration. Consequently,

![](images/85629a9114236209e109f8b93d2e20ce347d4298091cf872a0fcab4b1d99bd13.jpg)  
(a) CKAN with topology N = [3, 4, 1].

![](images/4c4ad69dde4ec59d71d714dae1c2ffc649a5c53d44bea7fcc4d2add2399f7841.jpg)  
(b) CKAN with topology $\mathcal { N } = [ 3 , 1 , 1 ]$  
Figure 5: Examples of Kolmogorov–Arnold Networks (KANs) representing the strain energy function $\Psi ^ { \mathrm { K A N } }$ , where the functional basis $\mathcal { F } = \{ I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ was chosen and reduced to the setting of an incompressible material so that $I _ { 3 }$ is no longer required as an explicit part of the input. Depending on the complexity of the constitutive behavior of the material of interest, the number of layers and neurons per layer can be adjusted.

Ξ continuously adapts during training as $\Psi ^ { \mathrm { K A N } }$ evolves and is not computed in a post-processing step, but an integral part of the network architecture, cf. Figure 4. For isotropic incompressible materials, the stress normalization condition is satisfied through the hydrostatic pressure p and its associated stress contribution, allowing $\Psi ^ { \sigma }$ to be set to zero.

Normalization of strain energy. Since training the KAN relies on minimizing the model’s stresses to experimentally observed values, and since stresses are related to first derivatives of $\bar { \Psi } ^ { \mathrm { K A N } } , \Psi ^ { \mathrm { K A N } }$ may differ after the training from the real strain energy by an arbitrary constant. Since, by definition, $\Psi ^ { \sigma }$ vanishes in the undeformed configuration, applying $\Psi ^ { \sigma }$ ensures only zero stresses in the undeformed configuration but not zero strain energy. Therefore, one has to evaluate $\Psi ^ { \mathrm { K A N } }$ at zero strain and add this constant $\Psi ^ { \varepsilon }$ multiplied by minus one to $\Psi ^ { \mathrm { K A N } }$ to ensure zero strain energy in the undeformed state, i.e.,

<a id="eq-23"></a>
$$
\Psi ^ { \varepsilon } ( f ) : = - \Psi ^ { \mathrm { K A N } } | _ { \mathbf { C } = \mathbf { I } } .\tag{23}
$$

Implementation. We implemented the CKAN framework using KAN 1.0 [33], built on PyTorch. Following [50], the B-spline activation functions can be replaced with cubic Hermite splines, with constraints imposed on the control points to enforce partial monotonicity of the KAN. In this context, partial monotonicity allows the user to specify, for each input individually, whether the KAN’s output should be monotonic (either nondecreasing or non-increasing) or remain unrestricted. This modification was adopted in the CKAN framework. For example, enforcing non-decreasing monotonicity of the strain energy function with respect to the strain inputs can improve robustness and extrapolation. Further technical details on the implementation are provided in Appendix D.

## 4. Symbolic Constitutive Modeling

Deriving an interpretable symbolic constitutive model requires two additional steps. First, the dense CKAN must be sparsified during training by iteratively removing redundant activation functions, resulting in a more compact network that reduces overfitting and enhances generalizability. Second, the remaining activation functions must be expressed in symbolic form through regression.

## 4.1. Sparsificaiton

As depicted in Figure 5, KAN layers with varying widths can be stacked arbitrarily. In practice, the optimal topology $\mathcal { N }$ of the CKAN architecture for a given dataset is often unknown unless the dataset is derived from a known symbolic expression, such as a predefined strain energy function. To address this problem, we propose starting with a large CKAN and employing sparsity regularization during training to determine its optimal topology automatically. In standard FFNNs, $L _ { 1 }$ regularization is applied to weights to promote sparsity [23, 29]. In analogy, we regularize the $L _ { 1 }$ norm of activation functions $\phi _ { l , j , i }$ . Passing an input batch with $n _ { s }$ samples to a KAN results in $n _ { s }$ inputs $x _ { l , i } ^ { s }$ to each activation function $\phi _ { l , j , i }$ Following [33], the $L _ { 1 }$ norm of an activation function $\phi _ { l , j , i }$ is then the average magnitude over these $n _ { s }$ samples:

<a id="eq-24"></a>
$$
\vert \phi _ { l , j , i } \vert _ { 1 } : = \frac { 1 } { n _ { s } } \sum _ { s = 1 } ^ { n _ { s } } \left. \phi _ { l , j , i } ( x _ { l , i } ^ { s } ) \right. .\tag{24}
$$

Based on the $L _ { 1 }$ norm of a single activation function, the $L _ { 1 }$ norm of a KAN layer $\Phi _ { l }$ with $n _ { \mathrm { i n } }$ inputs and $n _ { \mathrm { o u t } }$ outputs is given by:

<a id="eq-25"></a>
$$
| \Phi _ { l } | _ { 1 } : = \sum _ { i = 1 } ^ { n _ { \mathrm { i n } } } \sum _ { j = 1 } ^ { n _ { \mathrm { o u t } } } | \phi _ { l , j , i } | _ { 1 } .\tag{25}
$$

Based on the findings that $L _ { 1 }$ regularization alone is insufficient for sparsification, [33] introduced the entropy S of KAN layer $\Phi _ { l }$ as:

<a id="eq-26"></a>
$$
S ( \Phi _ { l } ) = - \sum _ { i = 1 } ^ { n _ { \mathrm { i n } } } \sum _ { j = 1 } ^ { n _ { \mathrm { o u t } } } \frac { | \phi _ { l , j , i } | _ { 1 } } { | \Phi _ { l } | _ { 1 } } \log _ { 2 } \left( \frac { | \phi _ { l , j , i } | _ { 1 } } { | \Phi _ { l } | _ { 1 } } \right) .\tag{26}
$$

Then, the total loss function used for training the network is the sum of the data loss ${ \mathcal { L } } _ { \mathrm { d a t a } }$ (characterizing the difference between network output and training data) and the regularization loss

<a id="eq-27"></a>
$$
\mathcal { L } _ { \mathrm { t o t a l } } = \mathcal { L } _ { \mathrm { d a t a } } + \Lambda \left( \mu _ { 1 } \sum _ { l = 0 } ^ { L - 1 } | \Phi _ { l } | _ { 1 } + \mu _ { 2 } \sum _ { l = 0 } ^ { L - 1 } S ( \Phi _ { l } ) \right) ,\tag{27}
$$

where the parameters $\mu _ { 1 }$ and $\mu _ { 2 }$ are usually set to $\mu _ { 1 } = \mu _ { 2 } = 1$ , and the hyperparameter Λ controls the overall regularization magnitude.

Evaluating the importance of edges using the $L _ { 1 }$ norm of an activation function may be limiting, as it considers only local information. The most recent MultKAN paper [34] addresses this limitation by introducing attribution scores for edges and nodes. These scores are computed iteratively, propagating importance backward from the output layer to the input layer. While we have successfully obtained sparse and very accurate CKANs using only $L _ { 1 }$ and entropy regularization, we anticipate that incorporating these attribution scores into our framework in future research may further enhance the interpretability and performance of CKANs.

## 4.2. Pruning

After training with the sparsification regularization (27), the network may be pruned on the node level. Pruning of node (l, i) is based on its incoming and outgoing scores $I _ { l , i }$ and $O _ { l , i }$ , respectively, defined by:

<a id="eq-28"></a>
$$
I _ { l , i } = \operatorname * { m a x } _ { k } \{ | \phi _ { l - 1 , i , k } | _ { 1 } \} , \qquad O _ { l , i } = \operatorname * { m a x } _ { j } \{ | \phi _ { l , j , i } | _ { 1 } \} .\tag{28}
$$

If either $I _ { l , i }$ or $O _ { l , i }$ are below a certain threshold hyperparameter $\theta ,$ the corresponding node (l, i) is pruned. However, in our application, pruning was not beneficial, as it often removed nodes that had minimal impact on the absolute value of the strain energy function but substantially affected its derivatives, which are critical for accurate stress predictions. Additionally, it introduces the additional hyperparameter θ. Therefore, we fully relied on sparsification regularization. If the spline-based activation function effectively approximated the zero function, we replaced it with a zero function during the symbolification process described in the following section. Nonetheless, exploring alternative pruning strategies in future research—such as those based on the non-local attribution scores proposed in [34]—could be valuable.

## 4.3. Symbolification

In principle, a user could manually inspect the spline activation functions $\phi _ { l , j , i }$ and attempt to identify a symbolic counterpart. However, for large CKAN architectures, automatic identification is generally more practical. To determine a suitable symbolic replacement, the fitting performance of symbolic univariate candidate functions $f _ { l , j , i }$ from a predefined function library B is evaluated for a given $\phi _ { l , j , i }$ . The function library includes common elementary functions such as monomials or the exponential function, e.g., $\mathcal { B } = \{ x , x ^ { 2 } , \ldots , \ln ( x ) , \exp ( x ) , \cos ( x ) , \ldots \}$ If the user has prior knowledge and expects a specific symbolic function, it can also be included in B.

Even if the graphs of the activation function $\phi _ { l , j , i }$ and a candidate function $f _ { l , j , i }$ appear similar, directly replacing $\phi _ { l , j , i }$ with $f _ { l , j , i }$ rarely yields a good fit. Rather, typically shifting and scaling of input and output is additionally required. Thus, identifying a suitable symbolic expression translates to finding a suitable candidate function $f _ { l , j , i } \in B$ and corresponding affine parameters— $- a _ { l , j , i } , b _ { l , j , i } , c _ { l , j , i } , d _ { l , j , i } \in \mathbb { R } ^ { - }$ —such that

<a id="eq-29"></a>
$$
\begin{array} { r } { \phi _ { l , j , i } ( x _ { l , i } ) \approx y _ { l , j , i } ( x _ { l , i } ) : = c _ { l , j , i } f _ { l , j , i } ( a _ { l , j , i } x _ { l , i } + b _ { l , j , i } ) + d _ { l , j , i } . } \end{array}\tag{29}
$$

To solve this optimization problem we first evaluate the activation function $\phi _ { l , j , i }$ at $n _ { s }$ sample points $x _ { l , i } ^ { s }$ to obtain $\phi _ { l , j , , i } ^ { s } = \phi _ { l , j , , i } ( x _ { l , i } ^ { s } )$ The sampling range from which the tuples $\{ ( x _ { l , i } ^ { s } , \phi _ { l , j , i } ^ { s } ) \} _ { s = 1 } ^ { n _ { s } }$ are drawn, as well as the spacing between these tuples, is crucial for accurately identifying the symbolic function $f _ { l , j , i }$ and the associated affine parameters. Details of the sampling strategy are discussed in Appendix D.3. After sampling, the affine parameters are determined for each $f _ { l , j , i } \in B$ , by minimizing the loss function

<a id="eq-30"></a>
$$
\mathcal { L } _ { \mathrm { a f f u n e } } = \frac { 1 } { n _ { s } } \sum _ { s = 1 } ^ { n _ { s } } \left( \frac { \phi _ { l , j , i } ^ { s } - y _ { l , j , i } ( x _ { l , i } ^ { s } ) } { \phi _ { l , j , i } ^ { s } } \right) ^ { 2 } + \frac { 1 } { n _ { s } } \sum _ { s = 1 } ^ { n _ { s } } \left( \frac { \phi _ { l , j , i } ^ { \prime s } - y _ { l , j , i } ^ { \prime } ( x _ { l , i } ^ { s } ) } { \phi _ { l , j , i } ^ { \prime s } } \right) ^ { 2 } ,\tag{30}
$$

where the second term incorporates information on the derivative

<a id="eq-31"></a>
$$
y _ { l , j , i } ^ { \prime } ( x _ { l , i } ^ { s } ) = a _ { l , j , i } c _ { l , j , i } f _ { l , j , i } ^ { \prime } ( a _ { l , j , i } x _ { l , i } ^ { s } + b _ { l , j , i } ) ,\tag{31}
$$

which can be computed analytically since $f _ { l , j , i } ^ { \prime }$ is available in symbolic form. The derivatives $\phi _ { l , j , i } ^ { \prime }$ can be computed either numerically or analytically using established formulas for spline derivatives. The goodness of the fit of all $f _ { l , j , i } \in B$ and the corresponding affine parameters is ranked according to a suitable performance metric, such as the coefficient of determination $R ^ { 2 }$ , and the best is selected as the symbolic counterpart of $\phi _ { l , j , i } ^ { s } .$

In the original KAN [33] and the recent MultKAN [34] paper, this fitting process is performed through an initial iterative grid search over $a _ { l , j , i }$ and $b _ { l , j , i }$ , followed by linear regression to determine $c _ { l , j , i }$ and $d _ { l , j , i } .$ In contrast, we simultaneously optimized these parameters using the BFGS-B optimizer. In our examples, this approach led to a more accurate fit of the symbolized activation functions and significantly improved computational speed, particularly when working with an extensive function library and a large number of extracted sample points $n _ { s } .$ . Moreover, this method allows for applying individual box constraints to the affine parameters, enhancing flexibility and control in the optimization process. For instance, the monotonicity of the spline activation functions can be preserved in the symbolic counterpart by selecting candidate functions $f _ { l , j , i }$ from a function library that contains only monotonic functions, and restricting $a _ { l , j , i } , c _ { l , j , i } \in \mathbb { R } _ { \ge 0 }$ . As a result, the monotonicity of the strain energy function with respect to its inputs is also inherited by its symbolic counterpart, given that a KAN consists of a composition of univariate functions and positively weighted sums, cf. (17).

## 5. Numerical examples

In this section, we assess the performance and capabilities of the proposed Constitutive Kolmogorov–Arnold Networks (CKANs) using four experimental datasets. First, we examine Treloar’s [51] and Kawabata’s [52] experimental data for rubber materials, widely regarded as benchmark datasets in hyperelasticity. Next, we study human brain (cortex) tissue data [53], which exhibit complex nonlinear behavior and tension-compression asymmetry. Finally, we use data from Ecoflex silicone polymers with varying Shore hardness values [54] to demonstrate how CKANs cannot only describe but also predict the mechanical properties of materials.

To train a CKAN, we minimize the difference between the predicted and experimentally measured first Piola–Kirchhoff stresses. In Appendix A.1, we derive the general stress expressions for different functional bases. In all examples, we assume incompressibility, a common assumption for rubber and brain tissue. The hydrostatic pressure p is determined from the assumption of plane stress, which is justified by the loading conditions and the shape of the specimens in the experiments. The detailed stress equations for biaxial tensile and simple shear tests under homogeneous deformation, necessary to reproduce the numerical examples, can be found in Appendix A.2.

![](images/57b37971335d2970ce4df0c13749c838fe247cdb0b632c9186d68cdf004f4c22.jpg)  
Figure 6: Comparison of the descriptive performance on Treloar’s data: Mean squared error (MSE) and coefficient of determination $( \hat { R } ^ { 2 } )$ of each functional basis for predicting the stress component $P _ { 1 1 }$

For simplicity, we report in this section and the related appendices only $\hat { \Psi } ^ { \mathrm { K A N } }$ , as the normalization terms of the strain energy $\Psi ^ { \sigma }$ and $\Psi ^ { \varepsilon }$ directly follow from (22) and (23), respectively. For an isotropic incompressible material, the stress-free reference configuration is guaranteed via the stress contribution of the hydrostatic pressure $p .$ For brevity, the feature vector f is dropped in the notation where not needed explicitly.

## 5.1. Multi-axial loading of vulcanized rubber: Treloar’s and Kawabata’s experiments

The performance of constitutive models for rubber-like materials is often evaluated using the classical experimental dataset on vulcanized rubber reported by Treloar [51]. Several studies have used this prototypical dataset of a highly nonlinear, elastic, and incompressible material to assess and rank the validity of material models [55, 56]. Treloar’s dataset includes uniaxial tension, equibiaxial tension, and pure shear experiments. While many material models in the literature fit a single deformation mode well, most struggle to capture all three deformation modes simultaneously.

Kawabata et al. [52] conducted a series of general biaxial experiments. In these tests, the stretch $\lambda _ { 1 }$ in one direction was fixed at various values while varying the stretch $\lambda _ { 2 }$ in the orthogonal planar direction. During the experiments, the nominal stresses $P _ { 1 1 } ( \lambda _ { 1 } , \lambda _ { 2 } )$ and $P _ { 2 2 } ( \lambda _ { 1 } , \lambda _ { 2 } )$ in the first and second direction, respectively, were recorded. Due to the material’s incompressibility, any kinematically admissible deformation is fully characterized by two independent variables, such as $\lambda _ { 1 }$ and $\lambda _ { 2 }$ or $I _ { 1 }$ and $I _ { 2 } .$ . Thus, Kawabata’s dataset fully characterizes the material behavior under any multi-axial deformation mode within the prescribed stretch range. Indeed, the results of uniaxial, equibiaxial, and pure shear tests can in principle be extracted also from the general biaxial test data, as shown in Figure 8.

As reported in [56], Treloar and Kawabata et al. used vulcanized rubber of the same chemical composition, with only slight deviations observed in the experimental data [57]. Thus, following [56, 57, 58], we trained the CKAN architecture using Treloar’s dataset alone and derived a symbolic strain energy function. This strain energy function was subsequently evaluated for generalization performance on Kawabata’s dataset. We considered the four distinct functional bases for the strain energy function introduced above, that is, the principle stretches $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } \}$ , the principal invariants $\{ I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ , the modified invariants $\{ \iota _ { 1 } , \iota _ { 2 } , I _ { 3 } \}$ , and a mixed set of principal stretches and principal invariants $\{ \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , I _ { 1 } , I _ { 2 } , I _ { 3 } \}$ For each functional basis, the CKAN was trained, symbolic expressions for the strain energy function were derived, and the models were assessed for their training (fitting) performance on Treloar’s data and their validation (prediction) performance on Kawabata’s data.

CKAN performance comparison across four functional bases. For each of the four functional bases, the trained CKAN exhibited high descriptive accuracy on Treloar’s dataset, all achieving $R ^ { 2 } \ge 0 . 9 9 6$ , Figure 6. However, their ability to generalize beyond the training data differed substantially when tested on Kawabata’s biaxial data. In Figure $^ { 7 , }$ we report the mean normalized mean squared error1 (MNMSE) on Kawabata’s dataset, demonstrating that the CKAN using the mixed functional basis outperformed all others. Figure 8a shows its fitting results on Treloar’s data and Figures 8c–8f the generalization performance on Kawabata’s data. The CKAN using the principal-stretch basis was nearly as good as the one using the mixed basis. The modified invariant basis ranked third, while the principal invariant basis exhibited the weakest generalization. These findings align with earlier studies noting that sole reliance on $I _ { 1 }$ and $I _ { 2 }$ may be insufficient for capturing multi-axial deformation in vulcanized rubber [15, 56].

![](images/d901b7985ab695922ffb8b25e825b595106055701bf3da9be05a50f0755f9ff5.jpg)  
Figure 7: Comparison of the generalization performance on Kawabata’s data: Mean normalized mean squared error (MNMSE) of each functional basis for predicting the stress components $P _ { 1 1 }$ and $P _ { 2 2 }$ in the small and large stretch regimes of Kawabata’s data.

Details for each basis. Mixed basis. The mixed basis enabled top performance (average $R ^ { 2 } \ : = \ : 0 . 9 9 9$ on Treloar’s data). Its symbolic strain energy function (Table 1a) resembles an Ogden-type term alongside a quadratic dependence on $I _ { 2 } .$ . However, the larger network architecture prolongs training because separate subnetworks handle the contributions from $I _ { 1 } , I _ { 2 }$ and from $\lambda _ { \alpha } , \lambda _ { \alpha } ^ { - 1 }$ . Despite this computational cost, the mixed approach excels in both descriptive and generalization performance (Figures 8a and 8c–8f).

Principal stretch basis. The purely principal stretch-based CKAN also demonstrated strong generalization, narrowly trailing the mixed basis in generalization performance on Kawabata’s data and maintaining speed similar to the mixed approach (due to multiple evaluations of $\lambda _ { \alpha }$ and $\lambda _ { \alpha } ^ { - 1 } )$ . The recovered symbolic expression (Table 1b) shows a close resemblance to the Ogden model [3], indicating the natural link between principal stretches and rubber material behavior (see Appendix, Figure E.1).

Modified invariant basis. Finally, the CKAN relying on the modified invariants achieved a descriptive performance comparable to the more complex bases on Treloar’s data (cf. Appendix, Figure E.2) but fell short of the principal stretch-based and principal invariant-based formulations in generalization performance. The resulting symbolic function (Table 1c) better distinguishes between uniaxial tension and pure shear and thus outperforms the principal invariant basis when extrapolating to Kawabata’s biaxial scenario.

Principal invariant basis. Although the CKAN with the principal invariant-based formulation reached $R ^ { 2 } = 0 . 9 9 6$ on Treloar’s data (cf. Appendix, Figure E.3), it yielded the largest MNMSE on Kawabata’s dataset (Figure 7). This aligns with previous findings that principal invariants $I _ { 1 }$ and $I _ { 2 }$ alone may not adequately capture multi-axial deformation in vulcanized rubber. On the positive side, the simpler network architecture (only one sub-network) reduces training time, and the final symbolic expression (Table 1d) incorporates polynomial terms in $I _ { 1 } , I _ { 2 }$ and an exponential term in $I _ { 1 }$

Overall, while all formulations fit Treloar’s data well, their ability to generalize to Kawabata’s biaxial results varied considerably. The mixed basis and principal stretch-based CKANs exhibited the best generalization performance, while the modified invariant basis offered a balanced compromise between generalization performance and computational simplicity. The principal invariant basis, though fastest to train, proved least suitable for capturing complex deformations. As the examples underscore, the choice of functional basis should reflect both computational needs and the specific behaviors required for accurate material modeling.

Mixed principal invariant- & stretch-based  
![](images/a028e65d55abbbfe292dd8b5209dff041d3442f6169f90f36114ca0cee36cb1d.jpg)  
(a) Fitting performance on Treloar’s data.

![](images/e654aa7b5e65176da3fd0589a12eddf27aff40bb3b34b9927be7b53c55de3738.jpg)

![](images/a9531f9a02f6d966224b69dd46ba32117fb258b91ea78662facd10cfa68e7818.jpg)

Mixed principal invariant- & stretch-based  
![](images/c16dd10d45bb11368679a470319aab99eb10ef83cf65805523ea285d4a124fe9.jpg)  
(b) CKAN architecture.  
(c) $P _ { 1 1 }$ generalization: small stretch regime of Kawabata’s data.

Mixed principal invariant- & stretch-based  
![](images/dca996abbc12a64610a48d09963cb80d14aaf1ba736df12d968aa1f958841556.jpg)

Mixed principal invariant- & stretch-based  
![](images/f9a4f7cbb8c30f345de69363c41898809b0c0233c8a15ee12f60c8ed7c39e028.jpg)  
(d) $P _ { 1 1 }$ generalization: large stretch regime of Kawabata’s data.  
(e) $P _ { 2 2 }$ generalization: small stretch regime of Kawabata’s data.

Mixed principal invariant- & stretch-based  
![](images/b49091ecfecefa8e86aeaa04c2a5474fdf5843caae7f2294ea81ee74c31ea92a.jpg)  
(f) $P _ { 2 2 }$ generalization: large stretch regime of Kawabata’s data.

Figure 8: Training and validation results for vulcanized rubber. (a) Fitting performance on Treloar’s data [51]. (b) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network. (c)– (f) Generalization performance of the mixed principal invariant- and principal stretch-based CKAN on the biaxial dataset by Kawabata et al. [52], after the CKAN was trained on Treloar’s data only. The solid lines represent the model response. The dots represent the experimental data

Mixed principal invariant- and principal stretch-based
Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2 = $\begin{array} { r } { \hat { \Psi } ^ { \mathrm { K A N } } = \hat { \Psi } _ { I } ^ { \mathrm { K A N } } ( I _ { 1 } , I _ { 2 } ) + \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) } \end{array}$ $\begin{array} { r } { \hat { \Psi } ^ { \mathrm { K A N } } ( I _ { 1 } , I _ { 2 } ) = a ( b I _ { 2 } + 1 ) ^ { 2 } , \quad \hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) = c \left( d \lambda _ { \alpha } + 1 \right) ^ { 3 2 } + e ( f \lambda _ { \alpha } + 1 ) ^ { 1 0 } } \end{array}$

- row 1: c1 = Material parameters ; c2 = a [MPa] d [-] e [MPa] f -]
- row 2: c1 = Material parameters ; c2 = b [-] c [MPa] 2.8333 $7 . 6 0 3 4 \cdot 1 0 ^ { - 4 } 4 . 9 6 3 3 \cdot 1 0 ^ { - 3 }$


(a)

Principal stretch-based
Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2-c5 = $\begin{array} { r } { \hat { \Psi } ^ { \mathrm { K A N } } = \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) + \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ^ { - 1 } ) } \end{array}$ $\hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) = a ( b \lambda _ { \alpha } + 1 ) ^ { 3 0 } + c ( d \lambda _ { \alpha } + 1 ) ^ { 5 } , \quad \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ^ { - 1 } ) = e ( f \lambda _ { \alpha } ^ { - 1 } + 1 ) ^ { 1 5 }$

- row 1: c1 = Strain energy function ; c2 = - ; c3 = - ; c4 = - ; c5 = -
- row 2: c1 = Material parameters ; c2 = a [MPa] ; c3 = b [-] ; c4 = c [MPa] d [-] ; c5 = e [MPa] f [-]
- row 3: c1 = Material parameters ; c2 = 0.0006 ; c3 = 0.0441 ; c4 = 1.1489 0.0736 ; c5 = 0.3981 0.0067


(b)

Modified invariant-based
Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2-c7 = $\hat { \Psi } ^ { \mathrm { K A N } } ( \iota _ { 1 } , \iota _ { 2 } )$ = $a \left( b \iota _ { 2 } + 1 \right) ^ { 2 } - c \mathrm { a t a n } \left( d ( - e \iota _ { 1 } - 1 ) ^ { 3 } + f \right)$

- row 1: c1 = Material parameters ; c2 = a [MPa] ; c3 = b [MPa] ; c4 = c [MPa] ; c5 = d [MPa] ; c6 = e [-] ; c7 = f -]
- row 2: c1 = Material parameters ; c2 = 2.1873 ; c3 = 0.0868 ; c4 = 1024.9 ; c5 = 1.3653 ; c6 = 0.4019 ; c7 = 65.423


(c)

Principal invariant-based
Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2-c6 = $\hat { \Psi } ^ { \mathrm { K A N } } ( I _ { 1 } , I _ { 2 } ) = a \left( b I _ { 1 } + c I _ { 2 } + 1 \right) ^ { 3 } + d \exp ( e I _ { 1 } )$

- row 1: c1 = Material parameters ; c2 = a [MPa] ; c3 = b [-] ; c4 = c [] ; c5 = d [MPa] ; c6 = e [-]
- row 2: c1 = - ; c2 = 468.37 ; c3 = 1.1034 · 10−4 ; c4 = 2.2632 · 10-6 ; c5 = 0.0362 ; c6 = 0.0774


(d)  
<a id="table-1"></a>
Table 1: Symbolic strain energy functions and material parameters for vulcanized rubber discovered by the (a) mixed principal invariant- and principal stretch-based (b) principal stretch-based, (c) modified invariant-based, and (d) principal invariant-based CKAN framework trained on Treloar’s data [51]

## 5.2. Human brain tissue

To demonstrate how the CKAN framework can handle complex biological tissues with limited experimental data and still produce interpretable strain energy functions, we consider human brain tissue experiments from [59]. Specifically, we examine homogeneous deformation modes of uniaxial tension (UT), uniaxial compression (UC), and simple shear (SS). These datasets were obtained from cubic samples of the cortex region, excised from ten different human brains. For UT and UC, the experimental measurements consist of the in-plane stretches and corresponding nominal stress, while simple shear data comprise shear displacement and nominal shear stress. All tests were performed within the elastic regime, but the dataset remains sparse, covering only a limited range of deformations. Unlike the more extensive rubber datasets of Sections 5.1, the primary focus here is on how effectively the identified strain energy functions describe each observed deformation mode rather than on wide-range extrapolation.

![](images/9bb38e9dcc1effe9ef590f620bfab4db5cb1e6dc9117a72f351eb072469d1aa1.jpg)

![](images/c9b64e4ee5ae735e6969e67893392668484afc82141d34b2665d539cb0cd43c7.jpg)

![](images/4d1f483f8b50f60d6aa1779f8378b34e708218e6bcb4686e62aee6195c67feca.jpg)  
(a) Fitting results: experimental data (dots) and performance of CKAN (solid lines)

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2-c3 = ¯KAN = ∑β=1 ∞KAN(λα) + ∑Σα=1∼KAN(λ−1) $\hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) = a ( b \lambda _ { \alpha } - 1 ) ^ { 4 } ,$ $\hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ^ { - 1 } ) = c \exp ( d \lambda _ { \alpha } ^ { - 1 } )$

- row 1: c1 = Material parameters ; c2 = a [MPa] ; c3 = b [-] c [MPa] d [-]
- row 2: c1 = Material parameters ; c2 = 104.0147 0.9639 ; c3 = 14.4781 0.1410


(b) Discovered strain energy function and material parameters.

![](images/62303c8f8ac63c9cc987a13f5f37df756bfac4f458e727ec40b73d0b0a323466.jpg)  
(c) CKAN architecture.  
Figure 9: Descriptive performance of CKAN based on principal stretches for human brain (cortex) tissue [59]: (a) Performance of CKAN simultaneously fitted to uniaxial tension, compression, and simple shear data. (b) Resulting strain energy functions and material parameters. (c) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network.

Principal stretches as the most effective basis for brain tissue. Among the three functional bases (principal stretches, principal invariants, and modified invariants) tested for this example, the principal stretchbased formulation provided the best descriptive performance for UT, UC, and SS. Figure 9 illustrates this performance. Figure 10 compares the mean squared error (MSE) and $R ^ { 2 }$ metrics for each basis, illustrating that principal stretches capture both tension-compression asymmetry and shear response more accurately. By default, the network included terms involving both $\lambda _ { \alpha }$ and their reciprocals $\lambda _ { \alpha } ^ { - 1 }$ , mirroring the behavior noted in Ogden-type models [53, 60, 61]. In fact, increasing sparsity (Section 4) often compressed the strain energy to a single function of the reciprocal stretches,

$$
\hat { \Psi } ^ { \mathrm { K A N } } = \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } \big ( \lambda _ { \alpha } ^ { - 1 } \big ) , \quad \mathrm { w i t h } \quad \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } \big ( \lambda _ { \alpha } ^ { - 1 } \big ) = a \big ( \lambda _ { \alpha } ^ { - 1 } + b \big ) ^ { 1 8 } ,
$$

![](images/d76f557abe0d7b07b70bb553810d46ebe120ee7470d418b76ccd5b5fba90acd4.jpg)  
Figure 10: Comparison of the descriptive performance on the brain tissue data. Mean squared error (MSE) and coefficient of determination (R2) of the symbolic strain energy functions for the human brain (cortex) each using a different functional basis.

highlighting the pivotal role of $\lambda _ { \alpha } ^ { - 1 }$ in capturing UC and SS. However, this single-term model struggles with the Sshaped stress response of UT, underlining the need for additional terms to accurately depict tension-compression asymmetry. The fitting results of the one-term strain energy function, along with the corresponding material parameters, are presented in the Appendix in Figure F.1.

Alternative bases: principal and modified invariants. The principal invariant-based CKAN converged to a strain energy function solely dependent on the second invariant $I _ { 2 }$ . This choice agrees with earlier observations that the brain’s distinctive shape-change-dominated behavior can be effectively modeled by functions of $I _ { 2 }$ [62]. Although this approach performed well for uniaxial tension and simple shear, it struggled with uniaxial compression, as shown in the Appendix in Figure F.2. Similarly, the modified invariant-based formulation produced nearly identical results, relying exclusively on ι2 (cf. Appendix, Figure F.3). Consequently, both invariantbased approaches captured certain deformation modes but fell short in describing the full tension-compression asymmetry observed in brain tissue.

Altogether, these findings demonstrate that the choice of functional basis critically influences model performance, particularly for materials exhibiting pronounced tension-compression asymmetry. While invariant-based and modified invariant-based CKANs suffice for tension and shear, the principal stretch-based formulation offers a more comprehensive description of brain tissue mechanics. Unlike the rubber datasets of Sections 5.1, this dataset does not permit a rigorous evaluation of generalizability due to the lack of multi-axial or biaxial tension data in brain tissue. Nevertheless, the significant differences in descriptive performance across the three functional bases considered underscore the importance of selecting an appropriate representation for the targeted material and deformation modes.

## 5.3. Ecoflex silicone polymer

Silicone elastomers are highly versatile materials extensively used in biomedical engineering [63], soft robotics [64], and wearable devices [65] due to their biocompatibility, thermal stability, and stretchability. Ecoflex, a commercial silicone elastomer, is available in various Shore hardness levels, which directly correlate with its stiffness. In [54], extensive uniaxial tension tests were conducted, including uniaxial cyclic loading-unloading tests on Ecoflex with varying Shore hardness levels.

To demonstrate the utility of auxiliary features in constitutive modeling, we analyzed virgin loading curves from these cyclic tests, incorporating Shore hardness as an additional input to the CKAN. Specifically, Shore hardness values $s \in \{ \mathrm { O O - 1 0 ,  O O - 2 0 , O O - 3 0 , O O - 5 0 } \}$ and maximal uniaxial stretch $\lambda _ { \operatorname* { m a x } } = 6$ were considered. Due to the small dataset, we employed leave-one-out cross-validation, withholding one Shore hardness level for validation while training on the others. This setup allowed us to evaluate the model’s predictive capability in interpolating and extrapolating material behavior across different Shore hardness levels.

Feature augmentation for predictive constitutive modeling. In many elastomeric and collagenous tissue models, the influence of additional parameters, such as filler volume fraction [66] or cross-link density [67], is often captured through strain amplification factors $\chi .$ These factors modify the principal invariants as follows:

<a id="eq-32"></a>
$$
\hat { I } _ { i } = \chi ( s ) ( I _ { i } - 3 ) + 3 , \quad i = 1 , 2 ,\tag{32}
$$

allowing for direct parametrization of the constitutive model by an external feature. However, determining an appropriate functional form for $\chi$ can be challenging and is often highly material-specific. In this study, we adopt a simpler approach to incorporate the Shore hardness s. First, s is normalized using

<a id="eq-33"></a>
$$
\bar { s } = \frac { s - s _ { \operatorname* { m i n } } } { s _ { \operatorname* { m a x } } - s _ { \operatorname* { m i n } } } ,\tag{33}
$$

where $s _ { \mathrm { m a x } } = 5 0$ and $s _ { \mathrm { m i n } } = 1 0$ The resulting dimensionless variable s¯ is then included via the feature vector $f ,$ as input to the CKAN. A basic 2-layer CKAN architecture with the topology $\pmb { \mathcal { N } } = [ 3 , 1 , 1 ]$ is utilized to learn a strain energy function that explicitly incorporates the normalized Shore hardness s¯. Given that the dataset consists exclusively of uniaxial tension data and the primary objective is to evaluate generalizability across different Shore hardness levels, we adopt the computationally efficient principal invariant-based CKAN formulation. Due to the small dataset and the well-documented relationship that higher Shore hardness generally corresponds to stiffer material behavior [54], we additionally impose a monotonicity constraint on the relation between s¯ and the strain energy, see Appendix D.2 for details.

Training results (descriptive performance) and validation results (predictive performance). Figure 11 and 12 visualize the results of the identified symbolic strain energy function on the training and validation dataset. The symbolic strain energies demonstrate excellent agreement with the experimental data, achieving accurate fits to the training dataset and reliable predictions for the Shore hardness levels withheld in the respective training process. Especially, in extrapolating the stress-stretch curve for the withheld Shore hardness levels OO-10 and OO-20 in Figure 12(a) and 12(b), respectively, precise predictions are achieved.

![](images/c0b6523353539f98fca33144e3c7167d8ee4b94dbfd161cfe310a68e221e8b9c.jpg)  
Figure 11: Comparison of the predictive performance on the Ecoflex silicone polymer data. Mean squared error (MSE) and coefficient of determination $( R ^ { 2 } )$ of the stress curves generated from the discovered symbolic principal invariant-based strain energy functions for Ecoflex silicone on the training and validation set using leave-one-out cross-validation.

Symbolic strain energy functions. The symbolic strain energy functions independently identified by the CKANs across the four training datasets are listed in [Table 2](#table-2). Notably, the identified strain energy functions share the same structure, with a hyperbolic cosine of $I _ { 1 }$ and a quadratic function of s¯. This similarity is also visible in the learned network topologies and activation functions illustrated in Figure 13. The following characteristics of the identified strain energy functions stand out: First, through the training process, the second principal invariant $I _ { 2 }$ is effectively excluded from the input space, probably because of its strong correlation with $I _ { 1 }$ in uniaxial tensile tests. In fact, in such tests, $I _ { 2 }$ can be uniquely expressed as a function of $I _ { 1 }$ . Second, the identified material parameters d and e, which operate directly on $I _ { 1 }$ within the hyperbolic cosine function, are very similar across all training data sets.

The discovered symbolic expression underscores the capability of the CKAN framework to identify interpretable and predictive material models. Additionally, our findings demonstrate the efficacy of feature augmentation in enabling predictive modeling of materials with variable properties, such as Ecoflex silicone elastomers.

![](images/9528b45bd4cca127858418b7c4138785a66e860ff4085088b698b3ecd8c1584f.jpg)  
(a)

![](images/4b5ce0548cf6e9f787be7d766b1cad490b6118da5a50f2afcb5eaa133da64bd1.jpg)  
(b)

![](images/76a50250ffdcc7b0174cb2f7c827920e97dd3567e3c7da599afde6983b0347c1.jpg)  
(c)

![](images/51211cb1e252053aed659f27546bcbcf16c2b2da611f1e708f7966791f7abae3.jpg)  
(d)  
Figure 12: Training results (descriptive performance) and validation results (predictive performance) for Ecoflex silicone polymer data from [54] for principal invariant-based symbolic CKANs applied in leave-one-out cross-validation scheme. The lines represent the model response, and the dots the experimental data. Blue indicates data provided during the training (and fitting performance of the model), and orange indicates data withheld during the respective training process. The orange lines thus indicate the ability of the trained CKAN to predict the behavior of a material type (with a different Shore hardness level) for which no testing data was provided within the training data.

Leave out Shore O0-10

![](images/43f5efcc151343679af8aea26146cb553b5735c99278fb2c0c8a5b911e53c438.jpg)

Leave out Shore O0-20

![](images/85406f1fc2ab0d64f7252dbc2f493da0ae2f5696e279f966ecb4584ee531d1a4.jpg)

Leave out Shore OO-30

![](images/c0bdda436a0eaea13377f8e5aef691dc71d47da235c353845110308109067ccc.jpg)

Leave out Shore OO-50

![](images/a7965ea31a2e11abc9a2a3b5c45eb6a3de6fd23a77304fa7426d6e41b3d9267f.jpg)  
Figure 13: CKAN architectures obtained during the leave-one-out cross-validation test for Ecoflex silicone polymer data. The red graphs illustrate the symbolic activation functions $f _ { i , j , k } ,$ and the red lines are the only remaining connections after the training. Unconnected nodes indicate activation functions identical to zero. The principal invariants $I _ { 1 }$ and $I _ { 2 } ,$ along with the normalized Shore hardness s¯ as an additional feature formed the input to the CKANs. However, the second principal invariant $I _ { 2 }$ was discarded during training across all datasets. That ${ \mathrm { i s } } ,$ it was identified as irrelevant.

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Left out
- c2-c6 = Strain energy function $\hat { \Psi } ^ { \mathrm { K A N } } = a \left[ \left( b \bar { s } + 1 \right) ^ { 2 } + c \cosh \left( d I _ { 1 } + e \right) + f \right] ^ { 3 }$

- row 1: c1 = Left out ; c2 = a [MPa] ; c3 = b [-] ; c4 = Material parameters c [-] ; c5 = d [-] ; c6 = e [-] f [-]
- row 2: c1 = Shore 00-10 ; c2 = 9.6046 ; c3 = 0.3722 ; c4 = 0.2392 ; c5 = 0.0092 ; c6 = 0.0805 -0.3287
- row 3: c1 = Shore 00-20 ; c2 = 6.4998 ; c3 = 0.3427 ; c4 = 0.4190 ; c5 = 0.0100 0.0800 ; c6 = -0.6707
- row 4: c1 = Shore 00-30 ; c2 = 6.4998 ; c3 = 0.3427 ; c4 = 0.4190 ; c5 = 0.0100 ; c6 = 0.0800 -0.6707
- row 5: c1 = Shore 00-50 ; c2 = 5.4116 ; c3 = 0.4997 ; c4 = 0.1585 ; c5 = 0.0131 ; c6 = 0.1045 -0.1422


<a id="table-2"></a>
Table 2: Strain energy function and material parameters discovered by the principal invariant-based CKAN trained on Ecoflex silicone polymer data from [54] using leave-one-out cross-validation.

## 6. Conclusions

Existing approaches to mechanical constitutive modeling often require a trade-off between accuracy (fitting performance), interpretability, and extrapolability, while also struggling to predict the properties of unknown materials. In this paper, we introduced Constitutive Kolmogorov–Arnold Networks (CKANs), a new framework for discovering symbolic mechanical constitutive laws for materials. CKANs build on Kolmogorov–Arnold Networks (KANs) and incorporate symbolic regression as a post-processing step. This combination achieves high accuracy, interpretability, and extrapolability simultaneously. Furthermore, thanks to their flexible neural network architecture, CKANs demonstrate strong generalization capabilities, making them well-suited for predicting the behavior of previously unseen materials.

Interpretability. CKANs provide symbolic expressions for the mechanical constitutive behavior of materials. These symbolic expressions are as easy to interpret as traditional, manually derived symbolic constitutive equations. In particular, CKANs can automatically recover from experimental data insights previously obtained through theoretical derivations. For instance, in our example on human brain tissue, CKANs using principal and modified invariants as input identified the second invariant as the key variable for constitutive modeling, aligning with [62, 68]. Similarly, CKANs based on principal stretches recognized an Ogden-type formulation, consistent with prior findings [59, 60]. In contrast, previous data-driven model discovery approaches rely on a predefined library of building block expressions [25, 26, 69, 70], which limits the variety of possible constitutive models.

Computational efficiency. Using sparsification techniques during training, the CKAN architecture effectively eliminates non-essential connections, resulting in sparse symbolic expressions. This sparsity enhances computational efficiency, making CKANs well-suited for finite element software implementation.

Extrapolability. CKANs build on the concept of constitutive artificial neural networks (CANNs) originally introduced in [22, 23] inheriting their strong extrapolation capabilities. For instance, when trained solely on Treloar’s data (uniaxial tension, equibiaxial tension, pure shear), CKANs accurately predict stress-strain curves in Kawabata’s multi-axial dataset.

Predictive modeling. Like CANNs, CKANs are very flexible regarding their input. By incorporating additional information beyond stress-strain data, they can predict the mechanical behavior of unknown materials. We demonstrated this by using Shore hardness data for Ecoflex polymers. However, as shown for CANNs, CK-ANs could also leverage microstructural imaging data or processing information to enhance material property predictions [24].

Limitations and future directions. Despite the advantages shown here, certain limitations remain. Some manual intervention is required for hyperparameter tuning and symbolic regression, highlighting the need for automated solutions. AI-driven meta-optimization [71] could streamline these steps, accelerating the discovery of near-optimal models. Another avenue for future research is the extension of CKANs to more complex materials, e.g., anisotropic [22, 72] or inelastic materials [23, 27], and multi-physics problems [73], potentially aided by a next-generation neural architecture (KAN 2.0) [34]. Finally, extensive validation under real-world conditions and incorporation of uncertainty quantification will be vital to firmly establish CKANs as a robust tool for constitutive modeling.

Summary. Reliable constitutive equations are crucial in computational mechanics, especially for high-stakes applications such as biomedical or aerospace engineering. While black-box models can provide high predictive accuracy, their lack of transparency limits their use in settings where interpretability and reliability are essential. The CKAN framework presented here offers a compelling alternative, combining robust performance and predictive capabilities with symbolically interpretable strain energy functions. This makes CKANs a tailor-made tool for future virtual material design and the development of digital twins of complex systems in high-stakes applications.

## Acknowledgments

We gratefully acknowledge ZiSheng Liao (South China University of Technology, Guangzhou) for providing the experimental data of Ecoflex silicone polymer. Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – 533187597, 517243167.

## A. First Piola–Kirchhoff stresses

Here, we summarize the derivation of the first Piola-Kirchhoff stresses P for strain energy functions expressed in terms of the different functional bases considered in this paper. Subsequently, the general expressions of P are specified for the homogeneous deformation modes of biaxial tension and simple shear, which are essential for training our CKANs.

## A.1. General

## A.1.1. Principal invariant-based strain energy functions

Inserting the principal invariant-based strain energy functions $( 1 0 ) _ { 1 }$ and $( 1 1 ) _ { 1 }$ into (8), and applying the chain rule along with the differentiation relations

$$
\frac { \partial I _ { 1 } } { \partial \mathbf { C } } = \mathbf { I } , \qquad \frac { \partial I _ { 2 } } { \partial \mathbf { C } } = I _ { 1 } \mathbf { I } - \mathbf { C } , \qquad \frac { \partial I _ { 3 } } { \partial \mathbf { C } } = I _ { 3 } \mathbf { C } ^ { - 1 } ,\tag{A.1}
$$

yields the following first Piola-Kirchhoff stresses for compressible and incompressible materials, respectively:

$$
\mathbf { P } = 2 \left[ \left( { \frac { \partial \Psi } { \partial I _ { 1 } } } + I _ { 1 } { \frac { \partial \Psi } { \partial I _ { 2 } } } \right) \mathbf { F } - { \frac { \partial \Psi } { \partial I _ { 2 } } } \mathbf { F C } + I _ { 3 } { \frac { \partial \Psi } { \partial I _ { 3 } } } \mathbf { F } ^ { - \mathrm { T } } \right] ,\tag{A.2}
$$

$$
\mathbf { P } = - p \mathbf { F } ^ { - \mathrm { T } } + 2 \left[ \left( { \frac { \partial \Psi } { \partial I _ { 1 } } } + I _ { 1 } { \frac { \partial \Psi } { \partial I _ { 2 } } } \right) \mathbf { F } - { \frac { \partial \Psi } { \partial I _ { 2 } } } \mathbf { F C } \right] .\tag{A.3}
$$

## A.1.2. Modified invariant-based strain energy functions

For a strain energy function expressed in terms of the modified invariants $\iota _ { 1 }$ and $\iota _ { 2 } .$ , inserting the differentiation relations

$$
\frac { \partial \hat { \Psi } } { \partial I _ { 1 } } = \frac { \partial \hat { \Psi } } { \partial \iota _ { 1 } } \frac { \partial \iota _ { 1 } } { \partial I _ { 1 } } = \frac { 1 } { 6 \iota _ { 1 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 1 } } , \qquad \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } = \frac { \partial \hat { \Psi } } { \partial \iota _ { 2 } } \frac { \partial \iota _ { 2 } } { \partial I _ { 2 } } = \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 2 } } ,\tag{A.4}
$$

into (A.2) and (A.3) yields the following first Piola-Kirchhoff stresses for compressible and incompressible materials, respectively:

$$
\mathbf { P } = 2 \left[ \left( { \frac { 1 } { 6 \iota _ { 1 } } } { \frac { \partial \Psi } { \partial \iota _ { 1 } } } + I _ { 1 } { \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } } { \frac { \partial \Psi } { \partial \iota _ { 2 } } } \right) \mathbf { F } - { \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } } { \frac { \partial { \hat { \Psi } } } { \partial \iota _ { 2 } } } \mathbf { F C } + I _ { 3 } { \frac { \partial \Psi } { \partial I _ { 3 } } } \mathbf { F } ^ { - \mathrm { T } } \right] ,\tag{A.5}
$$

$$
\mathbf { P } = - p \mathbf { F } ^ { - \mathrm { T } } + 2 \left[ \left( { \frac { 1 } { 6 \iota _ { 1 } } } { \frac { \partial { \hat { \Psi } } } { \partial \iota _ { 1 } } } + I _ { 1 } { \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } } { \frac { \partial { \hat { \Psi } } } { \partial \iota _ { 2 } } } \right) \mathbf { F } - { \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } } { \frac { \partial { \hat { \Psi } } } { \partial \iota _ { 2 } } } \mathbf { F C } \right] .\tag{A.6}
$$

## A.1.3. Principal stretch-based strain energy functions

We substitute the principal stretch-based strain energy functions $( 1 0 ) _ { 2 }$ and $( 1 1 ) _ { 2 }$ into (8). Applying the chain rule along with the relations

$$
\frac { \partial \lambda _ { \alpha } } { \partial \mathbf { C } } = \frac { 1 } { 2 \lambda _ { \alpha } } N _ { \alpha } \otimes N _ { \alpha } , \qquad \frac { \partial J } { \partial \lambda _ { a } } = \frac { J } { \lambda _ { \alpha } } , \qquad \mathbf { F } N _ { \alpha } = \lambda _ { \alpha } \pmb { n } _ { \alpha } ,\tag{A.7}
$$

yields the spectral representation of the first Piola-Kirchhoff stress for compressible and incompressible materials, respectively,

$$
{ \bf P } = \sum _ { \alpha = 1 } ^ { 3 } \underbrace { \frac { \partial \Psi } { \partial \lambda _ { \alpha } } } _ { = P _ { \alpha } } { \pmb n } _ { \alpha } \otimes { \pmb N } _ { \alpha } ,\tag{A.8}
$$

$$
\mathbf { P } = \sum _ { \alpha = 1 } ^ { 3 } \underbrace { \left( - \frac { p } { \lambda _ { \alpha } } + \frac { \partial \Psi } { \partial \lambda _ { \alpha } } \right) } _ { \hat { P } _ { \alpha } } n _ { \alpha } \otimes N _ { \alpha } ,\tag{A.9}
$$

where $P _ { \alpha }$ and $\hat { P } _ { \alpha }$ denote the principal stresses.

Finally, we specialize the general expressions (A.8) and (A.9) for the compressible and incompressible separable strain energy functions (12) and (13). In the compressible case,

$$
\Psi ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \pmb f } ) = \sum _ { \alpha = 1 } ^ { 3 } \omega _ { 1 } ( \lambda _ { \alpha } , { \pmb f } ) + \sum _ { \alpha = 1 } ^ { 3 } \omega _ { - 1 } ( \nu _ { \alpha } , { \pmb f } ) + \Omega ( \lambda _ { 1 } \lambda _ { 2 } \lambda _ { 3 } , { \pmb f } )\tag{A.10}
$$

and the corresponding first Piola–Kirchhoff stress is

$$
\mathbf { P } = 2 \mathbf { F } { \frac { \partial \Psi } { \partial \mathbf { C } } } = 2 \mathbf { F } \left[ \left( \sum _ { \alpha = 1 } ^ { 3 } { \frac { \partial \omega _ { 1 } } { \partial \lambda _ { \alpha } } } { \frac { \partial \lambda _ { \alpha } } { \partial \mathbf { C } } } + \sum _ { \alpha = 1 } ^ { 3 } { \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \alpha } } } { \frac { \partial \nu _ { \alpha } } { \partial \mathbf { C } } } \right) + \sum _ { \alpha = 1 } ^ { 3 } { \frac { \partial \Omega } { \partial J } } { \frac { \partial J } { \partial \lambda _ { \alpha } } } { \frac { \partial \lambda _ { \alpha } } { \partial \mathbf { C } } } \right] .\tag{A.11}
$$

Using (A.7) and

$$
\frac { \partial \nu _ { \alpha } } { \partial \mathbf { C } } = \frac { \nu _ { \alpha } } { 2 } \left( \mathbf { C } ^ { - 1 } - \frac { 1 } { \lambda _ { \alpha } ^ { 2 } } \pmb { N } _ { \alpha } \otimes \pmb { N } _ { \alpha } \right) , \quad \mathbf { C } ^ { - 1 } = \sum _ { \alpha = 1 } ^ { 3 } \frac { 1 } { \lambda _ { \alpha } ^ { 2 } } \pmb { N } _ { \alpha } \otimes \pmb { N } _ { \alpha } ,\tag{A.12}
$$

we obtain

$$
\begin{array} { r l } & { \mathbf { P } = \mathbf { F } \left[ \displaystyle \sum _ { \alpha = 1 } ^ { 3 } \frac { 1 } { \lambda _ { \alpha } } \frac { \partial \omega _ { 1 } } { \partial \lambda _ { \alpha } } N _ { \alpha } \otimes N _ { \alpha } + \displaystyle \sum _ { \beta = 1 } ^ { 3 } \nu _ { \beta } \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \beta } } \left( \displaystyle \sum _ { \alpha = 1 } ^ { 3 } \frac { 1 } { \lambda _ { \alpha } ^ { 2 } } N _ { \alpha } \otimes N _ { \alpha } \right) \right. } \\ & { \qquad \left. - \displaystyle \sum _ { \alpha = 1 } ^ { 3 } \frac { \nu _ { \alpha } } { \lambda _ { \alpha } ^ { 2 } } \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \alpha } } N _ { \alpha } \otimes N _ { \alpha } + \displaystyle \sum _ { \alpha = 1 } ^ { 3 } \frac { \partial \Omega } { \partial J } \frac { J } { \lambda _ { \alpha } ^ { 2 } } N _ { \alpha } \otimes N _ { \alpha } \right] } \\ & { \mathbf { \Lambda } = \displaystyle \sum _ { \alpha = 1 } ^ { 3 } \left[ \displaystyle \frac { \partial \omega _ { 1 } } { \partial \lambda _ { \alpha } } + \frac { 1 } { \lambda _ { \alpha } } \displaystyle \sum _ { \beta = 1 } ^ { 3 } \nu _ { \beta } \displaystyle \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \beta } } - \frac { \nu _ { \alpha } } { \lambda _ { \alpha } } \displaystyle \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \alpha } } + \nu _ { \alpha } \displaystyle \frac { \partial \Omega } { \partial J } \right] n _ { \alpha } \otimes N _ { \alpha } . } \end{array}\tag{A.13}
$$

(A.14)

Comparing (A.14) and (A.8) finally yields

$$
P _ { \alpha } = \frac { \partial \Psi } { \partial \lambda _ { \alpha } } = \frac { \partial \omega _ { 1 } } { \partial \lambda _ { \alpha } } + \frac { 1 } { \lambda _ { \alpha } } \sum _ { \beta = 1 } ^ { 3 } \nu _ { \beta } \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \beta } } - \frac { \nu _ { \alpha } } { \lambda _ { \alpha } } \frac { \partial \omega _ { - 1 } } { \partial \nu _ { \alpha } } + \nu _ { \alpha } \frac { \partial \Omega } { \partial J } .\tag{A.15}
$$

For the incompressible case, the strain energy function takes on the form

$$
\Psi = \hat { \Psi } ( \lambda _ { 1 } , \lambda _ { 2 } , \lambda _ { 3 } , { \bf f } ) - p ( J - 1 ) = \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { 1 } ( \lambda _ { \alpha } , { \bf f } ) + \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { - 1 } ( \lambda _ { \alpha } ^ { - 1 } , { \bf f } ) - p ( J - 1 ) .\tag{A.16}
$$

Using

$$
\frac { \partial \lambda _ { \alpha } ^ { - 1 } } { \partial { \bf C } } = - \frac { 1 } { 2 \lambda _ { \alpha } ^ { 3 } } N _ { \alpha } \otimes N _ { \alpha }\tag{A.17}
$$

and following the same steps as in the compressible case, we obtain

$$
P _ { \alpha } = - \frac { p } { \lambda _ { \alpha } } + \frac { \partial \hat { \Psi } } { \partial \lambda _ { \alpha } } = - \frac { p } { \lambda _ { \alpha } } + \frac { \partial \hat { \omega } _ { 1 } } { \partial \lambda _ { \alpha } } - \frac { 1 } { \lambda _ { \alpha } ^ { 2 } } \frac { \partial \hat { \omega } _ { - 1 } } { \partial \lambda _ { \alpha } ^ { - 1 } } .\tag{A.18}
$$

## A.2. Special deformation modes

In the numerical examples presented in Section 5, we use experimental stress data from biaxial tensile and simple shear tests on rubber and human brain tissue, conducted under conditions of homogeneous deformation. During training, the error between the experimental stress data and the stress predicted by the CKAN is minimized, thereby implicitly learning the strain energy function. Consequently, we specify the stress tensor associated with the strain energy function for these special load cases.

In the following, the component indices of tensors refer to the fixed Cartesian coordinate system with basis vectors $\{ E _ { 1 } , E _ { 2 } , E _ { 3 } \}$ illustrated in Figure A.14. For the ease of notation, we simply equate in the following tensors with the matrices representing their components. This notation is unambiguous and thus justified because we always refer to the above fixed and well-defined basis.

![](images/988960129ba50ce913915f9ca23116fd52308b2f869a07c2979571125d8f0c82.jpg)

Table (repaired from HTML)

| Deformation mode | $\lambda _ { 1 }$ $\lambda _ { 2 }$ | $\lambda _ { 3 }$ |
| --- | --- | --- |
| Uniaxial tension | λ $\lambda ^ { - 1 / 2 }$ | $\lambda ^ { - 1 / 2 }$ |
| Equibiaxial tension | λ λ | $\lambda ^ { - 2 }$ |
| Pure shear | λ 1 | $\lambda ^ { - 1 }$ |


![](images/0fec748d02237a4e2d43387790c225dfbb4627f7c99becaddf8b1f4e2f7c5029.jpg)  
(a) General biaxial tensile test.  
(b) Special biaxial tensile test.  
(c) Simple shear test.  
Figure A.14: Homogeneous deformations. (a) In a general biaxial tensile test, a thin incompressible material specimen is stretched in the $E _ { 1 ^ { - } }$ and E2-directions by two independent stretches $\lambda _ { 1 }$ and $\lambda _ { 2 } ,$ respectively. The stretch $\lambda _ { 3 }$ in the thickness direction $\mathbf { E } _ { 3 }$ is determined by the incompressibility condition. (b) Common special cases of the general biaxial tensile test are characterized by fixed ratios between the stretches $\lambda _ { 1 }$ and $\lambda _ { 2 } . { \mathrm { ~ ( c ) } }$ In a simple shear test, the top and bottom surfaces of an incompressible material specimen are sheared relative to each other by an angle $\vartheta ,$ while maintaining their initial distance in the $\mathbf { { \mathcal { E } } _ { 2 } }$ -direction.

## A.2.1. Biaxial tension

In biaxial tensile tests, we stretch a thin material specimen in two orthogonal directions $\pmb { { \cal E } } _ { 1 }$ and $\mathbf { { \cal E } } _ { 2 }$ by stretches $\lambda _ { 1 }$ and $\lambda _ { 2 } .$ Figure A.14a. The incompressibility condition determines the stretch in the thickness direction $E _ { 3 } \colon \lambda _ { 3 } = ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 }$ . Although $\lambda _ { 1 }$ and $\lambda _ { 2 }$ can be independently controlled in a general biaxial tension test [52], specific test protocols in which $\lambda _ { 1 }$ and $\lambda _ { 2 }$ follow predefined functional relationships are often employed, Figure A.14b. For a biaxial tensile test, the deformation gradient in matrix notation and the principal invariants are

$$
\begin{array} { r } { \mathbf { F } = \left[ \begin{array} { c c c } { \lambda _ { 1 } } & { 0 } & { 0 } \\ { 0 } & { \lambda _ { 2 } } & { 0 } \\ { 0 } & { 0 } & { ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 2 } } \end{array} \right] , \qquad I _ { 1 } = \lambda _ { 1 } ^ { 2 } + \lambda _ { 2 } ^ { 2 } + ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 2 } , \quad I _ { 2 } = \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } ^ { 2 } + \lambda _ { 1 } ^ { - 2 } + \lambda _ { 2 } ^ { - 2 } , \quad I _ { 3 } = 1 . } \end{array}\tag{A.19}
$$

The only non-zero stress components are $\mathrm { P _ { 1 1 } }$ and $\mathrm { P _ { 2 2 } }$ and depending on the employed functional basis for the strain energy function, we arrive at the following expressions:

Principal invariant-based strain energy function. Inserting the deformation gradient and first principal invariant of a biaxial tensile deformation from (A.19), along with the incompressibility condition, $\lambda _ { 3 } = ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 }$ , into (A.3) allows us to determine the hydrostatic pressure $p$ from the plane stress assumption, $\mathrm { P _ { 3 3 } } = 0 \mathrm { : }$

$$
p = \frac { 2 } { \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } ^ { 2 } } \Bigg [ \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \left( \lambda _ { 1 } ^ { 2 } + \lambda _ { 2 } ^ { 2 } \right) \Bigg ] ,\tag{A.20}
$$

Substituting p back into (A.3) results in

$$
\mathbf { P } = \left[ \begin{array} { c c c } { 2 \left( \lambda _ { 1 } - \frac { 1 } { \lambda _ { 1 } ^ { 3 } \lambda _ { 2 } ^ { 2 } } \right) \left( \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \lambda _ { 2 } ^ { 2 } \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \right) } & { 0 } & { 0 } \\ { 0 } & { 2 \left( \lambda _ { 2 } - \frac { 1 } { \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } ^ { 3 } } \right) \left( \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \lambda _ { 1 } ^ { 2 } \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \right) } & { 0 } \\ { 0 } & { 0 } & { 0 } \end{array} \right] .\tag{A.21}
$$

Modified invariant-based strain energy function. Inserting the differentiation relations (A.4) into (A.21) yields the expression for the modified invariant formulation:

$$
\mathbf { P } = \left[ \begin{array} { c c c } { 2 \left( \lambda _ { 1 } - \frac { 1 } { \lambda _ { 1 } ^ { 3 } \lambda _ { 2 } ^ { 2 } } \right) \left( \frac { 1 } { 6 \iota _ { 1 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 1 } } + \lambda _ { 2 } ^ { 2 } \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 2 } } \right) } & { 0 } & { 0 } \\ { 0 } & { 2 \left( \lambda _ { 2 } - \frac { 1 } { \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } ^ { 3 } } \right) \left( \frac { 1 } { 6 \iota _ { 1 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 1 } } + \lambda _ { 1 } ^ { 2 } \frac { 1 } { 9 \iota _ { 2 } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial \iota _ { 2 } } \right) } & { 0 } \\ { 0 } & { 0 } & { 0 } \end{array} \right] .\tag{A.22}
$$

Principal stretch-based strain energy function. In a biaxial tensile test of a homogeneous isotropic material, only normal stresses arise, and consequently, the principal directions $N _ { \alpha }$ and ${ \mathbf { } } n _ { \alpha } .$ and the basis vectors ${ \pmb E } _ { \alpha }$ coincide. In this case, the Cartesian stress components directly equate with the principal stresses. Utilizing the plane stress assumption, $\mathrm { P _ { 3 3 } = 0 }$ , to determine the hydrostatic pressure p from (A.9) gives:

$$
p = \frac { 1 } { \lambda _ { 1 } \lambda _ { 2 } } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } ,\tag{A.23}
$$

therefore, substituting p back into (A.9), gives:

$$
\mathbf { P } = \left[ \begin{array} { c c c } { \frac { \partial \hat { \Psi } } { \partial \lambda _ { 1 } } - \frac { 1 } { \lambda _ { 1 } ^ { 2 } \lambda _ { 2 } } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } } & { 0 } & { 0 } \\ { 0 } & { \frac { \partial \hat { \Psi } } { \partial \lambda _ { 2 } } - \frac { 1 } { \lambda _ { 1 } \lambda _ { 2 } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } } & { 0 } \\ { 0 } & { 0 } & { 0 } \end{array} \right] .\tag{A.24}
$$

## A.2.2. Simple shear

In a simple shear test, we shear the top and bottom surfaces of the specimen relative to each other by the angle $\vartheta = \tan ( \gamma )$ , while maintaining their initial distance in the $\mathbf { { \cal E } } _ { 2 }$ -direction, Figure A.14c. Here, γ denotes the shear angle. We obtain

$$
\mathbf { F } = \left[ \begin{array} { l l l } { 1 } & { \gamma } & { 0 } \\ { 0 } & { 1 } & { 0 } \\ { 0 } & { 0 } & { 1 } \end{array} \right] , \qquad \lambda _ { 1 , 2 } = \frac { \sqrt { 4 + \gamma ^ { 2 } } \pm \gamma } { 2 } , \quad \lambda _ { 3 } = 1 , \qquad I _ { 1 } = I _ { 2 } = 3 + \gamma ^ { 2 } , \quad I _ { 3 } = 1 .\tag{A.25}
$$

Depending on the employed functional basis for the strain energy function, we arrive at the following expressions for the first Piola–Kirchhoff stress tensor.

Principal invariant-based strain energy function. Inserting the deformation gradient and first principal invariant of a simple shear deformation from (A.25), along with the incompressibility condition, $\lambda _ { 3 } = ( \lambda _ { 1 } \lambda _ { 2 } ) ^ { - 1 } =$ 1, into (A.3) allows us to determine the hydrostatic pressure p from the plane stress assumption, $\mathrm { P _ { 3 3 } } = 0 \mathrm { : }$ :

$$
p = 2 \bigg [ \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } ( \gamma ^ { 2 } + 2 ) \bigg ] .\tag{A.26}
$$

Substituting p back into (A.3) results in

$$
\begin{array} { r } { \mathbf { P } = \left[ \begin{array} { c c c } { - 2 \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \gamma ^ { 2 } } & { 2 \gamma \left( \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \right) } & { 0 } \\ { 2 \gamma \left( \frac { \partial \hat { \Psi } } { \partial I _ { 1 } } + \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } ( \gamma ^ { 2 } + 1 ) \right) } & { - 2 \frac { \partial \hat { \Psi } } { \partial I _ { 2 } } \gamma ^ { 2 } } & { 0 } \\ { 0 } & { 0 } & { 0 } \end{array} \right] . } \end{array}\tag{A.27}
$$

Modified invariant-based strain energy function. Substituting the differentiation relations (A.4) into (A.27) gives:

$$
\mathbf { P } = \left[ \begin{array} { c c c } { - 2 \frac { 1 } { 9 { { u } _ { 2 } } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 2 } } } \gamma ^ { 2 } } & { 2 \gamma \left( \frac { 1 } { 6 { { u } _ { 1 } } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 1 } } } + \frac { 1 } { 9 { { u } _ { 2 } } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 2 } } } \right) } & { 0 } \\ { 2 \gamma \left( \frac { 1 } { 6 { { t } _ { 1 } } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 1 } } } + \frac { 1 } { 9 { { u } _ { 2 } } ^ { 2 } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 2 } } } ( \gamma ^ { 2 } + 1 ) \right) } & { - 2 \frac { 1 } { 9 { { u } _ { 2 } ^ { 2 } } } \frac { \partial \hat { \Psi } } { \partial { { u } _ { 2 } } } \gamma ^ { 2 } } & { 0 } \\ { 0 } & { 0 } & { 0 } \end{array} \right] .\tag{A.28}
$$

Principal stretch-based strain energy function. In a simple shear test, the principal directions $N _ { \alpha }$ and $\mathbf { \Omega } _ { \mathbf { \Omega } ^ { n _ { \alpha } } }$ do not align with the basis vectors $E _ { \alpha } ,$ except in the out-of-plane direction. The principal directions in the reference configuration $N _ { \alpha }$ are obtained by solving the eigenvector problem of C:

$$
\begin{array} { r } { N _ { 1 } = \left[ \frac { 1 } { \sqrt { \lambda _ { 1 } ^ { 2 } + 1 } } , \quad \frac { \lambda _ { 1 } } { \sqrt { \lambda _ { 1 } ^ { 2 } + 1 } } , \quad 0 \right] ^ { \mathrm { T } } , \qquad N _ { 2 } = \left[ \frac { 1 } { \sqrt { \lambda _ { 2 } ^ { 2 } + 1 } } , \quad - \frac { \lambda _ { 2 } } { \sqrt { \lambda _ { 2 } ^ { 2 } + 1 } } , \quad 0 \right] ^ { \mathrm { T } } , \qquad N _ { 3 } = \left[ 0 , 0 , 1 \right] ^ { \mathrm { T } } . } \end{array}\tag{A.29}
$$

Utilizing $\mathrm { ( A . 7 ) _ { 2 } }$ , we can calculate the principal directions in the current configuration $\mathbf { \Omega } _ { \mathbf { \Omega } ^ { n _ { \alpha } } }$

$$
\begin{array} { r } { n _ { 1 } = \left[ \frac { \gamma \lambda _ { 1 } + 1 } { \lambda _ { 1 } \sqrt { \lambda _ { 1 } ^ { 2 } + 1 } } , \frac { 1 } { \sqrt { \lambda _ { 1 } ^ { 2 } + 1 } } , 0 \right] ^ { \mathrm { T } } , n _ { 2 } = \left[ \frac { - \gamma \lambda _ { 2 } + 1 } { \lambda _ { 2 } \sqrt { \lambda _ { 2 } ^ { 2 } + 1 } } , - \frac { 1 } { \sqrt { \lambda _ { 2 } ^ { 2 } + 1 } } , 0 \right] ^ { \mathrm { T } } , n _ { 3 } = \left[ 0 , 0 , 1 \right] ^ { \mathrm { T } } . } \end{array}\tag{A.30}
$$

Inserting the principal directions $N _ { \alpha }$ and $\mathbf { \Omega } _ { \mathbf { \Omega } ^ { n _ { \alpha } } }$ into (A.9), and applying the plane stress assumption, $\mathrm { P _ { 3 3 } = 0 }$ enables us to determine the hydrostatic pressure:

$$
p = \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } .\tag{A.31}
$$

Substituting p along with $N _ { \alpha }$ and $\mathbf { \Omega } _ { \mathbf { \Omega } ^ { n _ { \alpha } } }$ back into (A.8), and observing that $1 + \gamma \lambda _ { 1 } = \lambda _ { 1 } ^ { 2 }$ and $1 - \gamma \lambda _ { 2 } = \lambda _ { 2 } ^ { 2 }$ , leads to:

$$
\mathbf { P } = \left[ \begin{array} { c c c c } { \frac { 1 } { \lambda _ { 1 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 1 } } + \frac { 1 } { \lambda _ { 2 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 2 } } - \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } } & { \frac { \lambda _ { 1 } ^ { 2 } } { \lambda _ { 1 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 1 } } - \frac { \lambda _ { 2 } ^ { 2 } } { \lambda _ { 2 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 2 } } } & { 0 } \\ { \frac { 1 } { \lambda _ { 1 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 1 } } - \frac { 1 } { \lambda _ { 2 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 2 } } + \gamma \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } } & { \frac { \lambda _ { 1 } } { \lambda _ { 1 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 1 } } + \frac { \lambda _ { 2 } } { \lambda _ { 2 } ^ { 2 } + 1 } \frac { \partial \hat { \Psi } } { \partial \lambda _ { 2 } } - \frac { \partial \hat { \Psi } } { \partial \lambda _ { 3 } } } & { 0 } \\ { 0 } & { 0 } & { 0 } & { 0 } \end{array} \right] .\tag{A.32}
$$

## B. Internal architecture of a principal stretch-based CKAN

Figure B.1 schematically shows the internal architecture of a principal stretch-based CKAN. To preserve the symmetry of the strain energy function $\Psi ^ { \mathrm { K A N } }$ , parameter sharing is employed.

## C. Normalization terms for a stress-free reference configuration

As outlined in Section 3.2, the stress $\mathbf { S } ^ { \mathrm { K A N } }$ associated with $\Psi ^ { \mathrm { K A N } }$ does not in general vanish in the undeformed reference configuration. Here, we provide the specific stress normalization terms $\Psi ^ { \sigma }$ and the corresponding stress tensors $\mathbf { S } ^ { \sigma }$ to offset $\mathbf { S } ^ { \mathrm { K A N } }$ in the reference configuration for each CKAN formulation considered in this work. $\mathrm { B y }$ construction, $\Psi ^ { \sigma }$ vanishes in the undeformed reference configuration.

## C.1. Principal invariant-based strain energy function

In view of (A.2), the second Piola–Kirchhoff stress is

$$
\mathbf { S } ^ { \mathbf { K A N } } = 2 \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial \mathbf { C } } = 2 \left[ \left( \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 1 } } + I _ { 1 } \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 2 } } \right) \mathbf { I } - \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 2 } } \mathbf { C } + I _ { 3 } \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 3 } } \mathbf { C } ^ { - 1 } \right] ,\tag{C.1}
$$

and becomes in the undeformed reference configuration $\mathbf { C } = \mathbf { I } , I _ { 1 } = I _ { 2 } = 3 , I _ { 3 } = 1$

$$
\mathbf { S } ^ { \mathrm { K A N } } | _ { \mathbf { C } = \mathbf { I } } = 2 \left[ \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 1 } } + 2 \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 2 } } + \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 3 } } \right] \bigg | _ { \mathbf { C } = \mathbf { I } } \mathbf { I } .\tag{C.2}
$$

To offset this generally non-zero stress, we introduce the stress normalization term

$$
\Psi ^ { \sigma } ( J , \pmb { f } ) : = - \Xi ( \pmb { f } ) ( J - 1 )\tag{C.3}
$$

![](images/d54476eedc06577472af34da450c5da5e0e3e6338853dac5d0c05c57a147ed9f.jpg)  
Figure B.1: Internal architecture of a principal stretch-based Constitutive Kolmogorov–Arnold Network (CKAN): Following the ansatz of separable functions from (12) and (13), the $\lambda _ { \alpha }$ and the $\nu _ { \alpha }$ are processed by distinct KANs, denoted as ${ \mathsf { K A N } } _ { \omega _ { 1 } }$ and ${ \mathsf { K A N } } _ { \omega _ { - 1 } } .$ However, to ensure material symmetry (isotropy), all the three $\lambda _ { \alpha }$ have to pass through the same mapping ${ \mathsf { K A N } } _ { \omega _ { 1 } }$ and all the three $\nu _ { \alpha }$ through the same mapping ${ \mathsf { K A N } } _ { \omega _ { 1 } }$ This is implemented through KANs with shared parameters. For clarity, the feature vector $f$ is not shown, but it would be processed by each KAN, namely $\mathsf { K A N } _ { \omega _ { 1 } }$ , KANω−1, and ${ \mathsf { K A N } } _ { \Omega }$

where

$$
\Xi ( \pmb { f } ) : = 2 \left. \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 1 } } + 2 \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 2 } } + \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 3 } } \right. \bigg \rvert _ { \mathbf { C } = \mathbf { I } } ,\tag{C.4}
$$

is determined by the derivatives of $\Psi ^ { \mathrm { K A N } }$ with respect to the principal invariants, evaluated in the undeformed reference configuration. However, during training, Ξ continuously adapts as $\Psi ^ { \mathrm { K A N } }$ evolves with each update of the trainable spline parameters and is not computed in a post-processing step. Evaluating the corresponding stress contribution

$$
\mathbf { S } ^ { \sigma } = - \Xi { J } \mathbf { C } ^ { - 1 } .\tag{C.5}
$$

for $\mathbf { C } = \mathbf { I }$ confirms that $\mathbf { S } ^ { \sigma }$ indeed corrects (C.2), ensuring a stress-free reference configuration. For an isotropic incompressible material, the

## C.2. Modified invariant-based strain energy function

Following the same reasoning, the stress normalization term for the modified invariant-based formulation is defined as

$$
\Psi ^ { \sigma } ( J , \pmb { f } ) : = - \Xi ( \pmb { f } ) ( J - 1 ) ,\tag{C.6}
$$

where

$$
\Xi ( { \pmb f } ) : = 2 \left[ \frac { 1 } { 6 } \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial \iota _ { 1 } } + \frac { 2 } { 9 } \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial \iota _ { 2 } } + \frac { \partial \Psi ^ { \mathrm { K A N } } } { \partial I _ { 3 } } \right] \bigg | _ { { \bf C } = { \bf I } }\tag{C.7}
$$

The corresponding stress contribution, ensuring a stress-free reference configuration, is given by

$$
\mathbf { S } ^ { \sigma } = - \Xi \cal { J } \mathbf { C } ^ { - 1 } .\tag{C.8}
$$

## C.3. Principal stretch-based strain energy function

In view of (A.14), the second Piola–Kirchhoff stress tensor is

$$
\mathbf { S } ^ { \mathrm { K A N } } = \sum _ { \alpha = 1 } ^ { 3 } \left[ \frac { 1 } { \lambda _ { \alpha } } \frac { \partial \omega _ { 1 } ^ { \mathrm { K A N } } } { \partial \lambda _ { \alpha } } + \frac { 1 } { \lambda _ { \alpha } ^ { 2 } } \sum _ { \beta = 1 } ^ { 3 } \nu _ { \beta } \frac { \partial \omega _ { - 1 } ^ { \mathrm { K A N } } } { \partial \nu _ { \beta } } - \frac { \nu _ { \alpha } } { \lambda _ { \alpha } ^ { 2 } } \frac { \partial \omega _ { - 1 } ^ { \mathrm { K A N } } } { \partial \nu _ { \alpha } } + \frac { \nu _ { \alpha } } { \lambda _ { \alpha } } \frac { \partial \Omega ^ { \mathrm { K A N } } } { \partial J } \right] N _ { \alpha } \otimes N _ { \alpha } .\tag{C.9}
$$

and becomes in the undeformed reference configuration $\mathbf { C } = \mathbf { I } , \lambda _ { \alpha } = \nu _ { \alpha } = J = 1$

$$
\mathbf { S } ^ { \mathrm { K A N } } \vert _ { \mathbf { C } = \mathbf { I } } = \left. \left[ \frac { \partial \omega _ { 1 } ^ { \mathrm { K A N } } } { \partial \lambda _ { \alpha } } + 2 \frac { \partial \omega _ { - 1 } ^ { \mathrm { K A N } } } { \partial \nu _ { \alpha } } + \frac { \partial \Omega ^ { \mathrm { K A N } } } { \partial J } \right] \right. _ { \mathbf { C } = \mathbf { I } } \mathbf { I } ,\tag{C.10}
$$

where we exploited that $\textstyle \sum _ { \alpha = 1 } ^ { 3 } N _ { \alpha } \otimes N _ { \alpha } = \mathbf { I }$ . Thus, we define the normalization term

$$
\Psi ^ { \sigma } ( J , \pmb { f } ) = - \Xi ( \pmb { f } ) ( J - 1 ) ,\tag{C.11}
$$

where

$$
\Xi ( \pmb { f } ) : = \left. \left[ \frac { \partial \omega _ { 1 } ^ { \mathrm { K A N } } } { \partial \lambda _ { \alpha } } + 2 \frac { \partial \omega _ { - 1 } ^ { \mathrm { K A N } } } { \partial \nu _ { \alpha } } + \frac { \partial \Omega ^ { \mathrm { K A N } } } { \partial J } \right] \right. _ { \mathbf { C } = \mathbf { I } } .\tag{C.12}
$$

The corresponding stress contribution ensuring a stress-free reference configuration is

$$
\mathbf { S } ^ { \sigma } = - \Xi \cal { J } \mathbf { C } ^ { - 1 } .\tag{C.13}
$$

## D. Implementation

The computational framework presented here builds on KAN 1.0 [33], implemented in PyTorch, and extends it with the MonoKAN architecture, which enables partial monotonicity constraints [50]. Adapting KANs for constitutive modeling of hyperelastic materials required several modifications. Key implementation aspects include designing the loss function, Appendix D.1, enforcing monotonicity constraints, Appendix D.2, and— as discussed in Sections 4.1 and 4.2—applying sparsification and pruning. While we described the general symbolification process already in Section 4.3, we discuss in Appendix D.3 caveats of the symbolification specific to the functional bases considered herein.

## D.1. Loss function

The objective of CKANs is, in a first step, to learn the spline parameters that minimize the error between the stress prediction of the CKAN P and the experimental stress data P˜ . In all numerical examples in Section 5, we consider the special biaxial load cases uniaxial tension (UT) and compression (UC), equibiaxial tension (ET), and pure shear (PS), Figure A.14b. Each load case comprises $n _ { a }$ data tuples: $\{ ( \lambda _ { 1 , i } ^ { a } , \lambda _ { 2 , i } ^ { a } , \tilde { \mathrm { P } } _ { 1 1 , i } ^ { a } ) \} _ { i = 1 } ^ { n _ { a } }$ , where a ∈ {UT, UC, ET, PS}. Additionally, nSS data pairs are obtained from simple shear (SS) tests: $\{ ( \gamma _ { i } , \tilde { P } _ { 1 2 , i } ^ { \mathrm { S S } } ) \} _ { i = 1 } ^ { n _ { \mathrm { S S } } }$ Then, the objective is to minimize the following general (data) loss function:

$$
\mathcal { L } _ { \mathrm { d a t a } } = \sum _ { a \in \{ \mathrm { U T } , \mathrm { U C } , \mathrm { E T } , \mathrm { P S } \} } \frac { 1 } { n _ { a } } \sum _ { i = 1 } ^ { n _ { a } } \left( \frac { \mathrm { P } _ { 1 1 , i } ^ { a } ( \lambda _ { 1 , i } ^ { a } , \lambda _ { 2 , i } ^ { a } ) - \tilde { \mathrm { P } } _ { 1 1 , i } ^ { a } } { \tilde { \mathrm { P } } _ { 1 1 , i } ^ { a } } \right) ^ { 2 } + \frac { 1 } { n _ { \mathrm { S S } } } \sum _ { i = 1 } ^ { n _ { \mathrm { S S } } } \left( \frac { \mathrm { P } _ { 1 2 , i } ^ { \mathrm { S S } } ( \gamma _ { i } ) - \tilde { \mathrm { P } } _ { 1 2 , i } ^ { \mathrm { S S } } } { \tilde { \mathrm { P } } _ { 1 2 , i } ^ { \mathrm { S S } } } \right) ^ { 2 } .\tag{D.1}
$$

Often, not all load cases are considered simultaneously during training, but only a subset is used, while the withheld load cases validate the model’s generalization capabilities. In addition, the loss function could be augmented with other stress components, if available. However, typically only the $\mathrm { P _ { 1 1 } }$ and $\mathrm { P _ { 1 2 } }$ components are reported for the special biaxial load cases and simple shear, respectively, and used in this work.

## D.2. Incorporating (partially) monotonic splines into KANs

To maintain a monotonic strain energy function in hyperelastic material modeling, we build on the MonoKAN framework introduced by Polo-Molina et al. [50]. This approach extends the Kolmogorov–Arnold Network (KAN) by imposing (partial) monotonicity constraints on the spline activation function, thereby enforcing that the strain energy increases with strain in physically meaningful ways. Such monotonicity mitigates numerical pathologies like stress oscillations or material instabilities, thus enhancing both robustness and extrapolation capabilities.

While the original KAN formulation [33] uses B-splines as activation, MonoKAN [50] uses cubic Hermite splines and imposes constraints on their control points to ensure monotonicity. Let $\mathbf { X } = \{ x _ { k } \} _ { k = 1 } ^ { K }$ and $\mathbf { Y } =$ $\{ y _ { k } \} _ { k = 1 } ^ { K }$ be the knots and their associated control points, respectively. For an increasing spline, we require $y _ { k } \le y _ { k + 1 }$ so that the spline value does not decrease between adjacent knots. Similarly, the derivatives at each knot, $m _ { k }$ , must satisfy $m _ { k } \geq 0$ . Where consecutive control points are equal $\left( y _ { k } = y _ { k + 1 } \right)$ , the corresponding derivative is set to zero to preserve monotonicity. The slope of the secant line between two knots is denoted $\begin{array} { r } { d _ { k } = \frac { y _ { k + 1 } - y _ { k } } { x _ { k + 1 } - x _ { k } } } \end{array}$ , and the ratios

$$
\alpha _ { k } = \frac { m _ { k } } { d _ { k } } , \quad \beta _ { k } = \frac { m _ { k + 1 } } { d _ { k } }\tag{D.2}
$$

must satisfy $\alpha _ { k } ^ { 2 } + \beta _ { k } ^ { 2 } \le 9$ to ensure monotonic segments [74]. The cubic Hermite spline for a segment is then defined as

$$
p _ { k } ( t ) = h _ { 0 0 } ( t ) y _ { k } + h _ { 1 0 } ( t ) \left( x _ { k + 1 } - x _ { k } \right) m _ { k } + h _ { 0 1 } ( t ) y _ { k + 1 } + h _ { 1 1 } ( t ) \left( x _ { k + 1 } - x _ { k } \right) m _ { k + 1 } ,\tag{D.3}
$$

where $\begin{array} { r } { t = \frac { x - x _ { k } } { x _ { k + 1 } - x _ { k } } } \end{array}$ and the Hermite basis functions $h _ { i j } ( t )$ are:

$$
\begin{array} { l } { { h _ { 0 0 } ( t ) = 2 t ^ { 3 } - 3 t ^ { 2 } + 1 , } } \\ { { { } } } \\ { { h _ { 0 1 } ( t ) = - 2 t ^ { 3 } + 3 t ^ { 2 } , } } \end{array}
$$

$$
h _ { 1 0 } ( t ) = t ^ { 3 } - 2 t ^ { 2 } + t ,
$$

$$
h _ { 1 1 } ( t ) = t ^ { 3 } - t ^ { 2 } .\tag{D.4}
$$

(D.5)

During training, the parameters Y and $\mathbf { M } = \{ m _ { k } \} _ { k = 1 } ^ { K }$ are updated at each optimization step. First, we enforce the ordering of the control points $( y _ { k } \le y _ { k + 1 }$ 1 or $y _ { k } \ge y _ { k + 1 }$ for decreasing monotonicity) by projecting invalid values. Second, we adjust $m _ { k }$ to satisfy the non-negativity or non-positivity constraint. Finally, if $\alpha _ { k } ^ { 2 } + \beta _ { k } ^ { 2 } > 9$ , we scale both $\alpha _ { k }$ and $\beta _ { k }$ by $\tau _ { k } = \bar { 3 } / ( \alpha _ { k } ^ { 2 } + \beta _ { k } ^ { 2 } ) ^ { 1 / 2 }$ By imposing monotonic behavior, the CKAN framework respects essential physical requirements of hyperelastic modeling while retaining the predictive and interpretive advantages of the KAN architecture.

## D.3. Functional basis-specific symbolification

When an input vector $\pmb { x } _ { 0 } ^ { s }$ is passed to a CKAN, information propagates from the input layer to the output layer by computing the node outputs $x _ { l , i }$ which serve as inputs to the activation functions $\phi _ { l , j , i } ,$ cf. (17). The values of $x _ { l , i } ^ { s }$ and $\phi _ { l , j , i } ( x _ { l , i } ^ { s } )$ based on the input vector $\pmb { x } _ { 0 } ^ { s }$ are stored in the corresponding layers during the final forward pass of $\pmb { x } _ { 0 } ^ { s }$ and subsequently serve as sample points for the symbolification process outlined in Section 4.3. Thus, selecting $\pmb { x } _ { 0 } ^ { s }$ wisely in the final forward pass before symbolizing the activation functions is crucial. To this end, dedicated sampling strategies are proposed for principal and modified invariant-based CKANs, as well as for principal stretch-based CKANs. For CKANs relying on a mixed functional basis, these sampling strategies are applied individually to the respective sub-networks.

Principal and modified invariant-based CKANs. If the CKAN is trained using mini-batches, where each mini-batch contains data from a single load case or a subset thereof, the symbolification process relies on only a small portion of the training data. As a result, the symbolic form and affine parameters derived from this limited sample set may be suboptimal. For CKANs that use principal invariants or modified invariants as the functional basis, a straightforward solution to this issue is to pass the entire training dataset as a full batch during the final forward pass through the CKAN, immediately before the symbolification process. This ensures that the symbolification captures a more comprehensive representation of the training data, leading to improved accuracy and robustness of the symbolic model.

Principal stretch-based CKANs. For principal stretch-based CKANs, passing the entire training set as a full batch does not solve the problem. Considering the separable strain energy function (13) and following the standard operator precedence in $\mathtt { P y }$ thon, where the two sums are evaluated from left to right, the strain energy functions $\omega _ { 1 } ( \lambda _ { \alpha } )$ and $\omega _ { - 1 } ( \nu _ { \alpha } )$ are always evaluated last with $\lambda _ { 3 }$ and $\nu _ { 3 }$ as inputs, respectively. For example, in a uniaxial tension test of an incompressible material, as shown in Figure A.14a, where the specimen is stretched in the $\scriptstyle { E _ { 1 } }$ -direction by $\lambda _ { 1 } \geq 1$ , the lateral contractions are $0 < \lambda _ { 3 } , \lambda _ { 2 } \leq 1$ Performing symbolic regression of $\hat { \omega } _ { 1 }$ using $x _ { l , i }$ and $\phi _ { l , j , i } ( x _ { l , i } )$ obtained by evaluating the spline activation with $\lambda _ { 3 } \leq 1$ is unlikely to yield accurate results if the symbolic forms are later evaluated with $\lambda _ { 1 } \geq 1$ To ensure that the symbolification accounts for all $\lambda _ { \alpha }$ and $\nu _ { \alpha }$ present in the training data, we stack all these values and pass them as a full batch to $\omega _ { 1 }$ and $\omega _ { - 1 }$ , respectively. Alternatively, one could identify the minimum and maximum values, $\lambda _ { \operatorname* { m i n } } = \operatorname* { m i n } \{ \lambda _ { \alpha , i } ^ { a } \}$ and $\lambda _ { \operatorname* { m a x } } = \operatorname* { m a x } \{ \lambda _ { \alpha , i } ^ { a } \}$ , from the training dataset and use torch.linspace to generate a sequence from $\lambda _ { \mathrm { m i n } }$ to $\lambda _ { \mathrm { m a x } }$ with $n _ { s }$ points. This sequence is then passed to $\omega _ { 1 }$ before symbolification. This approach allows flexibility in choosing the number of sampling points $n _ { s } .$ , independent of the actual training data size, which can be advantageous if the derivatives $\phi _ { l , j , i } ^ { \prime s }$ in (31) are numerically computed, for instance, using finite differences. The same procedure applies to the area stretches $\nu _ { \alpha }$ and the strain energy function $\omega _ { - 1 }$

After symbolifying an activation function, only its affine parameters remain trainable during subsequent training. However, this can lead to violations of constraints—such as monotonicity—that were imposed on the spline activation function and initially inherited by its symbolic counterpart through constraints on the affine parameters. To address this issue, we adopted a pragmatic approach by fixing the affine parameters after symbolification.2 Symbolifying one activation function at a time and continuing training can often be beneficial, particularly if the affine parameters are fixed post-symbolification. This strategy allows the remaining splines to adjust to the previously symbolized activation function. Once all activation functions in the network are symbolified, all affine parameters can be optimized simultaneously in a final step. For this final step, optimizers such as BFGS-B are particularly useful, as they can enforce constraints directly on the affine parameters. This ensures that any constraints imposed on the strain energy function—such as monotonicity—are satisfied. Incorporating this final optimization step substantially improved the model’s overall performance in all considered numerical examples in Section 5.

## E. Treloar’s and Kawabata’s experiments

![](images/49e8e38f5b13611ad12862daac5dc2759747b756f78ff5d85688806bf0b98502.jpg)  
(a) Fitting performance on Treloar’s data.

![](images/096e3dd577ee77cae22f24d3722956813d950e347ed16744aeeb8741e9aa745d.jpg)

![](images/09b83013e5dc671b43999793b31180ac3874eda7f34657822282bdcf6ad62c0b.jpg)

![](images/634abfcf37449fafea5dac8638440ea3594bb83666e132b2dfe49507bfddaa54.jpg)  
(b) Principal stretch-based CKAN architecture.  
(c) $P _ { 1 1 }$ generalization: small stretch regime of Kawabata’s data.

Principal stretch-based  
![](images/5a07e9ab9479cdf871af2d2285402b81f2aeb6658c796eec9f0ff209809828b2.jpg)

![](images/fea2cd76827babd377abb78b65cba5f2894bb239c0468a42c593797e2cc40f15.jpg)  
(e) $P _ { 2 2 }$ generalization: small stretch regime of Kawabata’s data.

(d) $P _ { 1 1 }$ generalization: large stretch regime of Kawabata’s data.  
Principal stretch-based  
![](images/d37de75f8880b6e7e9b0b2326ea1b0cee7c1d2d213ed3c3042a54f9b3c8af501.jpg)  
(f) $P _ { 2 2 }$ generalization: large stretch regime of Kawabata’s data.

Figure E.1: Principal stretch-based CKAN for rubber. (a) Fitting performance on Treloar’s data [51]. (b) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network. (c)–(f) Predictions on the biaxial dataset by Kawabata et al. [52] using the CKAN trained on Treloar’s data only. The solid lines represent the model response. The dots represent the experimental data.

Modified invariant-based  
![](images/f3a8924eb3bf434f127633ad6a361387642d0810263468d98f544eba7b74fa9e.jpg)  
(a) Fitting performance on Treloar’s data.

![](images/ea4162d38252d4cf0b9167071ad81c272d62f86145d34d50f24aecb23b0b43b9.jpg)

![](images/88da2389a6b265ca6642cf2cf2972f02a8c9ee221e64660913841cf791556fc8.jpg)  
(b) Modified invariant-based CKAN architecture.  
(c) $P _ { 1 1 }$ generalization: small stretch regime of Kawabata’s data.

Modified invariant-based  
![](images/c6c0d4fb9281d0bd20e6b7e52579ca10c41eb46869dc64fcdaa71490c69cd5fd.jpg)

![](images/f3f05bc892ae8b73a86a62ffb423bcf893bdcda199b10dba09e98b83284ac587.jpg)  
(e) $P _ { 2 2 }$ generalization: small stretch regime of Kawabata’s data.

(d) $P _ { 1 1 }$ generalization: large stretch regime of Kawabata’s data.  
![](images/05f3409672d46ab7ce1c734c6b4f93daa3e87ff8debee1fafc21373ac82f98ed.jpg)  
(f) $P _ { 2 2 }$ generalization: large stretch regime of Kawabata’s data.

Figure E.2: Modified invariant-based CKAN for rubber. (a) Fitting performance on Treloar’s data [51]. (b) Architecture of the CKAN after training; unconnected nodes indicate pruned activation functions of the network. (c)–(f) Predictions on the biaxial dataset by Kawabata et al. [52] using the CKAN trained on Treloar’s data only. The solid lines represent the model response. The dots represent the experimental data.

![](images/e8dd11e4bf0a5b0201fd338c96647307556fdf8133bdbc9b9b8f9da917fc55c9.jpg)  
(a) Fitting performance on Treloar’s data.

![](images/4d08ee1be36cca820a9b7fc2972e501d855e4389abed80e908b5c7bcd894f9e3.jpg)

![](images/635c2bdb7c05d84654b82adb0510a86c2139f203df5b7aab92cb92a324a9db9c.jpg)  
(b) Principal invariant-based CKAN architecture.  
(c) $P _ { 1 1 }$ generalization: small stretch regime of Kawabata’s data.

Princiapl invariant-based  
![](images/66245d2e2a345b825358094957c2b220e72beb9c16e6f12a1062e870abc0f2af.jpg)

![](images/ce81d115534b10dee9df8e765ae58bd4cfab8f8f9b8d602e3fa3e864750ccd34.jpg)  
(e) $P _ { 2 2 }$ generalization: small stretch regime of Kawabata’s data.

(d) $P _ { 1 1 }$ generalization: large stretch regime of Kawabata’s data.  
![](images/dfb2832ec359a6eee7746982e22f494d5e9468a859989597c3c02b0ce130817e.jpg)  
(f) $P _ { 2 2 }$ generalization: large stretch regime of Kawabata’s data.

Figure E.3: Principal invariant-based CKAN for rubber. (a) Fitting performance on Treloar’s data [51]. (b) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network. (c)–(f) Predictions on the biaxial dataset by Kawabata et al. [52] using the CKAN trained on Treloar’s data only. The solid lines represent the model response. The dots represent the experimental data.

## F. Human brain tissue

## F.1. One-term principal stretch-based CKAN

![](images/67ef45a1c80b3a3b512ab6de064e0c4c74c7f5e813e84f676cd3aa391096cb8f.jpg)

![](images/5a90cc57a7a5ed5f3aa7ed56f1138ed761920a8a03f531797be42557627c57de.jpg)

![](images/5397d13229102a192ebff13b337fc465759de43dc822f73fb47b1ce03feb55e5.jpg)  
(a) Fitting results; the solid lines represent the model response, the dots represent the experimental data.

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2 = $\begin{array} { r } { \hat { \Psi } ^ { \mathrm { K A N } } = \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) + \sum _ { \alpha = 1 } ^ { 3 } \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ^ { - 1 } ) } \end{array}$ $\hat { \omega } _ { 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ) = 0 , \quad \hat { \omega } _ { - 1 } ^ { \mathrm { K A N } } ( \lambda _ { \alpha } ^ { - 1 } ) = a ( \lambda _ { \alpha } ^ { - 1 } + b ) ^ { 1 8 }$
- c3 = col3

- row 1: c1 = Material parameters ; c2 = a [MPa] b [-] ; c3 = ![](images/e4af60f795d5871d1062b55f27f2d07dc5aa4040665eb0d31b1a7d07de31ed03.jpg)
- row 2: c1 = Material parameters ; c2 = 0.01872 -0.04393 ; c3 = ![](images/e4af60f795d5871d1062b55f27f2d07dc5aa4040665eb0d31b1a7d07de31ed03.jpg)


(b) Discovered strain energy function and material parameters.

Figure F.1: Results of the one-term principal stretch-based CKAN. (a) simultaneously fitted to uniaxial tension, compression, and simple shear data of human brain (cortex) tissue data reported in [59]. (b) Resulting strain energy functions and material parameters. (c) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network.

## F.2. Principal invariant-based CKAN

![](images/dcdddb0d38bdd37c0373ca1bdbb0bb66bf8dcc7dbb98a59dfc9edf033111a497.jpg)

![](images/ab7560efb8deb929e9d2de5f36b9becb28d2bd060d603823752bd88e4307cc10.jpg)

![](images/df1ee1aeb9facd428d093873ffb4b5be707755e9edcc5b37640f0e1815b48d9d.jpg)  
(a) Fitting results; the solid lines represent the model response, the dots represent the experimental data.

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2-c3 = $\hat { \Psi } ^ { \mathrm { K A N } } ( I _ { 2 } ) = a ( b I _ { 2 } - 1 ) ^ { 2 4 }$

- row 1: c1 = Material parameters ; c2 = $a \ [ \mathrm { M P a } ]$ ; c3 = b [-]
- row 2: c1 = Material parameters ; c2 = $4 . 2 6 0 7 7 \cdot 1 0 ^ { 8 }$ ; c3 = 0.45586


(b) Discovered strain energy function and material parameters.

![](images/b3af64d14040dc2ed21e42831d596e1f4673287a9465ab2c5748e8f075c3c340.jpg)  
(c) CKAN architecture.  
Figure F.2: Results of the principal invariant-based CKAN. (a) simultaneously fitted to uniaxial tension, compression, and simple shear data of human brain (cortex) tissue data reported in [59]. (b) Resulting strain energy functions and material parameters. (c) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network.

## F.3. Modified invariant-based CKAN

![](images/478219938830e95ca32fa25fa45fd6e6dc30a5bb410100d04727353a2b992e94.jpg)

Modified invariant-based  
![](images/5b726c110329a8f079d075919508393e0a50b3d55e8bf7f1f510764be88c2279.jpg)

![](images/0e336b98eef337b517d648a1206c59a354cd04ebfa7a9d2086eed1136de171e5.jpg)  
(a) Fitting results; the solid lines represent the model response, the dots represent the experimental data.

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1 = Strain energy function
- c2 = $\hat { \Psi } ^ { \mathrm { K A N } } ( \iota _ { 2 } ) = a ( \iota _ { 2 } + b ) ^ { 2 3 }$

- row 1: c1 = Material parameters ; c2 = a [MPa] b [-]
- row 2: c1 = Material parameters ; c2 = $7 . 2 7 5 2 3 \cdot 1 0 ^ { 2 2 }$ $- 0 . 9 1 5 4 0 1 2 8$


(b) Discovered strain energy function and material parameters.

![](images/4a34fea156f944e96320e35c78a4af86d38e6f37a4afacfb450160fac6e56020.jpg)

Figure F.3: Results of the modified invariant-based CKAN. (a) simultaneously fitted to uniaxial tension, compression, and simple shear data of human brain (cortex) tissue data reported in [59]. (b) Resulting strain energy functions and material parameters. (c) Architecture of the final CKAN after training; unconnected nodes indicate pruned activation functions of the network.

## References

[1] Leslie R. G. Treloar. The Elasticity of a Network of Long-Chain Molecules. II. Rubber Chemistry and Technology, 17(2):296–302, 1944.

[2] Ronald S. Rivlin and D. W. Saunders. Large elastic deformations of isotropic materials VII. Experiments on the deformation of rubber. Philosophical Transactions of the Royal Society of London. Series A, Mathematical and Physical Sciences, 243(865):251–288, 1951.

[3] Ray W. Ogden. Large deformation isotropic elasticity – on the correlation of theory and experiment for incompressible rubberlike solids. Proceedings of the Royal Society of London. A. Mathematical and Physical Sciences, 326(1567):565–584, 1972.

[4] Yuan-Cheng Fung. Biomechanics - Mechanical Properties of Living Tissues. Springer New York, New York, NY, 1981.

[5] Gerhard A. Holzapfel, T. Christian Gasser, and Ray W. Ogden. A new constitutive framework for arterial wall mechanics and a comparative study of material models. Journal of Elasticity, 61(1-3):1–48, 2000.

[6] Alexander E. Ehret and Mikhail Itskov. A polyconvex hyperelastic model for fiber-reinforced materials in application to soft tissues. Journal of Materials Science, 42(21):8853–8863, 2007.

[7] Trenton Kirchdoerfer and Michael Ortiz. Data-driven computational mechanics. Computer Methods in Applied Mechanics and Engineering, 304:81–101, 2016.

[8] Pietro Carrara, Laura De Lorenzis, Laurent Stainier, and Michael Ortiz. Data-driven fracture mechanics. Computer Methods in Applied Mechanics and Engineering, 372, 2020.

[9] Jamshid Ghaboussi, James H. Garrett, and Xiping Wu. Knowledge-Based Modeling of Material Behavior with Neural Networks. Journal of Engineering Mechanics, 117(1):132–153, 1991.

[10] Youssef. M.A. Hashash, Sungmoon Jung, and Jamshid Ghaboussi. Numerical implementation of a neural network based material model in finite element analysis. International Journal for Numerical Methods in Engineering, 59(7):989–1005, 2004.

[11] Theodore Sussman and Klaus J. Bathe. A model of incompressible isotropic hyperelastic material behavior using spline interpolations of tension-compression test data. Communications in Numerical Methods in Engineering, 25(1):53–63, 2009.

[12] Marcos Latorre and Francisco Javier Montáns. Extension of the Sussman-Bathe spline-based hyperelastic model to incompressible transversely isotropic materials. Computers and Structures, 122:13–26, 2013.

[13] Marcos Latorre and Francisco Javier Montáns. What-You-Prescribe-Is-What-You-Get orthotropic hyperelasticity. Computational Mechanics, 53(6):1279–1298, 2014.

[14] José Crespo, Marcos Latorre, and Francisco Javier Montáns. WYPIWYG hyperelasticity for isotropic, compressible materials. Computational Mechanics, 59(1):73–92, 2017.

[15] Hüsnü Dal, Funda Aksu Denli, Alp Kağan Açan, and Michael Kaliske. Data-driven hyperelasticity, Part I: A canonical isotropic formulation for rubberlike materials. Journal of the Mechanics and Physics of Solids, 179:105381, 2023.

[16] Simon Wiesheier, Miguel Angel Moreno-Mateos, and Paul Steinmann. Versatile data-adaptive hyperelastic energy functions for soft materials. Computer Methods in Applied Mechanics and Engineering, 430:117208, 2024.

[17] Carey B. Goldberg et al. To do no harm—and the most good—with AI in health care. Nature Medicine, 30(3):623–627, 2024.

[18] Jan N. Fuhg, Govinda Anantha Padmanabha, Nikolaos Bouklas, Bahador Bahmani, WaiChing Sun, Nikolaos N. Vlassis, Moritz Flaschel, Pietro Carrara, and Laura De Lorenzis. A review on data-driven constitutive laws for solids. Archives of Computational Methods in Engineering, pages 1–43, 2024.

[19] Lennart Linden, Dominik K. Klein, Karl A. Kalina, Jörg Brummund, Oliver Weeger, and Markus Kästner. Neural networks meet hyperelasticity: A guide to enforcing physics. Journal of the Mechanics and Physics of Solids, 179:105363, 2023.

[20] Vahidullah Taç, Manuel K. Rausch, Francisco Sahli Costabal, and Adrian Buganza Tepole. Data-driven anisotropic finite viscoelasticity using neural ordinary differential equations. Computer methods in applied mechanics and engineering, 411:116046, 2023.

[21] Faisal As’ ad, Philip Avery, and Charbel Farhat. A mechanics-informed artificial neural network approach in data-driven constitutive modeling. International Journal for Numerical Methods in Engineering, 123(12):2738–2759, 2022.

[22] Kevin Linka, Markus Hillgärtner, Kian P. Abdolazizi, Roland C. Aydin, Mikhail Itskov, and Christian J. Cyron. Constitutive artificial neural networks: A fast and general approach to predictive data-driven constitutive modeling by deep learning. Journal of Computational Physics, 429:110010, 2021.

[23] Kian P. Abdolazizi, Kevin Linka, and Christian J. Cyron. Viscoelastic constitutive artificial neural networks (vCANNs) – A framework for data-driven anisotropic nonlinear finite viscoelasticity. Journal of Computational Physics, 499:112704, 2023.

[24] Kevin Linka, Cristina Cavinato, Jay D. Humphrey, and Christian J. Cyron. Predicting and understanding arterial elasticity from key microstructural features by bidirectional deep learning. Acta Biomaterialia, 147:63–72, 2022.

[25] Moritz Flaschel, Siddhant Kumar, and Laura De Lorenzis. Unsupervised discovery of interpretable hyperelastic constitutive laws. Computer Methods in Applied Mechanics and Engineering, 381:113852, 2021.

[26] Kevin Linka and Ellen Kuhl. A new family of Constitutive Artificial Neural Networks towards automated model discovery. Computer Methods in Applied Mechanics and Engineering, 403:115731, 2023.

[27] Hagen Holthusen, Lukas Lamm, Tim Brepols, Stefanie Reese, and Ellen Kuhl. Theory and implementation of inelastic constitutive artificial neural networks. Computer Methods in Applied Mechanics and Engineering, 428:117063, 2024.

[28] Skyler R. S.t Pierre, Divya Rajasekharan, Ethan C. Darwin, Kevin Linka, Marc E. Levenston, and Ellen Kuhl. Discovering the mechanics of artificial and real meat. Computer Methods in Applied Mechanics and Engineering, 415:116236, 2023.

[29] Jeremy A. McCulloch, Skyler R. St. Pierre, Kevin Linka, and Ellen Kuhl. On sparse regression, Lpregularization, and automated model discovery. International Journal for Numerical Methods in Engineering, 125(14):e7481, 2024.

[30] Hagen Holthusen, Tim Brepols, Kevin Linka, and Ellen Kuhl. Automated model discovery for tensional homeostasis: Constitutive machine learning in growth and remodeling. Computers in Biology and Medicine, 186:109691, 2025.

[31] Yiqun Wang, Nicholas Wagner, and James M Rondinelli. Symbolic regression in materials science. MRS Communications, 9(3):793–805, 2019.

[32] Rasul Abdusalamov, Markus Hillgärtner, and Mikhail Itskov. Automatic generation of interpretable hyperelastic material models by symbolic regression. International Journal for Numerical Methods in Engineering, 124(9):2093–2104, 2023.

[33] Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljačić, Thomas Y. Hou, and Max Tegmark. KAN: Kolmogorov-Arnold Networks. arXiv preprint arXiv:2404.19756, 2024.

[34] Ziming Liu, Pingchuan Ma, Yixuan Wang, Wojciech Matusik, and Max Tegmark. KAN 2.0: Kolmogorov-Arnold Networks Meet Science. arXiv preprint arXiv:2408.10205, 2024.

[35] Gerhard A Holzapfel. Nonlinear solid mechanics: a continuum approach for engineering science. John Wiley & Sons Ltd., 2000.

[36] Elliot A. Kearsley. Note: Strain Invariants Expressed as Average Stretches. Journal of Rheology, 33(5):757– 760, 1989.

[37] Ellen M. Arruda and Mary C. Boyce. A three-dimensional constitutive model for the large stretch behavior of rubber elastic materials. Journal of the Mechanics and Physics of Solids, 41(2):389–412, 1993.

[38] Clifford Truesdell. The Elements of Continuum Mechanics. Springer Berlin Heidelberg, Berlin, Heidelberg, 1984.

[39] Ray W. Ogden. Nonlinear Elastic Deformations. Dover Publications, 1997.

[40] Hongyi Xu, Funshing Sin, Yufeng Zhu, and Jernej Barbič. Nonlinear material design using principal stretches. ACM Transactions on Graphics, 34(4):1–11, 2015.

[41] Kirk C. Valanis and Robert F. Landel. The Strain-Energy Function of a Hyperelastic Material in Terms of the Extension Ratios. Journal of Applied Physics, 38(7):2997–3002, 1967.

[42] Gert Heinrich and Michael Kaliske. Theoretical and numerical formulation of a molecular based constitutive tube-model of rubber elasticity. Computational and Theoretical Polymer Science, 7(3-4):227–241, 1997.

[43] Mohd H.B.M. Shariff. Strain energy function for filled and unfilled rubberlike material. Rubber Chemistry and Technology, 73(1):1–18, 2000.

[44] Mario M. Attard and Giles W. Hunt. Hyperelastic constitutive modeling under finite strain. International Journal of Solids and Structures, 41(18-19):5327–5350, 2004.

[45] Alexander E. Ehret and Alberto Stracuzzi. Variations on Ogden’s model: Close and distant relatives. Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 380(2234), 2022.

[46] Michael Kaliske and Gert Heinrich. An extended tube-model for rubber elasticity: Statistical-mechanical theory and finite element implementation. Rubber Chemistry and Technology, 72(4):602–632, 1999.

[47] Yuhai Xiang, Danming Zhong, Peng Wang, Guoyong Mao, Honghui Yu, and Shaoxing Qu. A general constitutive model of soft elastomers. Journal of the Mechanics and Physics of Solids, 117:110–122, 2018.

[48] Jacob D. Davidson and N. C. Goulbourne. A nonaffine network model for elastomers undergoing finite deformations. Journal of the Mechanics and Physics of Solids, 61(8):1784–1797, 2013.

[49] Mikhail Itskov. Tensor Algebra and Tensor Analysis for Engineers. Mathematical Engineering. Springer Cham, 2015.

[50] Alejandro Polo-Molina, David Alfaya, and Jose Portela. MonoKAN: Certified Monotonic Kolmogorov-Arnold Network. arXiv preprint arXiv:2409.11078, 2024.

[51] Leslie R.G. Treloar. Stress-strain data for vulcanised rubber under various types of deformation. Transactions of the Faraday Society, 40:59–70, 1944.

[52] Sueo Kawabata, Masatoshi Matsuda, K. Tei, and Hiromichi Kawai. Experimental Survey of the Strain Energy Density Function of Isoprene Rubber Vulcanizate. Macromolecules, 14(1):154–162, jan 1981.

[53] Silvia Budday, Gerhard Sommer, Johannes Haybaeck, Paul Steinmann, Gerhard A. Holzapfel, and Ellen Kuhl. Rheological characterization of human brain tissue. Acta Biomaterialia, 60:315–329, 2017.

[54] Zisheng Liao, Mokarram Hossain, and Xiaohu Yao. Ecoflex polymer of different Shore hardnesses: Experimental investigations and constitutive modelling. Mechanics of Materials, 144:103366, 2020.

[55] Paul Steinmann, Mokarram Hossain, and Gunnar Possart. Hyperelastic models for rubber-like materials: Consistent tangent operators and suitability for Treloar’s data. Archive of Applied Mechanics, 82(9):1183– 1217, 2012.

[56] Gilles Marckmann and Erwan Verron. Comparison of hyperelastic models for rubber-like materials. Rubber Chemistry and Technology, 79(5):835–858, 2006.

[57] Víctor J. Amores, José M. Benítez, and Francisco J. Montáns. Data-driven, structure-based hyperelastic manifolds: A macro-micro-macro approach to reverse-engineer the chain behavior and perform efficient simulations of polymers. Computers and Structures, 231:106209, 2020.

[58] Vu Ngoc Khiêm and Mikhail Itskov. Analytical network-averaging of the tube model: Rubber elasticity. Journal of the Mechanics and Physics of Solids, 95:254–269, 2016.

[59] Silvia Budday, Gerhard Sommer, Christoph Birkl, Christian Langkammer, Johannes Haybaeck, J. Kohnert, Melanie Bauer, Friedrich P. Paulsen, Paul Steinmann, Ellen Kuhl, and Gerhard A. Holzapfel. Mechanical characterization of human brain tissue. Acta Biomaterialia, 48:319–340, 2017.

[60] L. Angela Mihai, Silvia Budday, Gerhard A. Holzapfel, Ellen Kuhl, and Alain Goriely. A family of hyperelastic models for human brain tissue. Journal of the Mechanics and Physics of Solids, 106:60–79, 2017.

[61] Afshin Anssari-Benam, Michel Destrade, and Giuseppe Saccomandi. Modelling brain tissue elasticity with the Ogden model and an alternative family of constitutive models. Philosophical transactions. Series A, Mathematical, physical, and engineering sciences, 380(2234):20210325, 2022.

[62] Ellen Kuhl and Alain Goriely. I too I2: A new class of hyperelastic isotropic incompressible models based solely on the second invariant. Journal of the Mechanics and Physics of Solids, 188:105670, 2024.

[63] Laura Bernardi, Raoul. Hopf, Daniela Sibilio, Aldo Ferrari, Alexander E. Ehret, and Eduardo Mazza. On the cyclic deformation behavior, fracture properties and cytotoxicity of silicone-based elastomers for biomedical applications. Polymer Testing, 60:117–123, 2017.

[64] Jennifer C. Case, Edward L. White, and Rebecca K. Kramer. Soft material characterization for robotic applications. Soft Robotics, 2(2):80–87, 2015.

[65] Yuting Jiang, Yang Wang, Yogendra Kumar Mishra, Rainer Adelung, and Ya Yang. Stretchable CNTs-Ecoflex Composite as Variable-Transmittance Skin for Ultrasensitive Strain Sensing. Advanced Materials Technologies, 3(12):1800248, 2018.

[66] Leonard Mullins and N. R. Tobin. Stress softening in rubber vulcanizates. Part I. Use of a strain amplification factor to describe the elastic behavior of filler-reinforced vulcanized rubber. Journal of Applied Polymer Science, 9(9):2993–3009, 1965.

[67] Kevin Linka, Markus Hillgärtner, and Mikhail Itskov. Fatigue of soft fibrous tissues: Multi-scale mechanics and constitutive modeling. Acta Biomaterialia, 71:398–410, 2018.

[68] Kevin Linka, Sarah R. St. Pierre, and Ellen Kuhl. Automated model discovery for human brain using Constitutive Artificial Neural Networks. Acta Biomaterialia, 160:134–151, 2023.

[69] Steven L. Brunton, Joshua L. Proctor, and J. Nathan Kutz. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. Proceedings of the national academy of sciences, 113(15):3932–3937, 2016.

[70] Steven L. Brunton and J. Nathan Kutz. Data-driven science and engineering: Machine learning, dynamical systems, and control. Cambridge University Press, 2022.

[71] Timothy Hospedales, Antreas Antoniou, Paul Micaelli, and Amos Storkey. Meta-learning in neural networks: A survey. IEEE transactions on pattern analysis and machine intelligence, 44(9):5149–5169, 2021.

[72] Karl A. Kalina, Jörg Brummund, WaiChing Sun, and Markus Kästner. Neural networks meet anisotropic hyperelasticity: A framework based on generalized structure tensors and isotropic tensor functions. Computer Methods in Applied Mechanics and Engineering, 437:117725, 2025.

[73] Marlon Franke, Dominik K. Klein, Oliver Weeger, and Peter Betsch. Advanced discretization techniques for hyperelastic physics-augmented neural networks. Computer Methods in Applied Mechanics and Engineering, 416:116333, 2023.

[74] Frederick N. Fritsch and Ralph E. Carlson. Monotone piecewise cubic interpolation. SIAM Journal on Numerical Analysis, 17(2):238–246, 1980.