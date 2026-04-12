# Principal-stretch-based constitutive neural networks autonomously discover a subclass of Ogden models for human brain tissue

Sarah R. St. Pierre, Kevin Linka, Ellen Kuhl

Department of Mechanical Engineering, Stanford University, Stanford, CA, United States

# ARTICLE INFO

Dataset link: https://github.com/LivingMatterLab/CANN

Keywords:

Constitutive artificial neural network

Constitutive modeling

Machine learning

Brain mechanics

Ogden model

# ABSTRACT

The soft tissue of the brain deforms in response to external stimuli, which can lead to traumatic brain injury. Constitutive models relate the stress in the brain to its deformation and accurate constitutive modeling is critical in finite element simulations to estimate injury risk. Traditionally, researchers first choose a constitutive model and then fit the model parameters to tension, compression, or shear experiments. In contrast, constitutive artificial neural networks enable automated model discovery without having to choose a specific model before learning the model parameters. Here we reverse engineer a constitutive artificial neural network that uses the principal stretches, raised to a wide range of exponential powers, as activation functions. Upon training, the network autonomously discovers a subclass of models with multiple Ogden terms that outperform popular constitutive models including the neo Hooke, Blatz Ko, and Mooney Rivlin models. While invariant-based networks fail to capture the pronounced tension-compression asymmetry of brain tissue, our principal-stretch-based network can simultaneously explain tension, compression, and shear data for the cortex, basal ganglia, corona radiata, and corpus callosum. Without fixing the number of terms a priori, our model self-selects the best subset of terms out of more than a million possible combinations, while simultaneously discovering the best model parameters and best experiment to train itself. Eliminating user-guided model selection has the potential to induce a paradigm shift in soft tissue modeling and democratize brain injury simulations. Our source code, data, and examples are available at https://github.com/LivingMatterLab/CANN.

# 1. Introduction

Understanding the mechanical behavior of brain tissue is essential to predict how the brain will respond when injured, during development, or how disease will progress [1]. Numerous constitutive models, which relate stress and stretch, have been developed from experimental data to best describe the behavior of soft tissues, including the brain [2]. These constitutive relations allow us to simulate how the brain will respond to various stress conditions, like traumatic brain injury, using techniques like the finite element method [3]. However, selecting the best constitutive model is not a trivial task as brain tissue is heterogeneous, highly nonlinear, displays pronounced tension-compression asymmetry, and is almost perfectly incompressible [4,5].

Brain tissue testing. Simple loading experiments are frequently used to try to characterize the behavior of brain tissue [6]. However, because the brain tissue is ultrasoft, highly fragile, biphasic, heterogeneous, and deforms under its own weight due to gravity, getting accurate and reliable tissue responses from mechanical tests is difficult [6]. The

most common mechanical tests include uniaxial tension [7], compression [8], shear [9], and indentation [10]. These tests have revealed that brain tissue has a strain-stiffening behavior and is stiffer under compression than tension [4]. Increasing the strain rate increases brain stiffness; the tissue also softens under preconditioning [6], but does not appear to be significantly anisotropic [4]. These results show just how complex the mechanical response of brain tissue is, and why it is so challenging to characterize its behavior with a single, simple constitutive equation.

Constitutive neural network modeling. Constitutive artificial neural networks show great promise in modeling the complex behaviors of soft biological tissues [11]. These networks have physics built into their architecture, and restricted inputs and outputs to follow the laws of physics and the governing principles for constitutive equations [12]. Critically, constitutive artificial neural networks do not require the user to know the form of the constitutive equation ahead of time [13]. Instead, they can discover the entire constitutive relationship automatically [12]. Previously, we have shown that constitutive artificial neural

networks can be built from invariant-based building blocks like the neo Hooke, Blatz Ko, Demiray, and Holzapfel models [14]. While invariant-based neural networks perform well at fitting tension, compression, and shear individually, they struggle to capture the pronounced tension-compression asymmetry in brain tissue [14].

Principal-stretch based modeling. The Ogden model for large deformations of incompressible rubber-like solids was first proposed more than half a century ago [15]. Its strain energy function features a linear combination of the principal stretches $\lambda_{1}$ , $\lambda_{2}$ , $\lambda_{3}$ raised to arbitrary powers $\alpha_{k}$ as $\psi = \sum_{k=1}^{n} \mu_{k} (\lambda_{1}^{\alpha_{k}} + \lambda_{2}^{\alpha_{k}} + \lambda_{3}^{\alpha_{k}} - 3) / \alpha_{k}$ . The Ogden model assumes that the material is isotropic [16], which makes it particularly well-suited for soft tissues such as the liver, kidney, blood clots, and the brain [17]. In most practical applications, the Ogden model is used with only one [9,18,19] or two terms [20] when fit to brain tissue data. A recent study showed that a subclass with up to eight Ogden terms provides excellent fits for both fat and brain tissue under combined compression and shear, while the common one- and two-term models provide inadequate fits [21]. However, identifiability becomes more difficult for these higher order Ogden models [5], and even the best algorithms struggle to fit these higher order models uniquely [22]. This raises the question to which extent higher order Ogden models are practically useful, and if so, whether and how we can identify them and fit them to data. The objective of this publication is to address this challenge by harnessing the power of gradient-based adaptive optimizers from deep learning and formulating the Ogden model as a constitutive artificial neural network that simultaneously learns the relevant Ogden terms and their parameters for human brain tissue.

# 2. Methods

# 2.1. Kinematics

During testing, particles $\pmb{X}$ in the undeformed reference configuration map to particles $\pmb{x}$ in the deformed configuration via the deformation map $\varphi$ such that $\pmb{x} = \varphi(\pmb{X})$ . The deformation gradient $\pmb{F}$ is the gradient of the deformation map $\varphi$ with respect to the undeformed coordinates $\pmb{X}$ . Its spectral representation introduces the principal stretches $\lambda_{i}$ and the principal directions $\pmb{N}_{i}$ and $\pmb{n}_i$ in the undeformed and deformed configurations, where $\pmb{F} \cdot \pmb{N}_i = \lambda_i\pmb{n}_i$ , and

$$
\boldsymbol {F} = \nabla_ {\boldsymbol {X}} \varphi = \sum_ {i = 1} ^ {3} \lambda_ {i} \boldsymbol {n} _ {i} \otimes \boldsymbol {N} _ {i}. \tag {1}
$$

The Jacobian, $J = \operatorname*{det}(F) > 0$ , denotes volumetric change, where $0 < J < 1$ is compression, $J > 1$ is expansion, and $J = 1$ means the material is perfectly incompressible. To measure the deformation in the undeformed configuration, we introduce the right Cauchy Green tensor $C$ and its spectral representation in terms of principal stretches squared $\lambda_i^2$ and the principal directions $N_i$ ,

$$
\boldsymbol {C} = \boldsymbol {F} ^ {\mathrm {t}} \cdot \boldsymbol {F} = \sum_ {i = 1} ^ {3} \lambda_ {i} ^ {2} \boldsymbol {N} _ {i} \otimes \boldsymbol {N} _ {i}. \tag {2}
$$

An isotropic material has three principal invariants,

$$
I _ {1} = \operatorname {t r} (\boldsymbol {C}) = \lambda_ {1} ^ {2} + \lambda_ {2} ^ {2} + \lambda_ {3} ^ {2}
$$

$$
I _ {2} = \frac {1}{2} \left[ \operatorname {t r} ^ {2} (\boldsymbol {C}) - \operatorname {t r} \left(\boldsymbol {C} ^ {2}\right) \right] = \lambda_ {1} ^ {2} \lambda_ {2} ^ {2} + \lambda_ {2} ^ {2} \lambda_ {3} ^ {2} + \lambda_ {1} ^ {2} \lambda_ {3} ^ {2} \tag {3}
$$

$$
I _ {3} = \det  (\boldsymbol {C}) = J ^ {2} = \lambda_ {1} ^ {2} \lambda_ {2} ^ {2} \lambda_ {3} ^ {2},
$$

which are linear, quadratic, and cubic in terms of these principal stretches squared. The principal stretches depend on the type of experiment. For uniaxial tension and compression tests, where we apply a stretch $\lambda$ , we can write the deformation gradient $F$ in matrix representation as

$$
\boldsymbol {F} = \left[ \begin{array}{c c c} \lambda & 0 & 0 \\ 0 & 1 / \sqrt {\lambda} & 0 \\ 0 & 0 & 1 / \sqrt {\lambda} \end{array} \right], \tag {4}
$$

and calculate the principal stretches as

$$
\lambda_ {1} = \lambda \quad \lambda_ {2} = 1 / \sqrt {\lambda} \quad \lambda_ {3} = 1 / \sqrt {\lambda}. \tag {5}
$$

For simple shear tests where we apply a shear $\gamma$ , the deformation gradient $F$ in matrix representation is

$$
\boldsymbol {F} = \left[ \begin{array}{c c c} 1 & \gamma & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{array} \right], \tag {6}
$$

and the principal stretches are

$$
\lambda_ {1} = \sqrt {1 + \frac {1}{4} \gamma^ {2}} + \frac {1}{2} \gamma \quad \lambda_ {2} = \sqrt {1 + \frac {1}{4} \gamma^ {2}} - \frac {1}{2} \gamma \quad \lambda_ {3} = 1. \tag {7}
$$

# 2.2. Constitutive equations

Constitutive equations relate a stress like the Piola or nominal stress $P$ , the force per undeformed area that is commonly measured in experiments, to a deformation measure like the deformation gradient $F$ . For a hyperelastic material that satisfies the second law of thermodynamics, we can express the Piola stress, $P = \partial \psi (F) / \partial F$ , as the derivative of the Helmholtz free energy function $\psi (F)$ with respect to the deformation gradient $F$ , modified by a pressure term, $-pF^{-t}$ , to ensure perfect incompressibility,

$$
\boldsymbol {P} = \frac {\partial \psi}{\partial \boldsymbol {F}} - p \boldsymbol {F} ^ {- t}. \tag {8}
$$

Instead of formulating the free energy function in terms of the deformation gradient, several constitutive models define the free energy function in terms of the three principal stretches $\lambda_{i}$ . For an isotropic material, we can express the Piola stress, $P = \sum_{i=1}^{3} \partial \psi(\lambda_{i}) / \partial \lambda_{i} n_{i} \otimes N_{i}$ , as the derivative of the Helmholtz free energy function $\psi(\lambda_{i})$ with respect to the principal stretches $\lambda_{i}$ , modified by the pressure term,

$$
\boldsymbol {P} = \sum_ {i = 1} ^ {3} \frac {\partial \psi}{\partial \lambda_ {i}} \boldsymbol {n} _ {i} \otimes \boldsymbol {N} _ {i} - p \boldsymbol {F} ^ {- t}. \tag {9}
$$

The hydrostatic pressure, $p = -\frac{1}{3} P: F$ acts as a Lagrange multiplier that we determine from the boundary conditions.

# 2.3. Principal-stretch-based model

The free energy function of the Ogden model [15] is a function of the three principal stretches, $\lambda_1, \lambda_2, \lambda_3$ ,

$$
\psi = \sum_ {k = 1} ^ {n} \frac {\mu_ {k}}{\alpha_ {k}} \left[ \lambda_ {1} ^ {\alpha_ {k}} + \lambda_ {2} ^ {\alpha_ {k}} + \lambda_ {3} ^ {\alpha_ {k}} - 3 \right] = \sum_ {k = 1} ^ {n} \frac {\mu_ {k}}{\alpha_ {k}} \sum_ {i = 1} ^ {3} \left[ \lambda_ {i} ^ {\alpha_ {k}} - 1 \right]. \tag {10}
$$

It consists of $n$ terms and introduces $2n$ parameters, $n$ stiffness-like parameters $\mu_{i}$ and $n$ nonlinearity parameters $\alpha_{i}$ , which collectively translate into the classical shear modulus $\mu$ from linear theory [2],

$$
\mu = \frac {1}{2} \sum_ {k = 1} ^ {n} \alpha_ {k} \mu_ {k}. \tag {11}
$$

# 2.4. Principal-stretch-based constitutive artificial neural network

Based on these guiding physical principles, we reverse-engineer a hyperelastic, perfectly incompressible, isotropic, principal-stretch-based constitutive artificial neural network. The network takes the deformation gradient $\pmb{F}$ as input and then computes the principal stretches $\lambda_1, \lambda_2, \lambda_3$ . From these stretches, it determines $n$ Ogden terms, with fixed exponential coefficients, here ranging from $\alpha_{1} = -30$ to $\alpha_{n} = +10$ in increments of two, that make up the $n$ nodes of the hidden layer of the model. The weighted sum of all terms, defines the strain

![](images/9ad53cba4366d89d0aec7a361d8b003fee4eafa2d16f7390d18abbeefe0827fe.jpg)  
Fig. 1. Principal-stretch-based constitutive artificial neural network. The network represents a 20-term Ogden model with fixed exponents $\alpha_{k}$ ranging from $-30$ to $+10$ in increments of two. It takes the deformation gradient $\mathbf{F}$ as input and computes the three principal stretches $\lambda_{1},\lambda_{2},\lambda_{3}$ . From them, it calculates the Ogden terms for the 20 nodes of the hidden layer, multiplies each nodal term by the network weight $w_{k}$ , and adds all terms to the strain energy function $\psi (\mathbf{F})$ as output. The derivative of the strain energy function defines the Piola stress, $\mathbf{P} = \partial \psi /\partial \mathbf{F}$ , whose components $P_{11}$ or $P_{12}$ enter the loss function to minimize the error with respect to the tension, compression, and shear data.

energy function $\psi$ as the network output. Fig. 1 illustrates a principal-stretch-based constitutive artificial neural network with $n = 20$ nodes, for which the free energy function takes the following form,

$$
\begin{array}{l} \psi = \sum_ {i = 1} ^ {3} w _ {1} [ \lambda_ {i} ^ {- 3 0} - 1 ] + w _ {2} [ \lambda_ {i} ^ {- 2 8} - 1 ] + w _ {3} [ \lambda_ {i} ^ {- 2 6} - 1 ] \\ + w _ {4} \quad [ \lambda_ {i} ^ {- 2 4} - 1 ] + w _ {5} \quad [ \lambda_ {i} ^ {- 2 2} - 1 ] + w _ {6} \quad [ \lambda_ {i} ^ {- 2 0} - 1 ] \\ + w _ {7} \quad [ \lambda_ {i} ^ {- 1 8} - 1 ] + w _ {8} \quad [ \lambda_ {i} ^ {- 1 6} - 1 ] + w _ {9} \quad [ \lambda_ {i} ^ {- 1 4} - 1 ] \\ + w _ {1 0} \left[ \lambda_ {i} ^ {- 1 2} - 1 \right] + w _ {1 1} \left[ \lambda_ {i} ^ {- 1 0} - 1 \right] + w _ {1 2} \left[ \lambda_ {i} ^ {- 8} - 1 \right] \tag {12} \\ + w _ {1 3} \left[ \lambda_ {i} ^ {- 6} - 1 \right] + w _ {1 4} \left[ \lambda_ {i} ^ {- 4} - 1 \right] + w _ {1 5} \left[ \lambda_ {i} ^ {- 2} - 1 \right] \\ + w _ {1 6} \left[ \lambda_ {i} ^ {+ 2} - 1 \right] + w _ {1 7} \left[ \lambda_ {i} ^ {+ 4} - 1 \right] + w _ {1 8} \left[ \lambda_ {i} ^ {+ 6} - 1 \right] \\ + w _ {1 9} [ \lambda_ {i} ^ {+ 8} - 1 ] + w _ {2 0} [ \lambda_ {i} ^ {+ 1 0} - 1 ]. \\ \end{array}
$$

Here, $w_{k}$ are the network weights and $\sum_{i = 1}^{3}[x_{i}^{\alpha_{k}} - 1]$ are the activation functions. Fig. 2 illustrates the $n = 20$ activation functions of our neural network for the load cases of uniaxial tension and compression in the top block and simple shear in the bottom block. From the free energy (12), we calculate the stress using Eq. (9),

$$
\begin{array}{l} \boldsymbol {P} = \sum_ {i = 1} ^ {3} [ - 3 0 w _ {1} \lambda_ {i} ^ {- 3 1} - 2 8 w _ {2} \lambda_ {i} ^ {- 2 9} - 2 6 w _ {3} \lambda_ {i} ^ {- 2 7} \\ - 2 4 w _ {4} \lambda_ {i} ^ {- 2 5} - 2 2 w _ {5} \lambda_ {i} ^ {- 2 3} - 2 0 w _ {6} \lambda_ {i} ^ {- 2 1} \\ - 1 8 w _ {7} \lambda_ {i} ^ {- 1 9} - 1 6 w _ {8} \lambda_ {i} ^ {- 1 7} - 1 4 w _ {9} \lambda_ {i} ^ {- 1 5} \\ - 1 2 w _ {1 0} \lambda_ {i} ^ {- 1 3} - 1 0 w _ {1 1} \lambda_ {i} ^ {- 1 1} - 8 w _ {1 2} \lambda_ {i} ^ {- 9} \tag {13} \\ \begin{array}{r r r r r r r r} - & 6 w _ {1 3} & \lambda_ {i} ^ {- 7} & - & 4 w _ {1 4} & \lambda_ {i} ^ {- 5} & - & 2 w _ {1 5} & \lambda_ {i} ^ {- 3} \\ + & 2 w _ {1 6} & \lambda^ {+ 1} & + & 4 w _ {1 7} & \lambda^ {+ 3} & + & 6 w _ {1 8} & \lambda^ {+ 5} \end{array} \\ + \quad 8 w _ {1 9} \lambda_ {i} ^ {+ 7} + 1 0 w _ {2 0} \lambda_ {i} ^ {- 9} ] \quad \boldsymbol {n} _ {i} \otimes \boldsymbol {N} _ {i} - p \boldsymbol {F} ^ {- t}. \\ \end{array}
$$

The network weights $w_{k}$ are non-negative [13], and relate to the stiffness-like parameters $\mu_{k}$ and fixed exponential coefficients $\alpha_{k}$ as

$$
w _ {k} = \frac {\mu_ {k}}{\alpha_ {k}} \geq 0, \tag {14}
$$

where, for our specific network, the coefficients $\alpha_{k}$ are $\alpha_{k} = 2k - n - 12$ for $k\leq n - 5$ and $\alpha_{k} = 2k - n - 10$ for $k\geq n - 5$ . For this particular network, we can express the classical shear modulus $\mu$ from the linear theory (11) in terms of the stiffness-like parameters $\mu_{k}$ ,

$$
\mu = \frac {1}{2} \left[ - 3 0 \mu_ {1} - 2 8 \mu_ {2} - \dots + 8 \mu_ {1 9} + 1 0 \mu_ {2 0} \right], \tag {15}
$$

or, equivalently, in terms of the network weights $w_{k}$

$$
\mu = \frac {1}{2} \left[ 3 0 ^ {2} w _ {1} + 2 8 ^ {2} w _ {2} + \dots + 8 ^ {2} w _ {1 9} + 1 0 ^ {2} w _ {2 0} \right]. \tag {16}
$$

Notably, unlike conventional neural networks that use similar activation functions at all nodes, our constitutive artificial neural network uses

different activation functions at all $n$ nodes, as indicated in Fig. 2. During training, our network autonomously identifies the best subset of activation functions from $(2^n - 1) = 1,048,575$ possible combinations, and naturally trains the weights of the less important terms to zero. As such, without any further human interaction, it autonomously discovers the best model from more than a million possible models.

# 2.5. Special cases

Our principal-stretch-based constitutive artificial neural network in Fig. 1 is a generalization of popular constitutive models. Specifically, we obtain the following one- and two-term Ogden models by setting the remaining 19 and 20 network weights to zero. The neo Hooke model [23] only uses the fixed exponent $\alpha_{16} = +2$ and its free energy function is

$$
\psi = w _ {1 6} \left[ \lambda_ {1} ^ {+ 2} + \lambda_ {2} ^ {+ 2} + \lambda_ {3} ^ {+ 2} - 3 \right]. \tag {17}
$$

Here, $w_{16} = \mu_{16} / 2$ and $\mu = \mu_{16}$ . So, the shear modulus of the neo Hooke model is $\mu = 2w_{16}$ . For the Blatz Ko model [24] only uses the fixed exponent $\alpha_{15} = -2$ and its free energy function is

$$
\psi = w _ {1 5} \left[ \lambda_ {1} ^ {- 2} + \lambda_ {2} ^ {- 2} + \lambda_ {3} ^ {- 2} - 3 \right]. \tag {18}
$$

Here, $w_{15} = -\mu_{15} / 2$ and $\mu = -\mu_{15}$ . So, the shear modulus of the Blatz Ko model is $\mu = 2w_{15}$ . The Mooney Rivlin model [25,26] only uses the fixed exponents $\alpha_{15} = -2$ and $\alpha_{16} = +2$ and its free energy function is

$$
\psi = w _ {1 5} \left[ \lambda_ {1} ^ {- 2} + \lambda_ {2} ^ {- 2} + \lambda_ {3} ^ {- 2} - 3 \right] + w _ {1 6} \left[ \lambda_ {1} ^ {+ 2} + \lambda_ {2} ^ {+ 2} + \lambda_ {3} ^ {+ 2} - 3 \right]. \tag {19}
$$

Here, $w_{15} = -\mu_{15} / 2$ , $w_{16} = \mu_{16} / 2$ , and $\mu = -\mu_{15} + \mu_{16}$ . So, the shear modulus of the Mooney Rivlin model is $\mu = 2[w_{15} + w_{16}]$ . The general one-term Ogden model [15] only uses a single free exponents $\alpha$ and its free energy function is

$$
\psi = w _ {0} \left[ \lambda_ {1} ^ {\alpha} + \lambda_ {2} ^ {\alpha} + \lambda_ {3} ^ {\alpha} - 3 \right] \tag {20}
$$

Here, $w_0 = \mu_0 / \alpha$ and $\mu = \alpha \mu_0 / 2$ . So the shear modulus of the general one-term Ogden model is $\mu = \alpha^2 w_0 / 2$ .

![](images/5b977c75af803d9b2d1ed32dff3369b434d2cc92223c85017a60f1f3caa173fc.jpg)  
Fig. 2. Activation functions of principal-stretch-based constitutive artificial neural network. The activation functions $\lambda_1^{a_k} + \lambda_2^{a_k} + \lambda_3^{a_k}$ represent the contributions to the free energy function $\psi$ of a 20-term Ogden model with fixed exponents $\alpha_{k}$ ranging from $-30$ to $+10$ in increments of two. Activation functions in the top block are associated with uniaxial tension and compression, with principal stretches $\{\lambda ;1 / \sqrt{\lambda};1 / \sqrt{\lambda}\}$ plotted over the range $0.5\leq \lambda \leq 3.0$ ; activation functions in the bottom block are associated with simple shear, with principal stretches $\{\gamma /2 + \sqrt{1 + \gamma^2 / 4};\gamma /2 - \sqrt{1 + \gamma^2 / 4};1\}$ plotted over the range $-2.0\leq \gamma \leq 2.0$ . The sum of all activation functions, weighted by the network weights $w_{k}$ , represents the free energy function $\psi$ of the Ogden model.

# 2.6. Loss function

Our constitutive artificial neural network learns the network weights, $\pmb{w} = w_{1},\dots ,w_{k}$ , by minimizing a loss function $L$ that penalizes the mean squared error, the $L_{2}$ -norm of the difference between model $\pmb{P}(\pmb{F}_i)$ and data $\hat{\pmb{P}}_i$ , divided by the number of training points $n_{\mathrm{train}}$ ,

$$
L = \frac {1}{n _ {\text {t r a i n}}} \sum_ {i = 1} ^ {n _ {\text {t r a i n}}} \| \boldsymbol {P} (\boldsymbol {F} _ {i}) - \hat {\boldsymbol {P}} _ {i} \| ^ {2} \rightarrow \min . \tag {21}
$$

To reduce potential overfitting, we also study the effects of Lasso or L1 regularization,

$$
L = \frac {1}{n _ {\text {t r a i n}}} \sum_ {i = 1} ^ {n _ {\text {t r a i n}}} \| P (\boldsymbol {F} _ {i}) - \hat {\boldsymbol {P}} _ {i} \| ^ {2} + \alpha_ {1} \| W \| _ {1} \rightarrow \min , \tag {22}
$$

where $\alpha_{1}$ is the penalty parameter or regularization coefficient and $\| W\| _1 = \sum_k|w_k|$ is the weighted L1 norm. We train the network by minimizing the loss functions (21) or (22) and learn the network parameters $w_{k}$ using the ADAM optimizer, a robust adaptive algorithm for gradient-based first-order optimization, and constrain the weights to always remain non-negative, $w_{k}\geq 0$

# 2.7.Data

We train and test our principal-stretch-based constitutive artificial neural network using tension, compression, and shear data of human gray matter tissue from the cortex and basal ganglia and white matter tissue from the corona radiata and corpus callosum [4], as reported in Table 1. [14]. We perform single-mode training using a single loading case, either tension, compression, or shear, as training data and the remaining two cases as test data. We also perform multi-mode training using all three loading cases simultaneously as training data.

# 3. Results

Our 20-node constitutive artificial neural network from Figure converges robustly and efficiently within 5000 epochs for both single- and multi-mode training. Without L1 regularization, it takes between $4 - 8\mathrm{min}$ to train and output the results. For rich enough data, the method generalizes well. Analyzing different datasets is simple and only

requires changing the input file, e.g., an Excel sheet, and reading in the corresponding stress-stretch pairs into the code.

Fig. 3 illustrates the automatically discovered constitutive models for the human cortex using the twenty-term isotropic, perfectly incompressible, principal-stretch-based constitutive artificial neural network. It shows the Piola stress as a function of the stretch or shear strain. The first three columns indicate single-mode training for tension, compression, or shear, training on the diagonal and testing on the off-diagonal. The last column shows the results of multi-mode training with all three loading modes as training data. The circles indicate the experimental data from Table 1, while the color-coded regions designate the contributions of the twenty model terms to the free energy function $\psi$ . Warm red-type colors indicate negative exponents, while cold blue-type colors indicate positive exponents. Each graph reports the coefficient of determination, $R^2$ , as a measure for the goodness of fit. First, for single-mode training, our principal-stretch-based constitutive artificial neural network succeeds in fitting the individual sets of training data with $R_{\mathrm{train}}^2$ values of 0.9085, 0.9997, and 0.9994 for tension, compression, and shear. Second, for single-mode training, the network performs moderately well in predicting the test data with $R_{\mathrm{test}}^2$ values ranging from 0.1753 for the compression prediction with tension training to 0.9735 for the shear prediction with compression training. Third, for multi-mode training, the training fit $R_{\mathrm{train}}^2$ slightly decreases for compression to 0.9851 but increases for tension and shear to 0.9377 and 0.9873. Overall, the sum of all three $R^2$ values increases significantly compared to single-mode training. Fourth, for single-mode training, the network finds a wide spectrum of non-zero terms ranging from dark red with $\alpha = -30$ to dark blue with $\alpha = +10$ , while for multi-mode training, the red-type negative exponential terms dominate over the blue-type terms.

Fig. 4 illustrates the automatically discovered models for the human corona radiata for the tension, compression, and shear data. The corona radiata is part of the white matter in the brain. Its results confirm similar model trends to that of the gray matter results for the cortex in Fig. 3. First, for single-mode training, the network succeeds in fitting the individual sets of training data with $R_{\mathrm{train}}^2$ values of 0.9626, 0.9957, and 0.9994 for tension, compression, and shear. Second, for single-mode training, the network performs moderately well in predicting the test data with $R_{\mathrm{test}}^2$ values ranging from 0.4251 for the tension prediction with compression training to 0.9176 for the shear prediction with

Table 1 Cortex, basal ganglia, corona radiata, and corpus callosum tested in tension, compression, and shear. Stresses are reported as means from the loading and unloading curves of $n$ samples tested in the ranges $1.0\leq \lambda \leq 1.1$ for tension, $0.9\leq \lambda \leq 1.0$ for compression, and $0.0\leq \gamma \leq 0.2$ for shear [4].   

Table (repaired from HTML)

Merged cells were expanded to preserve readability.

Column map:
- c1-c2 = cortex tension n = 15
- c3-c4 = cortex compression n = 17
- c5-c6 = cortex shear n = 35
- c7-c8 = basal ganglia tension n = 15
- c9-c10 = basal ganglia compression n = 15
- c11-c12 = basal ganglia shear n = 29

- row 1: c1 = λ [-] ; c2 = P11[kPa] ; c3 = λ [-] ; c4 = P11[kPa] ; c5 = γ [-] ; c6 = P12[kPa] ; c7 = λ [-] ; c8 = P11[kPa] ; c9 = λ [-] ; c10 = P11[kPa] ; c11 = γ [-] ; c12 = P12[kPa]
- row 2: c1 = 1.0000 ; c2 = 0.0000 ; c3 = 1.0000 ; c4 = 0.0000 ; c5 = 0.0000 ; c6 = 0.0000 ; c7 = 1.0000 ; c8 = 0.0000 ; c9 = 1.0000 ; c10 = 0.0000 ; c11 = 0.0000 ; c12 = 0.0000
- row 3: c1 = 1.0063 ; c2 = 0.0251 ; c3 = 0.9938 ; c4 = -0.0308 ; c5 = 0.0125 ; c6 = 0.0147 ; c7 = 1.0063 ; c8 = 0.0149 ; c9 = 0.9938 ; c10 = -0.0174 ; c11 = 0.0125 ; c12 = 0.0070
- row 4: c1 = 1.0125 ; c2 = 0.0462 ; c3 = 0.9875 ; c4 = -0.0659 ; c5 = 0.0250 ; c6 = 0.0294 ; c7 = 1.0125 ; c8 = 0.0251 ; c9 = 0.9875 ; c10 = -0.0358 ; c11 = 0.0250 ; c12 = 0.0140
- row 5: c1 = 1.0188 ; c2 = 0.0666 ; c3 = 0.9812 ; c4 = -0.1040 ; c5 = 0.0375 ; c6 = 0.0486 ; c7 = 1.0188 ; c8 = 0.0345 ; c9 = 0.9812 ; c10 = -0.0534 ; c11 = 0.0375 ; c12 = 0.0210
- row 6: c1 = 1.0250 ; c2 = 0.0838 ; c3 = 0.9750 ; c4 = -0.1479 ; c5 = 0.0500 ; c6 = 0.0633 ; c7 = 1.0250 ; c8 = 0.0446 ; c9 = 0.9750 ; c10 = -0.0778 ; c11 = 0.0500 ; c12 = 0.0305
- row 7: c1 = 1.0312 ; c2 = 0.1010 ; c3 = 0.9688 ; c4 = -0.1908 ; c5 = 0.0625 ; c6 = 0.0814 ; c7 = 1.0312 ; c8 = 0.0540 ; c9 = 0.9688 ; c10 = -0.1021 ; c11 = 0.0625 ; c12 = 0.0397
- row 8: c1 = 1.0375 ; c2 = 0.1175 ; c3 = 0.9625 ; c4 = -0.2375 ; c5 = 0.0750 ; c6 = 0.0983 ; c7 = 1.0375 ; c8 = 0.0619 ; c9 = 0.9625 ; c10 = -0.1265 ; c11 = 0.0750 ; c12 = 0.0488
- row 9: c1 = 1.0437 ; c2 = 0.1324 ; c3 = 0.9563 ; c4 = -0.2920 ; c5 = 0.0875 ; c6 = 0.1186 ; c7 = 1.0437 ; c8 = 0.0705 ; c9 = 0.9563 ; c10 = -0.1479 ; c11 = 0.0875 ; c12 = 0.0579
- row 10: c1 = 1.0500 ; c2 = 0.1488 ; c3 = 0.9500 ; c4 = -0.3504 ; c5 = 0.1000 ; c6 = 0.1412 ; c7 = 1.0500 ; c8 = 0.0791 ; c9 = 0.9500 ; c10 = -0.1752 ; c11 = 0.1000 ; c12 = 0.0703
- row 11: c1 = 1.0562 ; c2 = 0.1661 ; c3 = 0.9437 ; c4 = -0.4127 ; c5 = 0.1125 ; c6 = 0.1649 ; c7 = 1.0562 ; c8 = 0.0862 ; c9 = 0.9437 ; c10 = -0.2102 ; c11 = 0.1125 ; c12 = 0.0805
- row 12: c1 = 1.0625 ; c2 = 0.1856 ; c3 = 0.9375 ; c4 = -0.4866 ; c5 = 0.1250 ; c6 = 0.1942 ; c7 = 1.0625 ; c8 = 0.0963 ; c9 = 0.9375 ; c10 = -0.2414 ; c11 = 0.1250 ; c12 = 0.0930
- row 13: c1 = 1.0688 ; c2 = 0.2091 ; c3 = 0.9313 ; c4 = -0.5684 ; c5 = 0.1375 ; c6 = 0.2292 ; c7 = 1.0688 ; c8 = 0.1050 ; c9 = 0.9313 ; c10 = -0.2842 ; c11 = 0.1375 ; c12 = 0.1088
- row 14: c1 = 1.0750 ; c2 = 0.2366 ; c3 = 0.9250 ; c4 = -0.6579 ; c5 = 0.1500 ; c6 = 0.2698 ; c7 = 1.0750 ; c8 = 0.1151 ; c9 = 0.9250 ; c10 = -0.3270 ; c11 = 0.1500 ; c12 = 0.1257
- row 15: c1 = 1.0813 ; c2 = 0.2710 ; c3 = 0.9187 ; c4 = -0.7630 ; c5 = 0.1625 ; c6 = 0.3227 ; c7 = 1.0813 ; c8 = 0.1277 ; c9 = 0.9187 ; c10 = -0.3776 ; c11 = 0.1625 ; c12 = 0.1449
- row 16: c1 = 1.0875 ; c2 = 0.3125 ; c3 = 0.9125 ; c4 = -0.8837 ; c5 = 0.1750 ; c6 = 0.3791 ; c7 = 1.0875 ; c8 = 0.1426 ; c9 = 0.9125 ; c10 = -0.4321 ; c11 = 0.1750 ; c12 = 0.1686
- row 17: c1 = 1.0938 ; c2 = 0.3650 ; c3 = 0.9062 ; c4 = -1.0005 ; c5 = 0.1875 ; c6 = 0.4557 ; c7 = 1.0938 ; c8 = 0.1582 ; c9 = 0.9062 ; c10 = -0.4905 ; c11 = 0.1875 ; c12 = 0.1969
- row 18: c1 = 1.1000 ; c2 = 0.4151 ; c3 = 0.9000 ; c4 = -1.1484 ; c5 = 0.2000 ; c6 = 0.5435 ; c7 = 1.1000 ; c8 = 0.1778 ; c9 = 0.9000 ; c10 = -0.5528 ; c11 = 0.2000 ; c12 = 0.2262
- row 19: c1 = corona radiata tension n = 18 ; c2 = corona radiata tension n = 18 ; c3 = corona radiata compression n = 18 ; c4 = corona radiata compression n = 18 ; c5 = corona radiata shear n = 36 ; c6 = corona radiata shear n = 36 ; c7 = corpus callosum tension n = 19 ; c8 = corpus callosum tension n = 19 ; c9 = corpus callosum compression n = 20 ; c10 = corpus callosum compression n = 20 ; c11 = corpus callosum shear n = 39 ; c12 = corpus callosum shear n = 39
- row 20: c1 = λ [-] ; c2 = P11[kPa] ; c3 = λ [-] ; c4 = P11[kPa] ; c5 = γ [-] ; c6 = P12[kPa] ; c7 = λ [-] ; c8 = P11[kPa] ; c9 = λ [-] ; c10 = P11[kPa] ; c11 = γ [-] ; c12 = P12[kPa]
- row 21: c1 = 1.0000 ; c2 = 0.0000 ; c3 = 1.0000 ; c4 = 0.000 ; c5 = 0.0000 ; c6 = 0.0000 ; c7 = 1.0000 ; c8 = 0.0000 ; c9 = 1.0000 ; c10 = 0.0000 ; c11 = 0.0000 ; c12 = 0.0000
- row 22: c1 = 1.0063 ; c2 = 0.0157 ; c3 = 0.9938 ; c4 = -0.0193 ; c5 = 0.0125 ; c6 = 0.0079 ; c7 = 1.0063 ; c8 = 0.0078 ; c9 = 0.9938 ; c10 = -0.0096 ; c11 = 0.0125 ; c12 = 0.0036
- row 23: c1 = 1.0125 ; c2 = 0.0235 ; c3 = 0.9875 ; c4 = -0.0387 ; c5 = 0.0250 ; c6 = 0.0159 ; c7 = 1.0125 ; c8 = 0.0149 ; c9 = 0.9875 ; c10 = -0.0164 ; c11 = 0.0250 ; c12 = 0.0072
- row 24: c1 = 1.0188 ; c2 = 0.0345 ; c3 = 0.9812 ; c4 = -0.0543 ; c5 = 0.0375 ; c6 = 0.0238 ; c7 = 1.0188 ; c8 = 0.0196 ; c9 = 0.9812 ; c10 = -0.0300 ; c11 = 0.0375 ; c12 = 0.0109
- row 25: c1 = 1.0250 ; c2 = 0.0423 ; c3 = 0.9750 ; c4 = -0.0800 ; c5 = 0.0500 ; c6 = 0.0318 ; c7 = 1.0250 ; c8 = 0.0251 ; c9 = 0.9750 ; c10 = -0.0427 ; c11 = 0.0500 ; c12 = 0.0170
- row 26: c1 = 1.0312 ; c2 = 0.0509 ; c3 = 0.9688 ; c4 = -0.1040 ; c5 = 0.0625 ; c6 = 0.0409 ; c7 = 1.0312 ; c8 = 0.0298 ; c9 = 0.9688 ; c10 = -0.0564 ; c11 = 0.0625 ; c12 = 0.0217
- row 27: c1 = 1.0375 ; c2 = 0.0572 ; c3 = 0.9625 ; c4 = -0.1305 ; c5 = 0.0750 ; c6 = 0.0488 ; c7 = 1.0375 ; c8 = 0.0337 ; c9 = 0.9625 ; c10 = -0.0730 ; c11 = 0.0750 ; c12 = 0.0319
- row 28: c1 = 1.0437 ; c2 = 0.0642 ; c3 = 0.9563 ; c4 = -0.1674 ; c5 = 0.0875 ; c6 = 0.0601 ; c7 = 1.0437 ; c8 = 0.0376 ; c9 = 0.9563 ; c10 = -0.0895 ; c11 = 0.0875 ; c12 = 0.0342
- row 29: c1 = 1.0500 ; c2 = 0.0721 ; c3 = 0.9500 ; c4 = -0.2024 ; c5 = 0.1000 ; c6 = 0.0681 ; c7 = 1.0500 ; c8 = 0.0415 ; c9 = 0.9500 ; c10 = -0.1051 ; c11 = 0.1000 ; c12 = 0.0422
- row 30: c1 = 1.0562 ; c2 = 0.0791 ; c3 = 0.9437 ; c4 = -0.2453 ; c5 = 0.1125 ; c6 = 0.0817 ; c7 = 1.0562 ; c8 = 0.0454 ; c9 = 0.9437 ; c10 = -0.1363 ; c11 = 0.1125 ; c12 = 0.0468
- row 31: c1 = 1.0625 ; c2 = 0.0869 ; c3 = 0.9375 ; c4 = -0.2959 ; c5 = 0.1250 ; c6 = 0.0964 ; c7 = 1.0625 ; c8 = 0.0486 ; c9 = 0.9375 ; c10 = -0.1596 ; c11 = 0.1250 ; c12 = 0.0558
- row 32: c1 = 1.0688 ; c2 = 0.0940 ; c3 = 0.9313 ; c4 = -0.3543 ; c5 = 0.1375 ; c6 = 0.1133 ; c7 = 1.0688 ; c8 = 0.0533 ; c9 = 0.9313 ; c10 = -0.1946 ; c11 = 0.1375 ; c12 = 0.0627
- row 33: c1 = 1.0750 ; c2 = 0.1050 ; c3 = 0.9250 ; c4 = -0.4127 ; c5 = 0.1500 ; c6 = 0.1347 ; c7 = 1.0750 ; c8 = 0.0580 ; c9 = 0.9250 ; c10 = -0.2297 ; c11 = 0.1500 ; c12 = 0.0751
- row 34: c1 = 1.0813 ; c2 = 0.1151 ; c3 = 0.9187 ; c4 = -0.4827 ; c5 = 0.1625 ; c6 = 0.1596 ; c7 = 1.0813 ; c8 = 0.0634 ; c9 = 0.9187 ; c10 = -0.2764 ; c11 = 0.1625 ; c12 = 0.0853
- row 35: c1 = 1.0875 ; c2 = 0.1292 ; c3 = 0.9125 ; c4 = -0.5723 ; c5 = 0.1750 ; c6 = 0.1878 ; c7 = 1.0875 ; c8 = 0.0697 ; c9 = 0.9125 ; c10 = -0.3270 ; c11 = 0.1750 ; c12 = 0.1011
- row 36: c1 = 1.0938 ; c2 = 0.1418 ; c3 = 0.9062 ; c4 = -0.6657 ; c5 = 0.1875 ; c6 = 0.2227 ; c7 = 1.0938 ; c8 = 0.0775 ; c9 = 0.9062 ; c10 = -0.3854 ; c11 = 0.1875 ; c12 = 0.1192
- row 37: c1 = 1.1000 ; c2 = 0.1582 ; c3 = 0.9000 ; c4 = -0.7591 ; c5 = 0.2000 ; c6 = 0.2611 ; c7 = 1.1000 ; c8 = 0.0862 ; c9 = 0.9000 ; c10 = -0.4555 ; c11 = 0.2000 ; c12 = 0.1429


compression training. Third, for multi-mode training, the training fit $R_{\mathrm{train}}^2$ slightly decreases for all three loading modes to 0.9453, 0.9889, and 0.9388 for tension, compression, and shear. However, the sum of all three $R^2$ values increases significantly compared to the single-mode training. Fourth, for single-mode training, the network finds a wide spectrum of terms ranging from dark red with $\alpha = -30$ to dark blue with $\alpha = +10$ , while for multi-mode training, it primarily discovers the red-type negative exponential terms.

Fig. 5 and Table 2 summarize the automatically discovered models for the human cortex, basal ganglia, corona radiata, and corpus callosum in multi-mode training on tension, compression, and shear data. First, the fit for the compression data is the best across all four brain regions with $R_{\mathrm{train}}^{2}$ values of 0.9851, 0.9803, 0.9899, and 0.9592. However, the fits for the tension and shear are also comparable, with $R_{\mathrm{train}}^{2}$ values ranging from 0.9114 for the corpus callosum in tension to 0.9946 for the basal ganglia in shear. Second, the red-type color terms with negative exponents dominate over the positive blue-type terms for all brain regions. This confirms the trends in Figs. 3 and 4. Third, from the discovered weights in Table 2, we can derive the overall shear moduli of $1.4753\mathrm{kPa}$ , $0.6828\mathrm{kPa}$ , $0.6940\mathrm{kPa}$ , and $0.2933\mathrm{kPa}$ for the cortex, basal ganglia, corona radiata, and corpus callosum

suggesting that the cortex is the stiffest region, followed by both the basal ganglia and the corona radiata, which are approximately half as stiff as the cortex, and the corpus callosum, which is in turn half as stiff as these two regions. These findings agree well with the shear moduli of $1.43\mathrm{kPa}$ , $0.70\mathrm{kPa}$ , $0.66\mathrm{kPa}$ , and $0.35\mathrm{kPa}$ fitted for a one-term Ogden model with all three loading modes [4]. Notably, this study identified single-term exponential powers $\alpha$ of $-43.6$ , $-32.5$ , $-30.5$ , and $-26.6$ for the four regions. Trained on the same data, our invariant-based neural network discovered moduli of $1.82\mathrm{kPa}$ , $0.88\mathrm{kPa}$ , $0.94\mathrm{kPa}$ , and $0.54\mathrm{kPa}$ for these four brain regions [14].

Fig. 6 illustrates the special case of the one-term principal-stretch-based model related to the $-24, -22, -20,$ and $-18$ terms, in multimode training for the human cortex. These four terms are the terms with the largest contributions to the stress in Fig. 3. Visually, this means they correspond to the dominant colors in the graphs. First, the $-18$ term provided the best overall fits with $R_{\mathrm{train}}^2$ values of 0.9123, 0.9858, and 0.9871. Second, the best single-term model with $-18$ was not as good at fitting the data as the discovered model in Fig. 3 with the biggest decrease in performance for the tension fit. Third, from Table 3 the shear moduli were $1.0294\mathrm{kPa}$ , $1.3130\mathrm{kPa}$ , $1.3263\mathrm{kPa}$ , and $1.4010\mathrm{kPa}$ for the $-24, -22, -20,$ and $-18$ term models. The

![](images/ff36c540927e98352616c2c187701127c47c9c12b873719399604e249963340a.jpg)  
Fig. 3. Cortex data and model. Nominal stress as a function of stretch or shear strain for the principal-stretch-based constitutive artificial neural network with one hidden layer and twenty nodes from Fig. 1. Training individually with tension, compression, shear data from the human cortex, and with all three load cases simultaneously. Circles represent the experimental data. Color-coded regions designate the contributions of the 20 model terms to the stress function according to Fig. 1. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train and test data.

![](images/a07e0dd856aaa7243d4d44609c40a26bdd3c03e952745b127b3ae25f677b719c.jpg)  
Fig. 4. Corona radiata data and model. Nominal stress as a function of stretch or shear strain for the principal-stretch-based constitutive artificial neural network with one hidden layer and twenty nodes from Fig. 1. Training individually with tension, compression, shear data from the human corona radiata, and with all three load cases simultaneously. Circles represent the experimental data. Color-coded regions designate the contributions of the 20 model terms to the stress function according to Fig. 1. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train and test data.

modulus for the $-18$ term is comparable to the reported modulus of $1.43\mathrm{kPa}$ identified for the one-term Ogden model trained on all three loading modes with $\alpha = -19.0$ [4]. These results suggest that the one-term principal-stretch-based models tend to underestimate the shear modulus of brain tissue compared to multi-term models.

Fig. 7 illustrates four special cases, the neo Hooke, Blatz Ko, Mooney Rivlin, and one-term Ogden models, in multi-mode training for the human cortex. The neo Hooke model uses the $+2$ term, the Blatz Ko the $-2$ term, the Mooney Rivlin both the $+2$ and $-2$ terms, and the one-term Ogden model the $-18$ term from Fig. 6. First, the commonly used

![](images/5964f96e48684f5d21b1c4a6a6adb52a9049472e88ee1d0afef2179f9406e11a.jpg)  
Fig. 5. Cortex, basal ganglia, corona radiata, and corpus callosum data and models. Nominal stress as a function of stretch or shear strain for the principal-stretch-based constitutive artificial neural network with one hidden layer and twenty nodes from Fig. 1. Training with tension, compression, shear data simultaneously. Circles represent the experimental data. Color-coded regions designate the contributions of the 20 model terms to the stress function according to Fig. 1 multiplied by the weights from Table 2. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train data.

![](images/4f28bdabd48d70b34759279fce6f69ba38d87ee371514db528f42e4a49c64e9c.jpg)  
Fig. 6. Cortex data and special case of one-term models with $-24, -22, -20, -18$ terms. Nominal stress as a function of stretch or shear strain for the principal-stretch-based one-term model with $-24, -22, -20, -18$ terms, selected as the terms with the largest pressure contribution in Fig. 3 when trained with all three loading cases from the human cortex simultaneously. Circles represent the experimental data. Color-coded regions designate the $-24, -22, -20, -18$ model terms to the stress function according to Fig. 1. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train data.

neo Hooke, Blatz Ko, and Mooney Rivlin models all fail to explain the tension data with $R_{\mathrm{train}}^2$ values of 0.0000. Second, the neo Hooke, Blatz Ko, and Mooney Rivlin models are able to provide adequate fits for the cortex data in compression and shear with $R_{\mathrm{train}}^2$ values ranging from 0.7753 to 0.9444. Third, the one-term Ogden model from the fourth

column of Fig. 6 outperforms the neo Hooke, Blatz Ko, and Mooney Rivlin models for all three loading modes. Fourth, the shear moduli calculated from the weights was $2.1256\mathrm{kPa}$ , $2.1468\mathrm{kPa}$ , $2.1376\mathrm{kPa}$ , and $1.4010\mathrm{kPa}$ for the neo Hooke, Blatz Ko, Mooney Rivlin, and one-term Ogden model with the $-18$ term. The neo Hooke and Mooney

![](images/78c8ce0d4e6db67aa1de2b0153399299835e76692b955c532379e4d46e2bf579.jpg)  
Fig. 7. Cortex data and special cases of neo Hooke, Blatz Ko, Mooney Rivlin, and one-term Ogden models. Nominal stress as a function of stretch or shear strain for the principal-stretch-based models when trained with all three loading cases from the human cortex simultaneously. The neo Hooke model uses only the $+2$ term, the Blatz Ko the $-2$ term, the Mooney Rivlin the $-2$ and $+2$ terms, and the one-term Ogden the $-18$ term. Color-coded regions designate the $+2$ , $-2$ , $+2/ - 2$ , $-18$ model terms to the stress function according to Fig. 1 multiplied by the weights from Table 3. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train data.

Table 2 Cortex, basal ganglia, corona radiata, and corpus callosum models and parameters. Models and parameters are discovered for simultaneous training with tension, compression, and shear data using the principal-stretch-based constitutive artificial neural network with twenty nodes from Fig. 1. Summary of the weights $w_{k}$ , shear moduli $\mu$ calculated from Eq. (16), and goodness of fit $R^2$ for training in tension, compression, and shear.   

Table (repaired from HTML)

Column map:
- c1 = col1
- c2 = cortex
ten+com+shr
n = 15, 17, 35
[kPa]
- c3 = basal ganglia
ten+com+shr
n = 15, 15, 29
[kPa]
- c4 = corona radiata
ten+com+shr
n = 18, 18, 36
[kPa]
- c5 = corpus callosum
ten+com+shr
n = 19, 20, 39
[kPa]

- row 1: c1 = w1 ; c2 = 0.000127 ; c3 = 0.000000 ; c4 = 0.000189 ; c5 = 0.000227
- row 2: c1 = w2 ; c2 = 0.000128 ; c3 = 0.000000 ; c4 = 0.000252 ; c5 = 0.000199
- row 3: c1 = w3 ; c2 = 0.000292 ; c3 = 0.000097 ; c4 = 0.000307 ; c5 = 0.000164
- row 4: c1 = w4 ; c2 = 0.000507 ; c3 = 0.000229 ; c4 = 0.000350 ; c5 = 0.000120
- row 5: c1 = w5 ; c2 = 0.000781 ; c3 = 0.000355 ; c4 = 0.000378 ; c5 = 0.000068
- row 6: c1 = w6 ; c2 = 0.000991 ; c3 = 0.000472 ; c4 = 0.000386 ; c5 = 0.000015
- row 7: c1 = w7 ; c2 = 0.001132 ; c3 = 0.000576 ; c4 = 0.000370 ; c5 = 0.000010
- row 8: c1 = w8 ; c2 = 0.001200 ; c3 = 0.000670 ; c4 = 0.000326 ; c5 = 0.000005
- row 9: c1 = w9 ; c2 = 0.001196 ; c3 = 0.000748 ; c4 = 0.000248 ; c5 = 0.000005
- row 10: c1 = w10 ; c2 = 0.001120 ; c3 = 0.000802 ; c4 = 0.000132 ; c5 = 0.000005
- row 11: c1 = w11 ; c2 = 0.000978 ; c3 = 0.000827 ; c4 = 0.000018 ; c5 = 0.000005
- row 12: c1 = w12 ; c2 = 0.000779 ; c3 = 0.000852 ; c4 = 0.000012 ; c5 = 0.000004
- row 13: c1 = w13 ; c2 = 0.000583 ; c3 = 0.000847 ; c4 = 0.000006 ; c5 = 0.000003
- row 14: c1 = w14 ; c2 = 0.000382 ; c3 = 0.000800 ; c4 = 0.000001 ; c5 = 0.000002
- row 15: c1 = w15 ; c2 = 0.000239 ; c3 = 0.000711 ; c4 = 0.000000 ; c5 = 0.000000
- row 16: c1 = w16 ; c2 = 0.000235 ; c3 = 0.000399 ; c4 = 0.000000 ; c5 = 0.000000
- row 17: c1 = w17 ; c2 = 0.000244 ; c3 = 0.000179 ; c4 = 0.000000 ; c5 = 0.000000
- row 18: c1 = w18 ; c2 = 0.000265 ; c3 = 0.000004 ; c4 = 0.000000 ; c5 = 0.000000
- row 19: c1 = w19 ; c2 = 0.000826 ; c3 = 0.000000 ; c4 = 0.000000 ; c5 = 0.000000
- row 20: c1 = w20 ; c2 = 0.001594 ; c3 = 0.000000 ; c4 = 0.000000 ; c5 = 0.000000
- row 21: c1 = - ; c2 = μ = 1.4753 kPa ; c3 = μ = 0.6828 kPa ; c4 = μ = 0.6940 kPa ; c5 = μ = 0.2933 kPa
- row 22: c1 = Rt2 ; c2 = 0.9377 ; c3 = 0.9777 ; c4 = 0.9453 ; c5 = 0.9114
- row 23: c1 = Rc2 ; c2 = 0.9851 ; c3 = 0.9803 ; c4 = 0.9899 ; c5 = 0.9592
- row 24: c1 = Rs2 ; c2 = 0.9873 ; c3 = 0.9946 ; c4 = 0.9388 ; c5 = 0.9763


Rivlin shear moduli agree well with the values of $2.07\mathrm{kPa}$ and $2.08\mathrm{kPa}$ reported for the cortex with simultaneous fitting on all three loading modes [4].

Fig. 8 illustrates the effect of added L1 regularization in multi-mode training for the human cortex. The L1 penalty parameters are 10, 1, 0.1, and 0. First, the moderately penalized models with 1 and 0.1 provide a good fit for all three loading cases, with $R_{\mathrm{train}}^2$ ranging from 0.8774 for the penalty parameter of 1 in tension to 0.9917 for the penalty parameter of 0.1 in shear. Second, similar to the non-regularized multi-mode training in Figs. 3, 4, and 5, the red-type negative exponents dominate over the positive blue-type terms, especially with an increasing penalty parameter. Third, the largest L1 penalty parameter of 10 decreases the number of discovered terms the most, to only one, suggesting this model is over-regularized. The penalty parameter of 0.1 discovers 15 terms, five terms less than the non-regularized model, indicating that moderate L1 regularization successfully decreases the number of discovered terms.

Fig. 9 illustrates the effect of added L1 regularization in multi-mode training for the human cortex using 100 terms, from $\lambda_i^{-50}$ to $\lambda_i^{+50}$ , as compared to the 20 nodes in Fig. 8. The L1 penalty parameters are 10, 1, 0.1, and 0. First, the moderately penalized and unregularized models with $L1 = 1$ , 0.1, and 0 find that exponents less than $-30$ are not necessary to fit the data. Second, for penalty parameters of 0 and 0.1, the largest improvement in $R^2$ compared to the 20 term model is 0.0256 for tension with $L1 = 0$ . For penalty parameters of 1 and 10, the improvement in $R^2$ is much greater for the tension fits compared to Fig. 8 with a difference of 0.0999 for $L1 = 1$ and 0.6598 for $L1 = 10$ . Third, for the physically unreasonable penalty parameter of $L1 = 10$ , the model becomes over-regularized, similarly to that of Fig. 8. The goodness of fit decreases significantly for all three testing modes from the rightmost column of $L1 = 0$ with the largest decrease of 0.1350 for compression.

Fig. 10 compares the performance of the neo Hooke, Blatz Ko, Mooney Rivlin, and principal-stretch-based constitutive artificial neural network without and with L1 regularization. For comparison, we also include the invariant-based constitutive artificial neural network without and with L2 regularization [14]. The bars represent the means and standard deviations of the coefficients of determination $R^2$ across all four brain regions. The first three columns are the results of single-mode training on tension, compression, and shear with training on the

Table 3 Cortex special cases of neo Hooke, Blatz Ko, Mooney Rivlin, and one-term Ogden models and parameters. Cortex parameters discovered for simultaneous training with tension, compression, and shear data. Summary of the non-zero weights, shear moduli $\mu$ , and goodness of fit $R^2$ for the training data.   

Table (repaired from HTML)

Column map:
- c1 = col1
- c2 = neo Hooke
ten+com+shr
n = 15, 17, 35
- c3 = Blatz Ko
ten+com+shr
n = 15, 17, 35
- c4 = Mooney Rivlin
ten+com+shr
n = 15, 17, 35
- c5 = Ogden α = -24
ten+com+shr
n = 15, 17, 35
- c6 = Ogden α = -22
ten+com+shr
n = 15, 17, 35
- c7 = Ogden α = -20
ten+com+shr
n = 15, 17, 35
- c8 = Ogden α = -18
ten+com+shr
n = 15, 17, 35

- row 1: c1 = - ; c2 = cortex ; c3 = cortex ; c4 = cortex ; c5 = cortex ; c6 = cortex ; c7 = cortex ; c8 = cortex
- row 2: c1 = - ; c2 = [kPa] ; c3 = [kPa] ; c4 = [kPa] ; c5 = [kPa] ; c6 = [kPa] ; c7 = [kPa] ; c8 = [kPa]
- row 3: c1 = w4 ; c2 = - ; c3 = - ; c4 = - ; c5 = 0.003574 ; c6 = - ; c7 = - ; c8 = -
- row 4: c1 = w5 ; c2 = - ; c3 = - ; c4 = - ; c5 = - ; c6 = 0.005426 ; c7 = - ; c8 = -
- row 5: c1 = w6 ; c2 = - ; c3 = - ; c4 = - ; c5 = - ; c6 = - ; c7 = 0.006632 ; c8 = -
- row 6: c1 = w7 ; c2 = - ; c3 = - ; c4 = - ; c5 = - ; c6 = - ; c7 = - ; c8 = 0.008648
- row 7: c1 = w15 ; c2 = - ; c3 = 1.073379 ; c4 = 1.066600 ; c5 = - ; c6 = - ; c7 = - ; c8 = -
- row 8: c1 = w16 ; c2 = 1.062813 ; c3 = - ; c4 = 0.002222 ; c5 = - ; c6 = - ; c7 = - ; c8 = -
- row 9: c1 = - ; c2 = μ=2.1256 kPa ; c3 = μ=2.1468 kPa ; c4 = μ=2.1376 kPa ; c5 = μ=1.0294 kPa ; c6 = μ=1.3130 kPa ; c7 = μ=1.3263 kPa ; c8 = μ=1.4010 kPa
- row 10: c1 = Rt2 ; c2 = 0.0000 ; c3 = 0.0000 ; c4 = 0.0000 ; c5 = 0.6583 ; c6 = 0.8941 ; c7 = 0.8909 ; c8 = 0.9123
- row 11: c1 = Rc2 ; c2 = 0.7753 ; c3 = 0.8670 ; c4 = 0.8636 ; c5 = 0.9646 ; c6 = 0.9750 ; c7 = 0.9921 ; c8 = 0.9858
- row 12: c1 = Rs2 ; c2 = 0.9455 ; c3 = 0.9442 ; c4 = 0.9448 ; c5 = 0.9887 ; c6 = 0.9945 ; c7 = 0.9929 ; c8 = 0.9871


![](images/597775b5deca79ba819be99fce74c55fbea9d23e32cafe1f305a4076fe2aab17.jpg)  
Fig. 8. Effect of L1 regularization for varying penalty parameters. Nominal stress as a function of stretch or shear strain for the principal-stretch-based constitutive artificial neural network with one hidden layer and twenty nodes from Fig. 1. L1 regularization is added to the loss function with regularization coefficients of 10, 1, 0.1, and 0. Training with tension, compression, shear data from the human cortex simultaneously. Circles represent the experimental data. Color-coded regions designate the contributions of the 20 model terms to the stress function according to Fig. 1. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train data.

diagonal and testing on the off-diagonal. The last column is the result of multi-mode training on all three loading modes simultaneously. First, both principal-stretch-based networks outperform both invariant-based networks for tension in multi-mode training and in all cases except for tension and shear predictions with tension training where the error bars are still within the same range. For multi-mode training in tension, the $R^2$ values more than double. Notably, the principal-stretch-based models with and without L1 regularization are the only models capable of predicting tension from compression training. Second, regularization improves generalization regardless of whether the network is invariant-based or principal-stretch-based. The L2 penalty parameter was 0.001 for the invariant-based model, and the L1 penalty parameter was 1 for the principal-stretch-based model. Both L1 and L2 regularized networks produced better fits than their non-regularized counterparts for shear testing with compression training. Notably, the L1-regularized principal-stretch-based network also performed better than its non-regularized counterpart for the tension data with compression training.

Third, the neo Hooke, Blatz Ko, and Mooney Rivlin models showed similar results to each other and to both invariant-based networks. Compared to both principal-stretch-based networks, however, these special cases did not perform as well for the tension fit with multi-mode training, compression fit with tension or shear training, and tension fit with compression training. Finally, we conclude that both principal-stretch-based networks provide the best fit across all three loading modes and all four brain regions with multi-mode training. Similarly to the invariant-based model, we notice that the principal-stretch-based networks consistently show high $R^2$ values and low standard deviations across the shear row, indicating that shear is the best experiment to fit and predict with. For single-mode training, the most informative test for the non-regularized principal-stretch-based network is the shear test with the largest $R^2$ values across all three loading modes. Interestingly, for the L1 regularized principal-stretch-based network, compression is the most informative test. Taken together, the principal-stretch-based network outperforms the invariant-based network in seven cases, does

![](images/767f2e0e8e2a5f6ab0376f8f2e85d24271fcd98370daa4e4a01451dc0c3a6630.jpg)  
Fig. 9. Effect of L1 regularization for a 100 term network. Nominal stress as a function of stretch or shear strain for the principal-stretch-based constitutive artificial neural network with one hidden layer and one hundred nodes from $\lambda_l^{-50}$ to $\lambda_l^{+50}$ . L1 regularization is added to the loss function with regularization coefficients of 10, 1, 0.1, and 0. Training with tension, compression, shear data from the human cortex simultaneously. Circles represent the experimental data. Color-coded regions designate the contributions of the 100 model terms to the stress function, an expansion of the terms listed in Fig. 1. Coefficients of determination $\mathbb{R}^2$ indicate goodness of fit for train data.

![](images/ccf337479c7251bfa74e0e47c06feb2c3dc422896e35dd9765bb6b70a4c31afc.jpg)  
Fig. 10. Goodness of fit for all seven models. Mean $\mathbb{R}^2$ and standard deviation for the four brain regions for each model, invariant-based constitutive artificial neural network without and with L2 regularization, neo Hooke, Blatz Ko, Mooney Rivlin, and principal-stretch-based constitutive artificial neural network without and with L1 regularization. The neo Hooke, Blatz Ko, and Mooney Rivlin models represent special cases of the principal-stretch-based constitutive artificial neural network with $+2$ , $-2$ , $+2/-2$ . Rows correspond to tension, compression, and shear data.

equally as well in two cases, and does slightly worse in three. For single- or multi-mode training, the principal-stretch-based constitutive artificial neural network is clearly the best choice of model.

# 4. Discussion

The constitutive behavior of the human brain is highly complex, nonlinear, tension-compression asymmetric, and heterogeneous [6,27].

Recent studies have shown that the classical principal-stretch-based Ogden model [15], initially developed for rubber, characterizes these features better than traditional invariant-based models [28]. However, because of its exponential nature, the general Ogden model is cumbersome to fit to experimental data [5]. Instead, most practical applications use only a limited subset of the Ogden model by either fixing its exponent [29], the number of terms [17,22], or both [21]. The full potential of Ogden-type modeling remains yet to be explored.

Constitutive artificial neural networks [11] are a powerful new technology to integrate existing constitutive models into a neural network. As such, they harness the power of modern gradient-based optimizers that can robustly handle thousands of parameters [12]. We have recently prototyped this approach for an invariant-based neural network [14] and demonstrated that the network can autonomously discover the best constitutive model and parameters from a wide variety of existing models and combinations thereof [30]. Here we ask whether we can expand the concept of constitutive artificial neural network modeling to principal-stretch-based models and, if so, how these networks perform compared to invariant-based networks.

Principal-stretch-based constitutive artificial neural networks outperform invariant-based ones for human brain. After several preliminary studies, we selected a principal-stretch-based neural network with 20 Ogden-type terms [15] and exponents ranging from $-30$ to $+10$ in increments of two. For example, Fig. 9 with 100 Ogden-type terms shows that training did not activate terms with exponents less than $-30$ for penalty parameters of 1 or less. For these 100 node networks, the improvement in the goodness of fit $R^2$ is small compared to the 20 node networks. From a wide variety of similar parametric studies, we conclude that networks with more Ogden-type terms, a broader range of exponents, or narrower increments activated similar terms as the 20-term Ogden network and did not significantly alter our findings. When trained on all three loading modes, tension, compression, and shear [4], and averaged across the four brain regions, the principal-stretch-based network more than doubles the goodness of fit $R^2$ for tension and improves the compression fit compared to the invariant-based network [14], bringing the $R^2$ value close to the desired value of one for all loading modes. Additionally, for single-mode training in tension, compression, or shear, the principal-stretch-based network improves or nearly equals the fits across all loading modes compared to the invariant-based network. This agrees well with previous studies on brain tissue, in which the principal-stretch-based hyperfoam and Ogden models outperformed the invariant-based polynomial model [28]. In further support of Ogden type models, a study on brain and fat tissues found that only principal-stretch-based models were able to capture the characteristic behavior under combined stretch and shear, while classical invariant-based models failed to accurately capture the effects of combined loading [21].

Low exponent Ogden-type models are not flexible enough to capture the pronounced tension-compression asymmetry in brain tissue. Popular constitutive models for fitting brain tissue data include the neo Hooke [23], Blatz Ko [24], and Mooney Rivlin [25,26] models. The neo Hooke model uses a one-term Ogden model with an exponent of $+2$ , the Blatz Ko uses a one-term model with exponent $-2$ , and the Mooney Rivlin uses a two-term model with exponents $-2$ and $+2$ . For single-mode training, compared to our twenty-term Ogden model, these low exponent models perform poorly at predicting tension behavior from compression data and vice versa. For multi-mode training with all three loading modes used in the training set, these low exponent models do not provide adequate fits in tension and are slightly worse in compression compared to the full principal-stretch-based constitutive artificial neural network. This poor performance becomes clear when comparing our twenty activation functions in Fig. 2, where positive exponents $\alpha$ are associated with a stiffer behavior in tension than in compression and therefore not adequate for brain tissue. Negative exponents $\alpha$ are generally associated with a stiffer behavior in compression than in tension, but for the small stretch ranges, $0.9 \leq \lambda \leq 1.1$ , used in this study, large $\alpha$ values are necessary to translate into sufficient tension-compression asymmetry. This explains why our method in Figs. 4, 5, 6, and 8 consistently discovers orange-colored terms, which are associated with exponents of $\alpha = -18$ to $-24$ . For example, the L1 regularized discovery with a penalty parameter of 0.1 in Fig. 8 suggests that, if we had to select only one Ogden term, we would select the $\alpha = -22$ term,

$$
\psi = - \frac {1}{2 2} \mu [ \lambda_ {1} ^ {- 2 2} + \lambda_ {2} ^ {- 2 2} + \lambda_ {3} ^ {- 2 2} - 3 ],
$$

to best explain the tension, compression, and shear data for the human cortex. These observations agree well with the initial analysis of the brain data [4], in which a principal-stretch-based one-term Ogden model outperformed the classical neo Hooke, Mooney Rivlin, Demiray, and Gent models, and the exponents were consistently negative in the range of $\alpha = -19$ to $-25$ [6].

Combined tension, compression, and shear data provide the most informative training data. Similarly to previous results from invariant-based neural networks [12], having all three loading modes in the training dataset for the principal-stretch-based network allows for the best model performance across all modes. Interestingly, the principal-stretch-based network without L1 regularization provides nearly as good a fit across all loading modes with just training on shear data. So, if we can only do a single experiment, for example because we want to limit post mortem time or have only limited availability of human brain tissue [6], our results indicate that shear is the most informative. Of course, if we desire the highest accuracy across all loading modes, training simultaneously on tension, compression, and shear data [4] is generally the best option.

Limitations and future work. First, our observations confirm the findings of the initial manuscript in which the brain tissue data were collected and fit to a number of pre-selected models [4]: Tension experiments on ultrasoft tissue are inevitably challenging. To mount the samples into the triaxial testing device, little tissue cubes have to be glued to the holder, which could induce large inhomogeneities, especially when sample dimensions are small [6]. As a result, the measured stresses are like greater than the simulated stresses that assume a homogeneous stiffness across the sample [6]. Although recent studies suggest that these edge effects are very localized while the large bulk of the sample deforms homogeneously [31], we can and should numerically probe the effect of heterogeneities through finite element analyses [32]. Second, the current data were recorded at physiologically low loading rates [4]. It would be interesting to investigate loading rate sensitivity more rigorously to discover models and parameters for loading rates that are comparable to traumatic brain injury [20,33,34]. Third, following most approaches in the literature, our current loss functions (21) and (22) minimize the absolute error in the Piola stress, $\| P(F_i) - \hat{P}_i\|^2$ . In the future, we will use the relative error, $\| (P(F_i) - \hat{P}_i) / \hat{P}_i\|^2$ , instead to avoid bias with respect to the stress measure selection [35]. Fourth, the probably most important limitation and lesson from this study is that our method tends to discover Ogden terms with exponents that are relatively close to one another. While our new principal-stretch-based network generally provides a better fit than our previous invariant-based network [14], the proximity of the activated terms suggests that choosing similar functional forms, $\psi = \sum_{k=1}^{n}\mu_k / \alpha_k\sum_{i=1}^{3}[\lambda_i^{\alpha_k} - 1]$ , as in the classical Ogden model [15] might not be ideal. Instead, we are currently investigating a generalization of Eq. (10), $\psi = \sum_{i=1}^{3}w(\lambda_i)$ , in the spirit of the Valanis Landel model [36], inspired by the general idea that the neural network would autonomously discover the best functional forms for the function $w(\lambda_i)$ [37].

# 5. Conclusion

Principal-stretch-based models hold great promise to explain and predict the non-linear, tension-compression asymmetric behavior of soft biological tissues. However, the most prominent principal-stretch based model, the Ogden model, is cumbersome to calibrate because of its exponential nature. As a result, most existing Ogden-type models only represent a very small subset of possible models by a priori fixing the exponent, the number of terms, or both. Yet, the full potential of Ogden-type models remains underexplored. Here we propose a novel strategy to investigate principal-stretch-based constitutive modeling and embed the model into a constitutive artificial neural network to simultaneously discover both the relevant exponential terms and

parameters that best describe experimental data. Rather than using a classical optimization approach, we harness the power of robust and efficient gradient-based adaptive optimizers developed for deep learning and train and test the network on human brain data. Our new principal-stretch-based network shows significant improvement over a recent invariant-based network at simultaneously training and testing on tension, compression, and shear data of gray and white matter tissue. When supplemented with L1 regularization, it tends to generalize better across all brain regions than the non-regularized network. Compared to other classical one-term models like the neo Hooke, Blatz Ko, and Mooney Rivlin models, our principal-stretch based network is able to discover the best model and parameters out of a possible combination of more than a million models, making it orders of magnitude more flexible to characterize the complex nonlinear, tension-compression asymmetric, ultrasoft behavior of human brain tissue. Taken together, our new principal-stretch-based constitutive artificial neural network autonomously discovers an optimal subclass of Ogden terms, their best parameters, and the best experiments for human brain tissue, making it a powerful tool for soft tissue modeling.

# Declaration of competing interest

The authors declare the following financial interests/personal relationships which may be considered as potential competing interests.

# Data availability

Our source code, data, and examples are available at https://github. com/LivingMatterLab/CANN.

# Acknowledgments

We thank Angela Mihai and Alain Goriely for constructive discussions and feedback. This work was supported by a NSF Graduate Research Fellowship, United States to Sarah R. St. Pierre, a DAAD Fellowship, United States to Kevin Linka, and by the Stanford School of Engineering, United States Covid-19 Research and Assistance Fund and Stanford Bio-X IIP, United States seed grant to Ellen Kuhl.

# Ethical statement

No animals or human subjects were used in this study. All data were taken from the literature: Budday S, Sommer G, Birkl C, Langkammer C, Hayback J, Kohnert J, Bauer M, Paulsen F, Steinmann P, Kuhl E, Holzapfel GA. Mechanical characterization of human brain tissue. Acta Biomater. 48 (2017) 319-340.

# References

[1] A. Goriely, M.G.D. Geers, G.A. Holzapfel, J. Jayamohan, A. Jerusalem, S. Sivaloganathan, W. Squier, J.A.W. van Dommelen, S. Waters, E. Kuhl, Mechanics of the brain: Perspectives, challenges, and opportunities, Biomech. Model. Mechanobiol. 14 (2015) 931–965, http://dx.doi.org/10.1007/s10237-015-0662-4.   
[2] G. Holzapfel, Nonlinear Solid Mechanics: A Continuum Approach for Engineering, Wiley, 2000, http://dx.doi.org/10.1023/A:1020843529530.   
[3] W. Zhao, B. Choate, S. Ji, Material properties of the brain in injury-relevant conditions-Experiments and computational modeling, J. Mech. Behav. Biomed. Mater. 80 (2018) 222-234, http://dx.doi.org/10.1016/j.jmbbm.2018.02.005.   
[4] S. Budday, G. Sommer, C. Birkl, C. Langkammer, J. Haybaeck, J. Kohnert, M. Bauer, F. Paulsen, P. Steinmann, E. Kuhl, G.A. Holzapfel, Mechanical characterization of human brain tissue, Acta Biomater. 48 (2017) 319-340, http://dx.doi.org/10.1016/j.actbio.2016.10.036.   
[5] L.A. Mihai, S. Budday, G.A. Holzapfel, E. Kuhl, A. Goriely, A family of hyperelastic models for human brain tissue, J. Mech. Phys. Solids 106 (2017) 60-79, http://dx.doi.org/10.1016/j.jmps.2017.05.015.   
[6] S. Budday, T.C. Ovaert, G.A. Holzapfel, P. Steinmann, E. Kuhl, Fifty shades of brain: a review on the mechanical testing and modeling of brain tissue, Arch. Comput. Methods Eng. 27 (2020) 1187-1230, http://dx.doi.org/10.1007/s11831-019-09352-w.

[7] B. Rashid, M. Destrade, M.D. Gilchrist, Mechanical characterization of brain tissue in tension at dynamic strain rates, J. Mech. Behav. Biomed. Mater. 33 (2014) 43-54, http://dx.doi.org/10.1016/j.jmbbm.2012.07.015.   
[8] B. Rashid, M. Destrade, M.D. Gilchrist, Mechanical characterization of brain tissue in tension at dynamic strain rates, J. Mech. Behav. Biomed. Mater. 10 (2012) 23-38, http://dx.doi.org/10.1016/j.jmbbm.2012.01.022.   
[9] B. Rashid, M. Destrade, M.D. Gilchrist, Mechanical characterization of brain tissue in simple shear at dynamic strain rates, J. Mech. Behav. Biomed. Mater. 28 (2013) 71-85, http://dx.doi.org/10.1016/j.jmbbm.2013.07.017.   
[10] S. Budday, R. Nay, R. de Rooij, P. Steinmann, T. Wyrobek, T.C. Ovaert, E. Kuhl, Mechanical properties of gray and white matter brain tissue by indentation, J. Mech. Behav. Biomed. Mater. 46 (2015) 318-330, http://dx.doi.org/10.1016/j.jmbbm.2015.02.024.   
[11] K. Linka, M. Hillgärtner, K.P. Abdolazizi, R.C. Aydin, M. Itskov, C.J. Cyron, Constitutive artificial neural networks: A fast and general approach to predictive data-driven constitutive modeling by deep learning, J. Comput. Phys. 429 (2021) 110010, http://dx.doi.org/10.1016/j.jcp.2020.110010.   
[12] K. Linka, E. Kuhl, A new family of constitutive artificial neural networks towards automated model discovery, Comput. Methods Appl. Mech. Engrg. 403 (2023) 115731, http://dx.doi.org/10.1016/j.cma.2022.115731.   
[13] F. As'ad, P. Avery, C. Farhat, A mechanics-informed artificial neural network approach in data-driven constitutive modeling, Internat. J. Numer. Methods Engrg. 123 (2022) 2738-2759, http://dx.doi.org/10.1002/nme.6957.   
[14] K. Linka, S.R. St. Pierre, E. Kuhl, Automated model discovery for human brain using constitutive artificial neural networks, Acta Biomater. 160 (2023) 134-151, http://dx.doi.org/10.1016/j.actbio.2023.01.055.   
[15] R.W. Ogden, Large deformation isotropic elasticity-on the correlation of theory and experiment for incompressible rubberlike solids, Proc. R. Soc. Lond. Ser. A Math. Phys. Eng. Sci. 326 (1972) 565-584, http://dx.doi.org/10.1098/rspa.1972.0026.   
[16] R.W. Ogden, Non-Linear Elastic Deformations, SEllis Harwood Ltd., Chichester, England, 1984, http://dx.doi.org/10.1007/978-3-319-16342-0.   
[17] M.J. Lohr, G.P. Sugerman, S. Kakaletsis, E. Lejeune, M.K. Rausch, An introduction to the Ogden model in biomechanics: benefits, implementation tools and limitations, Phil. Trans. R. Soc. A 380 (2022) 20210365, http://dx.doi.org/10.1098/rsta.2021.0365.   
[18] K. Miller, K. Chinzei, Mechanical properties of brain tissue in tension, J. Biomech. 35 (2002) 483-490, http://dx.doi.org/10.1016/S0021-9290(01)00234-2.   
[19] M.T. Prange, S.S. Margulies, Regional, directional, and age-dependent properties of the brain undergoing large deformation, J. Biomech. Eng. 124 (2002) 244-252, http://dx.doi.org/10.1115/1.1449907.   
[20] G. Franceschini, D. Bigoni, P. Regitnig, G.A. Holzapfel, Brain tissue deforms similarly to filled elastomers and follows consolidation theory, J. Mech. Phys. Solids 54 (2006) 2592-2620, http://dx.doi.org/10.1016/j.jmps.2006.05.004.   
[21] L.A. Mihai, L. Chin, P.A. Janmey, A. Gorielly, A comparison of hyperelastic constitutive models applicable to brain and fat tissues, J. R. Soc. Interface 12 (2015) 20150486, http://dx.doi.org/10.1098/rsif.2015.0486.   
[22] R.W. Ogden, G. Saccomandi, I. Sgura, Fitting hyperelastic models to experimental data, Comput. Mech. 34 (2004) 484-502, http://dx.doi.org/10.1007/s00466-004-0593-y.   
[23] L. Treloar, Stresses and birefringence in rubber subjected to general homogeneous strain, Proc. Math. Phys. Soc. (1926-1948) 60 (1948) 135, http://dx.doi.org/10.1088/0959-5309/60/2/303.   
[24] P.J. Blatz, W.L. Ko, Application of finite elastic theory to the deformation of rubbery materials, Trans. Soc. Rheol. 6 (1962) 223-252, http://dx.doi.org/10.1122/1.548937.   
[25] M. Mooney, A theory of large elastic deformation, J. Appl. Phys. 11 (1940) 582-592, http://dx.doi.org/10.1063/1.1712836.   
[26] R.S. Rivlin, Large elastic deformations of isotropic materials IV. Further developments of the general theory, Philos. Trans. R. Soc. Lond. Ser. A 241 (1948) 379-397, http://dx.doi.org/10.1098/rsta.1948.0024.   
[27] J. Weickenmeier, R. de Rooij, S. Budday, P. Steinmann, T.C. Ovaert, E. Kuhl, Brain stiffness increases with myelin content, Acta Biomater. 42 (2016) 265-272, http://dx.doi.org/10.1016/j.actbio.2016.07.040.   
[28] R. Moran, J.H. Smith, J.J. Garcia, Fitted hyperelastic parameters for human brain tissue from reported tension, compression, and shear tests, J. Biomech. 47 (2014) 3762-3766, http://dx.doi.org/10.1016/j.jbiomech.2014.09.030.   
[29] O.H. Yeoh, On the Ogden strain-energy function, Rubber Chem. Technol. 70 (1997) 175-182, http://dx.doi.org/10.5254/1.3538422.   
[30] K. Linka, A. Buganza Tepole, G.A. Holzapfel, E. Kuhl, Automated model discovery for skin: Discovering the best model, data, and experiment, Comput. Methods Appl. Mech. Engrg. (2023) http://dx.doi.org/10.1101/2022.12.19.520979.   
[31] M. Destrade, M.D. Gilchrist, J.G. Murphy, B. Rashid, G. Saccomandi, Extreme softness of brain matter in simple shear, Int. J. Non-Linear Mech. 75 (2015) 54–58, http://dx.doi.org/10.1016/j.ijnonlinmec.2015.02.014.   
[32] G.Z. Voyiadjis, A. Samadi-Dooki, Hyperelastic modeling of the human brain tissue: Effects of no-slip boundary condition and compressibility on the uniaxial deformation, J. Mech. Behav. Biomed. Mater. 83 (2018) 63-78, http://dx.doi.org/10.1016/j.jmbbm.2018.04.011.

[33] J. Faber, J. Hinrichsen, A. Greiner, N. Reiter, S. Budday, Tissue-scale biomechanical testing of brain tissue for the calibration of nonlinear material models, Curr. Protoc. 2 (2022) e381, http://dx.doi.org/10.1002/cpzl.381.   
[34] F. Patterson, O. AbuOmar, M. Jones, K. Tansey, R.K. Prabhu, Data mining the effects of testing conditions and specimen properties on brain biomechanics, Int. Biomech. 6 (2019) 34-46, http://dx.doi.org/10.1080/23335432.2019.1621206.   
[35] M. Destrade, M.D. Gilchrist, I. Sgura, Methodical fitting for mathematical models of rubber-like materials, Proc. R. Soc. Lond. Ser. A Math. Phys. Eng. Sci. 473 (2017) 20160811, http://dx.doi.org/10.1098/rspa.2016.0811.

[36] K.C. Valanis, R.F. Landel, The strain-energy function of a hyperelastic material in terms of the extension ratios, J. Appl. Phys. 38 (1967) 2997-3002, http://dx.doi.org/10.1063/1.1710039.   
[37] K.C. Valanis, The Valanis-Landel strain energy function elasticity of incompressible and compressible rubber-like materials, Int. J. Solids Struct. 238 (2022) 111271, http://dx.doi.org/10.1016/j.ijsolstr.2021.111271.