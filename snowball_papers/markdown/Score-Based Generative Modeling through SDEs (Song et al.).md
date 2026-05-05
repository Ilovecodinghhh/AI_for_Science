# SCORE-BASED GENERATIVE MODELING THROUGH STOCHASTIC DIFFERENTIAL EQUATIONS

Yang Song˚   
Stanford University   
yangsong@cs.stanford.edu

Jascha Sohl-Dickstein Google Brain jaschasd@google.com

Diederik P. Kingma Google Brain durk@google.com

Abhishek Kumar Google Brain abhishk@google.com

Stefano Ermon   
Stanford University   
ermon@cs.stanford.edu   
Ben Poole   
Google Brain   
pooleb@google.com

# ABSTRACT

Creating noise from data is easy; creating data from noise is generative modeling. We present a stochastic differential equation (SDE) that smoothly transforms a complex data distribution to a known prior distribution by slowly injecting noise, and a corresponding reverse-time SDE that transforms the prior distribution back into the data distribution by slowly removing the noise. Crucially, the reverse-time SDE depends only on the time-dependent gradient field (a.k.a., score) of the perturbed data distribution. By leveraging advances in score-based generative modeling, we can accurately estimate these scores with neural networks, and use numerical SDE solvers to generate samples. We show that this framework encapsulates previous approaches in score-based generative modeling and diffusion probabilistic modeling, allowing for new sampling procedures and new modeling capabilities. In particular, we introduce a predictor-corrector framework to correct errors in the evolution of the discretized reverse-time SDE. We also derive an equivalent neural ODE that samples from the same distribution as the SDE, but additionally enables exact likelihood computation, and improved sampling efficiency. In addition, we provide a new way to solve inverse problems with score-based models, as demonstrated with experiments on class-conditional generation, image inpainting, and colorization. Combined with multiple architectural improvements, we achieve record-breaking performance for unconditional image generation on CIFAR-10 with an Inception score of 9.89 and FID of 2.20, a competitive likelihood of 2.99 bits/dim, and demonstrate high fidelity generation of $1 0 2 4 \times 1 0 2 4$ images for the first time from a score-based generative model.

# 1 INTRODUCTION

Two successful classes of probabilistic generative models involve sequentially corrupting training data with slowly increasing noise, and then learning to reverse this corruption in order to form a generative model of the data. Score matching with Langevin dynamics (SMLD) (Song & Ermon, 2019) estimates the score (i.e., the gradient of the log probability density with respect to data) at each noise scale, and then uses Langevin dynamics to sample from a sequence of decreasing noise scales during generation. Denoising diffusion probabilistic modeling (DDPM) (Sohl-Dickstein et al., 2015; Ho et al., 2020) trains a sequence of probabilistic models to reverse each step of the noise corruption, using knowledge of the functional form of the reverse distributions to make training tractable. For continuous state spaces, the DDPM training objective implicitly computes scores at each noise scale. We therefore refer to these two model classes together as score-based generative models.

Score-based generative models, and related techniques (Bordes et al., 2017; Goyal et al., 2017; Du & Mordatch, 2019), have proven effective at generation of images (Song & Ermon, 2019; 2020; Ho et al., 2020), audio (Chen et al., 2020; Kong et al., 2020), graphs (Niu et al., 2020), and shapes (Cai et al., 2020). To enable new sampling methods and further extend the capabilities of score-based generative models, we propose a unified framework that generalizes previous approaches through the lens of stochastic differential equations (SDEs).

![](images/b9b76ab6e5272391773279fb8d61d60811a9d4b6160a5a0995d1c156a1473490.jpg)  
Figure 1: Solving a reversetime SDE yields a score-based generative model. Transforming data to a simple noise distribution can be accomplished with a continuous-time SDE. This SDE can be reversed if we know the score of the distribution at each intermediate time step, $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ .

Specifically, instead of perturbing data with a finite number of noise distributions, we consider a continuum of distributions that evolve over time according to a diffusion process. This process progressively diffuses a data point into random noise, and is given by a prescribed SDE that does not depend on the data and has no trainable parameters. By reversing this process, we can smoothly mold random noise into data for sample generation. Crucially, this reverse process satisfies a reverse-time SDE (Anderson, 1982), which can be derived from the forward SDE given the score of the marginal probability densities as a function of time. We can therefore approximate the reverse-time SDE by training a time-dependent neural network to estimate the scores, and then produce samples using numerical SDE solvers. Our key idea is summarized in Fig. 1.

Our proposed framework has several theoretical and practical contributions:

Flexible sampling and likelihood computation: We can employ any general-purpose SDE solver to integrate the reverse-time SDE for sampling. In addition, we propose two special methods not viable for general SDEs: (i) Predictor-Corrector (PC) samplers that combine numerical SDE solvers with score-based MCMC approaches, such as Langevin MCMC (Parisi, 1981) and HMC (Neal et al., 2011); and (ii) deterministic samplers based on the probability flow ordinary differential equation (ODE). The former unifies and improves over existing sampling methods for score-based models. The latter allows for fast adaptive sampling via black-box ODE solvers, flexible data manipulation via latent codes, a uniquely identifiable encoding, and notably, exact likelihood computation.

Controllable generation: We can modulate the generation process by conditioning on information not available during training, because the conditional reverse-time SDE can be efficiently estimated from unconditional scores. This enables applications such as class-conditional generation, image inpainting, colorization and other inverse problems, all achievable using a single unconditional score-based model without re-training.

Unified framework: Our framework provides a unified way to explore and tune various SDEs for improving score-based generative models. The methods of SMLD and DDPM can be amalgamated into our framework as discretizations of two separate SDEs. Although DDPM (Ho et al., 2020) was recently reported to achieve higher sample quality than SMLD (Song & Ermon, 2019; 2020), we show that with better architectures and new sampling algorithms allowed by our framework, the latter can catch up—it achieves new state-of-the-art Inception score (9.89) and FID score (2.20) on CIFAR-10, as well as high-fidelity generation of $1 0 2 4 \times 1 0 2 4$ images for the first time from a score-based model. In addition, we propose a new SDE under our framework that achieves a likelihood value of 2.99 bits/dim on uniformly dequantized CIFAR-10 images, setting a new record on this task.

# 2 BACKGROUND

# 2.1 DENOISING SCORE MATCHING WITH LANGEVIN DYNAMICS (SMLD)

Let $p _ { \sigma } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) : = \mathcal { N } ( \tilde { \mathbf { x } } ; \mathbf { x } , \sigma ^ { 2 } \mathbf { I } )$ be a perturbation kernel, and $p _ { \sigma } ( \tilde { \mathbf { x } } ) : = \int p _ { \mathrm { d a t a } } ( \mathbf { x } ) p _ { \sigma } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \mathrm { d } \mathbf { x }$ , where $p _ { \mathrm { d a t a } } ( \mathbf { x } )$ denotes the data distribution. Consider a sequence of positive noise scales $\sigma _ { \mathrm { m i n } } = \sigma _ { 1 } <$ $\sigma _ { 2 } < \cdots < \sigma _ { N } = \sigma _ { \mathrm { m a x } }$ . Typically, $\sigma _ { \mathrm { m i n } }$ is small enough such that $p _ { \sigma _ { \mathrm { m i n } } } ( \mathbf { x } ) \approx p _ { \mathrm { d a t a } } ( \mathbf { x } )$ , and $\sigma _ { \mathrm { m a x } }$ is

large enough such that $p _ { \sigma _ { \mathrm { m a x } } } ( \mathbf { x } ) \approx \mathcal { N } ( \mathbf { x } ; \mathbf { 0 } , \sigma _ { \mathrm { m a x } } ^ { 2 } \mathbf { I } )$ . Song & Ermon (2019) propose to train a Noise Conditional Score Network (NCSN), denoted by $\mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , \sigma )$ , with a weighted sum of denoising score matching (Vincent, 2011) objectives:

$$
\theta ^ { * } = \underset { \theta } { \arg \operatorname* { m i n } } \sum _ { i = 1 } ^ { N } \sigma _ { i } ^ { 2 } \mathbb { E } _ { p _ { \mathrm { d a t a } } ( \mathbf { x } ) } \mathbb { E } _ { p _ { \sigma _ { i } } ( \tilde { \mathbf { x } } | \mathbf { x } ) } \big [ \left. \mathbf { s } _ { \theta } ( \tilde { \mathbf { x } } , \sigma _ { i } ) - \boldsymbol { \nabla } _ { \tilde { \mathbf { x } } } \log p _ { \sigma _ { i } } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \right. _ { 2 } ^ { 2 } \big ] .
$$

Given sufficient data and model capacity, the optimal score-based model $\mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } , \sigma )$ matches $\nabla _ { \mathbf { x } } \log p _ { \sigma } ( \mathbf { x } )$ almost everywhere for $\dot { \sigma _ { } } \in \{ \dot { \sigma _ { i } } \} _ { i = 1 } ^ { N }$ . For sampling, Song & Ermon (2019) run $M$ steps of Langevin MCMC to get a sample for each $p _ { \sigma _ { i } } ( \mathbf { x } )$ sequentially:

$$
\begin{array} { r } { { \bf x } _ { i } ^ { m } = { \bf x } _ { i } ^ { m - 1 } + \epsilon _ { i } { \bf s } _ { \theta ^ { * } } ( { \bf x } _ { i } ^ { m - 1 } , \sigma _ { i } ) + \sqrt { 2 \epsilon _ { i } } { \bf z } _ { i } ^ { m } , \quad m = 1 , 2 , \cdots , M , } \end{array}
$$

where $\epsilon _ { i } > 0$ is the step size, and $\mathbf { z } _ { i } ^ { m }$ is standard normal. The above is repeated for $i = N , N -$ $1 , \cdots , 1$ in turn with $\mathbf { x } _ { N } ^ { 0 } \sim \mathcal { N } ( \mathbf { x } \mid \mathbf { 0 } , \sigma _ { \operatorname* { m a x } } ^ { 2 } \mathbf { I } )$ and $\mathbf { x } _ { i } ^ { 0 } = \mathbf { x } _ { i + 1 } ^ { M }$ when $i < N$ . As $M \to \infty$ and $\epsilon _ { i } \to 0$ for all $i$ , $\mathbf { x } _ { 1 } ^ { M }$ becomes an exact sample from $p _ { \sigma _ { \mathrm { m i n } } } ( \mathbf { x } ) \approx p _ { \mathrm { d a t a } } ( \mathbf { x } )$ under some regularity conditions.

# 2.2 DENOISING DIFFUSION PROBABILISTIC MODELS (DDPM)

Sohl-Dickstein et al. (2015); Ho et al. (2020) consider a sequence of positive noise scales $0 < \beta _ { 1 } , \beta _ { 2 } , \cdot \cdot \cdot , \beta _ { N } < 1$ . For each training data point $\mathbf { x } _ { 0 } \sim p _ { \mathrm { d a t a } } ( \mathbf { x } )$ , a discrete Markov chain $\left\{ \mathbf { x } _ { 0 } , \mathbf { x } _ { 1 } , \cdots , \mathbf { x } _ { N } \right\}$ is constructed such that $p ( \mathbf { x } _ { i } \mid \mathbf { x } _ { i - 1 } ) = \mathcal { N } ( \mathbf { x } _ { i } ; \sqrt { 1 - \beta _ { i } } \mathbf { x } _ { i - 1 } , \beta _ { i } \mathbf { I } )$ , and therefore $p _ { \alpha _ { i } } ( \mathbf { x } _ { i } \mid \mathbf { x } _ { 0 } ) = \mathcal { N } ( \mathbf { x } _ { i } ; \sqrt { \alpha _ { i } } \mathbf { x } _ { 0 } , ( 1 - \alpha _ { i } ) \mathbf { I } )$ , where $\begin{array} { r } { \alpha _ { i } : = \prod _ { j = 1 } ^ { i } ( 1 - \beta _ { j } ) } \end{array}$ . Similar to SMLD, we can denote the perturbed data distribution as $p _ { \alpha _ { i } } ( \tilde { \mathbf { x } } ) : = \int p _ { \mathrm { d a t a } } ( \mathbf { x } ) p _ { \alpha _ { i } } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \mathrm { d } \mathbf { x }$ . The noise scales are prescribed such that $\mathbf { x } _ { N }$ is approximately distributed according to $\mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ . A variational Markov chain in the reverse direction is parameterized with pθpxi´1|xiq “ N pxi´1; ? 11´β p $\begin{array} { r } { p _ { \theta } ( \mathbf { x } _ { i - 1 } \vert \mathbf { x } _ { i } ) = \mathcal { N } ( \mathbf { x } _ { i - 1 } ; \frac { 1 } { \sqrt { 1 - \beta _ { i } } } ( \mathbf { x } _ { i } + \beta _ { i } \mathbf { s } _ { \theta } ( \mathbf { x } _ { i } , i ) ) , \beta _ { i } \mathbf { I } ) } \end{array}$ , and trained with a re-weighted variant of the evidence lower bound (ELBO):

$$
\theta ^ { * } = \underset { \theta } { \arg \operatorname* { m i n } } \sum _ { i = 1 } ^ { N } ( 1 - \alpha _ { i } ) \mathbb { E } _ { p _ { \mathrm { d a t a } } ( \mathbf { x } ) } \mathbb { E } _ { p _ { \alpha _ { i } } ( \tilde { \mathbf { x } } | \mathbf { x } ) } [ \| \mathbf { s } _ { \theta } ( \tilde { \mathbf { x } } , i ) - \nabla _ { \tilde { \mathbf { x } } } \log p _ { \alpha _ { i } } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \| _ { 2 } ^ { 2 } ] .
$$

After solving Eq. (3) to get the optimal model $\mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } , i )$ , samples can be generated by starting from ${ \bf x } _ { N } \sim \mathcal { N } ( { \bf 0 , I } )$ and following the estimated reverse Markov chain as below

$$
\mathbf { x } _ { i - 1 } = \frac { 1 } { \sqrt { 1 - \beta _ { i } } } ( \mathbf { x } _ { i } + \beta _ { i } \mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } _ { i } , i ) ) + \sqrt { \beta _ { i } } \mathbf { z } _ { i } , \quad i = N , N - 1 , \cdots , 1 .
$$

We call this method ancestral sampling, since it amounts to performing ancestral sampling fromś the graphical model Ni“1 pθpxi´1 | xiq. The objective Eq. (3) described here is Lsimple in Ho et al. (2020), written in a form to expose more similarity to Eq. (1). Like Eq. (1), Eq. (3) is also a weighted sum of denoising score matching objectives, which implies that the optimal model, $\mathbf { s } _ { \pmb { \theta } ^ { * } } ( \tilde { \mathbf { x } } , i )$ , matches the score of the perturbed data distribution, $\nabla _ { \mathbf { x } } \log p _ { \alpha _ { i } } ( \mathbf { x } )$ . Notably, the weights of the $i$ -th summand in Eq. (1) and Eq. (3), namely $\sigma _ { i } ^ { 2 }$ and $\left( 1 - \alpha _ { i } \right)$ , are related to corresponding perturbation kernels in the same functional form: $\sigma _ { i } ^ { 2 } \alpha 1 / \mathbb { E } [ \| \nabla _ { \mathbf { x } } \log p _ { \sigma _ { i } } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \| _ { 2 } ^ { 2 } ]$ and $( 1 - \alpha _ { i } ) \alpha 1 / \mathbb { E } [ \| \nabla _ { \mathbf { x } } \log p _ { \alpha _ { i } } ( \tilde { \mathbf { x } } \mid \mathbf { x } ) \| _ { 2 } ^ { 2 } ]$ .

# 3 SCORE-BASED GENERATIVE MODELING WITH SDES

Perturbing data with multiple noise scales is key to the success of previous methods. We propose to generalize this idea further to an infinite number of noise scales, such that perturbed data distributions evolve according to an SDE as the noise intensifies. An overview of our framework is given in Fig. 2.

# 3.1 PERTURBING DATA WITH SDES

Our goal is to construct a diffusion process $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { T }$ indexed by a continuous time variable $t \in [ 0 , T ]$ , such that $\mathbf { x } ( 0 ) \sim p _ { 0 }$ , for which we have a dataset of i.i.d. samples, and $\mathbf { x } ( T ) \sim p _ { T }$ , for which we have a tractable form to generate samples efficiently. In other words, $p _ { 0 }$ is the data distribution and $p _ { T }$ is the prior distribution. This diffusion process can be modeled as the solution to an Ito SDE: ˆ

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + g ( t ) \mathrm { d } \mathbf { w } ,
$$

![](images/99c128b4af3a463fb8b48202b5a32efe20d5899ed9470a209010b9c1d66a680d.jpg)  
Figure 2: Overview of score-based generative modeling through SDEs. We can map data to a noise distribution (the prior) with an SDE (Section 3.1), and reverse this SDE for generative modeling (Section 3.2). We can also reverse the associated probability flow ODE (Section 4.3), which yields a deterministic process that samples from the same distribution as the SDE. Both the reverse-time SDE and probability flow ODE can be obtained by estimating the score $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ (Section 3.3).

where w is the standard Wiener process (a.k.a., Brownian motion), $\mathbf { f } ( \cdot , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d }$ is a vectorvalued function called the drift coefficient of ${ \bf x } ( t )$ , and $g ( \cdot ) : \mathbb { R } \to \mathbb { R }$ is a scalar function known as the diffusion coefficient of ${ \bf x } ( t )$ . For ease of presentation we assume the diffusion coefficient is a scalar (instead of a $d \times d$ matrix) and does not depend on $\mathbf { x }$ , but our theory can be generalized to hold in those cases (see Appendix A). The SDE has a unique strong solution as long as the coefficients are globally Lipschitz in both state and time (Øksendal, 2003). We hereafter denote by $p _ { t } ( \mathbf { x } )$ the probability density of ${ \bf x } ( t )$ , and use $p _ { s t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( s ) )$ to denote the transition kernel from $\mathbf { x } ( s )$ to ${ \bf x } ( t )$ , where $0 \leqslant s < t \leqslant T$ .

Typically, $p _ { T }$ is an unstructured prior distribution that contains no information of $p _ { 0 }$ , such as a Gaussian distribution with fixed mean and variance. There are various ways of designing the SDE in Eq. (5) such that it diffuses the data distribution into a fixed prior distribution. We provide several examples later in Section 3.4 that are derived from continuous generalizations of SMLD and DDPM.

# 3.2 GENERATING SAMPLES BY REVERSING THE SDE

By starting from samples of $\mathbf { x } ( T ) \sim p _ { T }$ and reversing the process, we can obtain samples $\mathbf { x } ( 0 ) \sim p _ { 0 }$ . A remarkable result from Anderson (1982) states that the reverse of a diffusion process is also a diffusion process, running backwards in time and given by the reverse-time SDE:

$$
\mathrm { d } \mathbf { x } = [ \mathbf { f } ( \mathbf { x } , t ) - g ( t ) ^ { 2 } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) ] \mathrm { d } t + g ( t ) \mathrm { d } \bar { \mathbf { w } } ,
$$

where $\bar { \bf w }$ is a standard Wiener process when time flows backwards from $T$ to 0, and $\mathrm { d } t$ is an infinitesimal negative timestep. Once the score of each marginal distribution, $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ , is known for all $t$ , we can derive the reverse diffusion process from Eq. (6) and simulate it to sample from $p _ { 0 }$ .

# 3.3 ESTIMATING SCORES FOR THE SDE

The score of a distribution can be estimated by training a score-based model on samples with score matching (Hyvarinen ¨ , 2005; Song et al., 2019a). To estimate $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ , we can train a time-dependent score-based model $\mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , t )$ via a continuous generalization to Eqs. (1) and (3):

$$
\theta ^ { * } = \underset { \theta } { \operatorname { a r g m i n } } \mathbb { E } _ { t } \Big \{ \lambda ( t ) \mathbb { E } _ { \mathbf { x } ( 0 ) } \mathbb { E } _ { \mathbf { x } ( t ) | \mathbf { x } ( 0 ) } \big [ \left\| \mathbf { s } _ { \theta } ( \mathbf { x } ( t ) , t ) - \nabla _ { \mathbf { x } ( t ) } \log p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) \right\| _ { 2 } ^ { 2 } \big ] \Big \} .
$$

Here $\lambda : [ 0 , T ] \ \to \ \mathbb { R } _ { > 0 }$ is a positive weighting function, $t$ is uniformly sampled over $[ 0 , T ]$ , $\mathbf { x } ( 0 ) \sim p _ { 0 } ( \mathbf { x } )$ and $\mathbf { x } ( t ) \sim p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ . With sufficient data and model capacity, score matching ensures that the optimal solution to Eq. (7), denoted by $\mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } , t )$ , equals “ $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ for almost all‰ $\mathbf { x }$ and $t$ . As in SMLD and DDPM, we can typically choose $\lambda \propto 1 / \mathbb { E } \big [ \left\| \nabla _ { \mathbf { x } ( t ) } \log p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) \right\| _ { 2 } ^ { 2 } \big ] _ { \mathbf { \lambda } }$ . Note that Eq. (7) uses denoising score matching, but other score matching objectives, such as sliced score matching (Song et al., 2019a) and finite-difference score matching (Pang et al., 2020) are also applicable here.

We typically need to know the transition kernel $p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ to efficiently solve Eq. (7). When $\mathbf { f } ( \cdot , \dot { t } )$ is affine, the transition kernel is always a Gaussian distribution, where the mean and variance are often known in closed-forms and can be obtained with standard techniques (see Section 5.5 in Sarkk ¨ a¨ & Solin (2019)). For more general SDEs, we may solve Kolmogorov’s forward equation (Øksendal, 2003) to obtain $p _ { 0 t } ( \mathbf { x } ( t ) \mid \bar { \mathbf { x } } ( 0 ) )$ . Alternatively, we can simulate the SDE to sample from $p _ { 0 t } ( \mathbf { x } ( t ) \mid$ ${ \bf x } ( 0 ) )$ and replace denoising score matching in Eq. (7) with sliced score matching for model training, which bypasses the computation of $\nabla _ { \mathbf { x } ( t ) } \log p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ (see Appendix A).

# 3.4 EXAMPLES: VE, VP SDES AND BEYOND

The noise perturbations used in SMLD and DDPM can be regarded as discretizations of two different SDEs. Below we provide a brief discussion and relegate more details to Appendix B.

When using a total of $N$ noise scales, each perturbation kernel $p _ { \sigma _ { i } } ( \mathbf { x } \mid \mathbf { x } _ { 0 } )$ of SMLD corresponds to the distribution of $\mathbf { x } _ { i }$ in the following Markov chain:

$$
\mathbf { x } _ { i } = \mathbf { x } _ { i - 1 } + { \sqrt { \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } } } \mathbf { z } _ { i - 1 } , \quad i = 1 , \cdots , N ,
$$

$\mathbf z _ { i - 1 } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ , and we havmes a function , ced beco $\sigma _ { 0 } = 0$ o simplify the notatio, and the Markov chain e limit ofbecomes $N  \infty$ $\{ \sigma _ { i } \} _ { i = 1 } ^ { N }$ $\sigma ( t )$ $\mathbf { z } _ { i }$ ${ \bf z } ( t )$ $\{ \mathbf { x } _ { i } \} _ { i = 1 } ^ { N }$ a continuous stochastic process $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { 1 }$ , where we have used a continuous time variable $t \in [ 0 , 1 ]$ for indexing, rather than an integer $i$ . The process $\{ { \bf x } ( t ) \} _ { t = 0 } ^ { 1 }$ is given by the following SDE

$$
\mathrm { d } \mathbf { x } = \sqrt { \frac { \mathrm { d } \left[ \sigma ^ { 2 } ( t ) \right] } { \mathrm { d } t } } \mathrm { d } \mathbf { w } .
$$

Likewise for the perturbation kernels $\{ p _ { \alpha _ { i } } ( \mathbf { x } \mid \mathbf { x } _ { 0 } ) \} _ { i = 1 } ^ { N }$ of DDPM, the discrete Markov chain is

$$
\mathbf { x } _ { i } = \sqrt { 1 - \beta _ { i } } \mathbf { x } _ { i - 1 } + \sqrt { \beta _ { i } } \mathbf { z } _ { i - 1 } , \quad i = 1 , \cdots , N .
$$

As $N  \infty$ , Eq. (10) converges to the following SDE,

$$
\mathrm d \mathbf x = - \frac { 1 } { 2 } \beta ( t ) \mathbf x \mathrm d t + \sqrt { \beta ( t ) } \mathrm d \mathbf w .
$$

Therefore, the noise perturbations used in SMLD and DDPM correspond to discretizations of SDEs Eqs. (9) and (11). Interestingly, the SDE of Eq. (9) always gives a process with exploding variance when $t \to \infty$ , whilst the SDE of Eq. (11) yields a process with a fixed variance of one when the initial distribution has unit variance (proof in Appendix B). Due to this difference, we hereafter refer to Eq. (9) as the Variance Exploding (VE) SDE, and Eq. (11) the Variance Preserving (VP) SDE.

Inspired by the VP SDE, we propose a new type of SDEs which perform particularly well on likelihoods (see Section 4.3), given by

$$
\mathrm { d } \mathbf { x } = - \frac { 1 } { 2 } \beta ( t ) \mathbf { x } \mathrm { d } t + \sqrt { \beta ( t ) ( 1 - e ^ { - 2 \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } ) } \mathrm { d } \mathbf { w } .
$$

When using the same $\beta ( t )$ and starting from the same initial distribution, the variance of the stochastic process induced by Eq. (12) is always bounded by the VP SDE at every intermediate time step (proof in Appendix B). For this reason, we name Eq. (12) the sub-VP SDE.

Since VE, VP and sub-VP SDEs all have affine drift coefficients, their perturbation kernels $p _ { 0 t } ( \mathbf { x } ( t ) \mid$ ${ \bf x } ( 0 ) )$ q are all Gaussian and can be computed in closed-forms, as discussed in Section 3.3. This makes training with Eq. (7) particularly efficient.

# 4 SOLVING THE REVERSE SDE

After training a time-dependent score-based model $\mathbf { s } _ { \pmb { \theta } }$ , we can use it to construct the reverse-time SDE and then simulate it with numerical approaches to generate samples from $p _ { 0 }$ .

Table 1: Comparing different reverse-time SDE solvers on CIFAR-10. Shaded regions are obtained with the same computation (number of score function evaluations). Mean and standard deviation are reported over five sampling runs. $\mathbf { \dot { P } } 1 0 0 0 ^ { \circ }$ or $\mathrm { } ^ { 6 6 } \mathrm { P } 2 0 0 0 ^ { \mathrm { } 9 }$ : predictor-only samplers using 1000 or 2000 steps. $^ { 6 6 } \mathrm { C } 2 0 0 0 ^ { \prime }$ : corrector-only samplers using 2000 steps. $\mathrm { ^ { * } P C l 0 0 0 ^ { * } }$ : Predictor-Corrector (PC) samplers using 1000 predictor and 1000 corrector steps.   

<table><tr><td rowspan=1 colspan=1></td><td rowspan=1 colspan=4>Variance Exploding SDE (SMLD)</td><td rowspan=1 colspan=4>Variance Preserving SDE (DDPM)</td></tr><tr><td rowspan=1 colspan=1>FID  SamplerPredictor</td><td rowspan=1 colspan=1>P1000</td><td rowspan=1 colspan=1>P2000</td><td rowspan=1 colspan=1>C2000</td><td rowspan=1 colspan=1>PC1000</td><td rowspan=1 colspan=1>P1000</td><td rowspan=1 colspan=1>P2000</td><td rowspan=1 colspan=1>C2000</td><td rowspan=1 colspan=1>PC1000</td></tr><tr><td rowspan=1 colspan=1>ancestral samplingreverse diffusionprobability flow</td><td rowspan=1 colspan=1>4.98 ± .064.79 ±.0715.41 ±.15</td><td rowspan=1 colspan=1>4.88 ± .064.74±.0810.54 ± .08</td><td rowspan=1 colspan=1>20.43 ± .07</td><td rowspan=1 colspan=1>3.62 ± .033.60 ±.023.51 ± .04</td><td rowspan=1 colspan=1>3.24 ± .023.21 ± .023.59 ±.04</td><td rowspan=1 colspan=1>3.24 ± .023.19±.023.23 ±.03</td><td rowspan=1 colspan=1>19.06 ± .06</td><td rowspan=1 colspan=1>3.21 ± .023.18 ± .013.06 ± .03</td></tr></table>

# 4.1 GENERAL-PURPOSE NUMERICAL SDE SOLVERS

Numerical solvers provide approximate trajectories from SDEs. Many general-purpose numerical methods exist for solving SDEs, such as Euler-Maruyama and stochastic Runge-Kutta methods (Kloeden & Platen, 2013), which correspond to different discretizations of the stochastic dynamics. We can apply any of them to the reverse-time SDE for sample generation.

Ancestral sampling, the sampling method of DDPM (Eq. (4)), actually corresponds to one special discretization of the reverse-time VP SDE (Eq. (11)) (see Appendix E). Deriving the ancestral sampling rules for new SDEs, however, can be non-trivial. To remedy this, we propose reverse diffusion samplers (details in Appendix E), which discretize the reverse-time SDE in the same way as the forward one, and thus can be readily derived given the forward discretization. As shown in Table 1, reverse diffusion samplers perform slightly better than ancestral sampling for both SMLD and DDPM models on CIFAR-10 (DDPM-type ancestral sampling is also applicable to SMLD models, see Appendix F.)

# 4.2 PREDICTOR-CORRECTOR SAMPLERS

Unlike generic SDEs, we have additional information that can be used to improve solutions. Since we have a score-based model $\mathbf { { s } } _ { \theta ^ { * } } ( \mathbf { x } , t ) \approx \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ , we can employ score-based MCMC approaches, such as Langevin MCMC (Parisi, 1981; Grenander & Miller, 1994) or HMC (Neal et al., 2011) to sample from $p _ { t }$ directly, and correct the solution of a numerical SDE solver.

Specifically, at each time step, the numerical SDE solver first gives an estimate of the sample at the next time step, playing the role of a “predictor”. Then, the score-based MCMC approach corrects the marginal distribution of the estimated sample, playing the role of a “corrector”. The idea is analogous to Predictor-Corrector methods, a family of numerical continuation techniques for solving systems of equations (Allgower & Georg, 2012), and we similarly name our hybrid sampling algorithms Predictor-Corrector (PC) samplers. Please find pseudo-code and a complete description in Appendix G. PC samplers generalize the original sampling methods of SMLD and DDPM: the former uses an identity function as the predictor and annealed Langevin dynamics as the corrector, while the latter uses ancestral sampling as the predictor and identity as the corrector.

We test PC samplers on SMLD and DDPM models (see Algorithms 2 and 3 in Appendix G) trained with original discrete objectives given by Eqs. (1) and (3). This exhibits the compatibility of PC samplers to score-based models trained with a fixed number of noise scales. We summarize the performance of different samplers in Table 1, where probability flow is a predictor to be discussed in Section 4.3. Detailed experimental settings and additional results are given in Appendix G. We observe that our reverse diffusion sampler always outperform ancestral sampling, and corrector-only methods (C2000) perform worse than other competitors (P2000, PC1000) with the same computation (In fact, we need way more corrector steps per noise scale, and thus more computation, to match the performance of other samplers.) For all predictors, adding one corrector step for each predictor step (PC1000) doubles computation but always improves sample quality (against P1000). Moreover, it is typically better than doubling the number of predictor steps without adding a corrector (P2000), where we have to interpolate between noise scales in an ad hoc manner (detailed in Appendix G) for SMLD/DDPM models. In Fig. 9 (Appendix G), we additionally provide qualitative comparison for models trained with the continuous objective Eq. (7) on $2 5 6 \times 2 5 6$ LSUN images and the VE SDE, where PC samplers clearly surpass predictor-only samplers under comparable computation, when using a proper number of corrector steps.

Table 2: NLLs and FIDs (ODE) on CIFAR-10.   

<table><tr><td>Model</td><td>NLL Test ↓</td><td>FID ↓</td></tr><tr><td>RealNVP (Dinh et al., 2016)</td><td>3.49</td><td>-</td></tr><tr><td>iResNet (Behrmann et al., 2019)</td><td>3.45</td><td>-</td></tr><tr><td>Glow (Kingma &amp; Dhariwal, 2018)</td><td>3.35</td><td></td></tr><tr><td>MintNet (Song et al., 2019b)</td><td>3.32</td><td>-</td></tr><tr><td>Residual Flow (Chen et al., 2019)</td><td>3.28</td><td>46.37</td></tr><tr><td>FFJORD (Grathwohl et al., 2018)</td><td>3.40</td><td>-</td></tr><tr><td>Flow++ (Ho et al., 2019)</td><td>3.29</td><td>-</td></tr><tr><td>DDPM (L) (Ho et al., 2020) DDPM (Lsimple) (Ho et al., 2020)</td><td>≤ 3.70*</td><td>13.51</td></tr><tr><td></td><td>≤ 3.75*</td><td>3.17</td></tr><tr><td>DDPM</td><td>3.28</td><td>3.37</td></tr><tr><td>DDPM cont. (VP)</td><td>3.21</td><td>3.69</td></tr><tr><td>DDPM cont. (sub-VP)</td><td>3.05</td><td>3.56</td></tr><tr><td>DDPM++ cont. (VP)</td><td>3.16</td><td>3.93</td></tr><tr><td>DDPM++ cont. (sub-VP)</td><td>3.02</td><td>3.16</td></tr><tr><td>DDPM++ cont. (deep, VP)</td><td>3.13</td><td>3.08</td></tr><tr><td>DDPM++ cont. (deep, sub-VP)</td><td>2.99</td><td>2.92</td></tr><tr><td></td><td></td><td></td></tr></table>

Table 3: CIFAR-10 sample quality.   

<table><tr><td>Model</td><td>FID↓</td><td>IS↑</td></tr><tr><td colspan="3">Conditional</td></tr><tr><td>BigGAN (Brock et al., 2018)</td><td>14.73</td><td>9.22</td></tr><tr><td>StyleGAN2-ADA (Karras et al., 2020a)</td><td>2.42</td><td>10.14</td></tr><tr><td colspan="3">Unconditional</td></tr><tr><td>StyleGAN2-ADA (Karras et al., 2020a) NCSN (Song &amp; Ermon, 2019)</td><td>2.92 25.32</td><td>9.83 8.87 ± .12</td></tr><tr><td>NCSNv2 (Song &amp; Ermon, 2020)</td><td>10.87</td><td>8.40 ± .07</td></tr><tr><td>DDPM (Ho et al., 2020)</td><td>3.17</td><td>9.46 ± .11</td></tr><tr><td>DDPM++</td><td>2.78</td><td>9.64</td></tr><tr><td>DDPM++ cont. (VP)</td><td>2.55</td><td>9.58</td></tr><tr><td>DDPM++ cont. (sub-VP)</td><td>2.61</td><td>9.56</td></tr><tr><td>DDPM++ cont. (deep, VP)</td><td>2.41</td><td>9.68</td></tr><tr><td>DDPM++ cont. (deep, sub-VP)</td><td>2.41</td><td>9.57</td></tr><tr><td>NCSN++</td><td>2.45</td><td>9.73</td></tr><tr><td>NCSN++ cont. (VE)</td><td>2.38</td><td>9.83</td></tr><tr><td>NCSN++ cont. (deep, VE)</td><td>2.20</td><td>9.89</td></tr><tr><td></td><td></td><td></td></tr></table>

# 4.3 PROBABILITY FLOW AND CONNECTION TO NEURAL ODES

Score-based models enable another numerical method for solving the reverse-time SDE. For all diffusion processes, there exists a corresponding deterministic process whose trajectories share the same marginal probability densities $\{ p _ { t } ( \mathbf { x } ) \} _ { t = 0 } ^ { T }$ as the SDE. This deterministic process satisfies an ODE (more details in Appendix D.1):

$$
\mathrm { d } \mathbf { x } = \Big [ \mathbf { f } ( \mathbf { x } , t ) - \frac { 1 } { 2 } g ( t ) ^ { 2 } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) \Big ] \mathrm { d } t ,
$$

which can be determined from the SDE once scores are known. We name the ODE in Eq. (13) the probability flow ODE. When the score function is approximated by the time-dependent score-based model, which is typically a neural network, this is an example of a neural ODE (Chen et al., 2018).

Exact likelihood computation Leveraging the connection to neural ODEs, we can compute the density defined by Eq. (13) via the instantaneous change of variables formula (Chen et al., 2018). This allows us to compute the exact likelihood on any input data (details in Appendix D.2). As an example, we report negative log-likelihoods (NLLs) measured in bits/dim on the CIFAR-10 dataset in Table 2. We compute log-likelihoods on uniformly dequantized data, and only compare to models evaluated in the same way (omitting models evaluated with variational dequantization (Ho et al., 2019) or discrete data), except for DDPM $( L / L _ { \mathrm { s i m p l e } } )$ whose ELBO values (annotated with \*) are reported on discrete data. Main results: (i) For the same DDPM model in Ho et al. (2020), we obtain better bits/dim than ELBO, since our likelihoods are exact; (ii) Using the same architecture, we trained another DDPM model with the continuous objective in Eq. (7) (i.e., DDPM cont.), which further improves the likelihood; (iii) With sub-VP SDEs, we always get higher likelihoods compared to VP SDEs; (iv) With improved architecture (i.e., $\mathrm { D D P M + + }$ cont., details in Section 4.4) and the sub-VP SDE, we can set a new record bits/dim of 2.99 on uniformly dequantized CIFAR-10 even without maximum likelihood training.

Manipulating latent representations By integrating Eq. (13), we can encode any datapoint ${ \bf x } ( 0 )$ into a latent space $\mathbf { x } ( T )$ . Decoding can be achieved by integrating a corresponding ODE for the reverse-time SDE. As is done with other invertible models such as neural ODEs and normalizing flows (Dinh et al., 2016; Kingma & Dhariwal, 2018), we can manipulate this latent representation for image editing, such as interpolation, and temperature scaling (see Fig. 3 and Appendix D.4).

Uniquely identifiable encoding Unlike most current invertible models, our encoding is uniquely identifiable, meaning that with sufficient training data, model capacity, and optimization accuracy, the encoding for an input is uniquely determined by the data distribution (Roeder et al., 2020). This is because our forward SDE, Eq. (5), has no trainable parameters, and its associated probability flow

![](images/ead48ffb1cc67438544084dd6b24bbbd158d5dce81cb38af8045e3d495c963e4.jpg)  
Figure 3: Probability flow ODE enables fast sampling with adaptive stepsizes as the numerical precision is varied (left), and reduces the number of score function evaluations (NFE) without harming quality (middle). The invertible mapping from latents to images allows for interpolations (right).

ODE, Eq. (13), provides the same trajectories given perfectly estimated scores. We provide additional empirical verification on this property in Appendix D.5.

Efficient sampling As with neural ODEs, we can sample $\mathbf { x } ( 0 ) \sim p _ { 0 }$ by solving Eq. (13) from different final conditions $\mathbf { x } ( T ) \sim p _ { T }$ . Using a fixed discretization strategy we can generate competitive samples, especially when used in conjuction with correctors (Table 1, “probability flow sampler”, details in Appendix D.3). Using a black-box ODE solver (Dormand & Prince, 1980) not only produces high quality samples (Table 2, details in Appendix D.4), but also allows us to explicitly trade-off accuracy for efficiency. With a larger error tolerance, the number of function evaluations can be reduced by over $9 0 \%$ without affecting the visual quality of samples (Fig. 3).

# 4.4 ARCHITECTURE IMPROVEMENTS

We explore several new architecture designs for score-based models using both VE and VP SDEs (details in Appendix H), where we train models with the same discrete objectives as in SMLD/DDPM. We directly transfer the architectures for VP SDEs to sub-VP SDEs due to their similarity. Our optimal architecture for the VE SDE, named ${ \mathrm { N C S N } } { + + }$ , achieves an FID of 2.45 on CIFAR-10 with PC samplers, while our optimal architecture for the VP SDE, called $\mathrm { { D D P M + + } }$ , achieves 2.78.

By switching to the continuous training objective in Eq. (7), and increasing the network depth, we can further improve sample quality for all models. The resulting architectures are denoted as ${ \mathrm { N C S N } } { + + }$ cont. and $\mathrm { { D D P M + + } }$ cont. in Table 3 for VE and VP/sub-VP SDEs respectively. Results reported in Table 3 are for the checkpoint with the smallest FID over the course of training, where samples are generated with PC samplers. In contrast, FID scores and NLL values in Table 2 are reported for the last training checkpoint, and samples are obtained with black-box ODE solvers. As shown in Table 3, VE SDEs typically provide better sample quality than VP/sub-VP SDEs, but we also empirically observe that their likelihoods are worse than VP/sub-VP SDE counterparts. This indicates that practitioners likely need to experiment with different SDEs for varying domains and architectures.

Our best model for sample quality, ${ \mathrm { N C S N } } { + + }$ cont. (deep, VE), doubles the network depth and sets new records for both inception score and FID on unconditional generation for CIFAR-10. Surprisingly, we can achieve better FID than the previous best conditional generative model without requiring labeled data. With all improvements together, we also obtain the first set of high-fidelity samples on CelebA-HQ $1 0 2 4 \times 1 0 2 4$ from score-based models (see Appendix H.3). Our best model for likelihoods, $\mathrm { { D D P M + + } }$ cont. (deep, sub-VP), similarly doubles the network depth and achieves a log-likelihood of 2.99 bits/dim with the continuous objective in Eq. (7). To our best knowledge, this is the highest likelihood on uniformly dequantized CIFAR-10.

# 5 CONTROLLABLE GENERATION

The continuous structure of our framework allows us to not only produce data samples from $p _ { 0 }$ , but also from $p _ { 0 } ( \mathbf { x } ( 0 ) \mid \mathbf { y } )$ if $p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ is known. Given a forward SDE as in Eq. (5), we can sample

![](images/f0541e57a7b83ad29bd0aa25f57daa288d8d9c93162096bd4df4729370af848c.jpg)  
Figure 4: Left: Class-conditional samples on $3 2 \times 3 2$ CIFAR-10. Top four rows are automobiles and bottom four rows are horses. Right: Inpainting (top two rows) and colorization (bottom two rows) results on $2 5 6 \times 2 5 6$ LSUN. First column is the original image, second column is the masked/grayscale image, remaining columns are sampled image completions or colorizations.

from $p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } )$ by starting from $p _ { T } ( \mathbf { x } ( T ) \mid \mathbf { y } )$ and solving a conditional reverse-time SDE:

$$
\mathrm { d } \mathbf { x } = \{ \mathbf { f } ( \mathbf { x } , t ) - g ( t ) ^ { 2 } [ \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) + \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { y } \mid \mathbf { x } ) ] \} \mathrm { d } t + g ( t ) \mathrm { d } \bar { \mathbf { w } } .
$$

In general, we can use Eq. (14) to solve a large family of inverse problems with score-based generative models, once given an estimate of the gradient of the forward process, $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ . In some cases, it is possible to train a separate model to learn the forward process $\log p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ and compute its gradient. Otherwise, we may estimate the gradient with heuristics and domain knowledge. In Appendix I.4, we provide a broadly applicable method for obtaining such an estimate without the need of training auxiliary models.

We consider three applications of controllable generation with this approach: class-conditional generation, image imputation and colorization. When y represents class labels, we can train a time-dependent classifier $p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ for class-conditional sampling. Since the forward SDE is tractable, we can easily create training data $( { \bf x } ( t ) , { \bf y } )$ for the time-dependent classifier by first sampling $( \mathbf { x } ( 0 ) , \mathbf { y } )$ from a dataset, and then sampling $\mathbf { x } ( t ) \sim p _ { 0 t } ( \mathbf { x } ( t ) \ | \ \mathbf { x } ( 0 ) )$ . Afterwards, we may employ a mixture of cross-entropy losses over different time steps, like Eq. (7), to train the time-dependent classifier $p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ . We provide class-conditional CIFAR-10 samples in Fig. 4 (left), and relegate more details and results to Appendix I.

Imputation is a special case of conditional sampling. Suppose we have an incomplete data point y where only some subset, $\Omega ( \mathbf { y } )$ is known. Imputation amounts to sampling from $p ( \mathbf { x } ( 0 ) \mid \Omega ( \mathbf { y } ) )$ , which we can accomplish using an unconditional model (see Appendix I.2). Colorization is a special case of imputation, except that the known data dimensions are coupled. We can decouple these data dimensions with an orthogonal linear transformation, and perform imputation in the transformed space (details in Appendix I.3). Fig. 4 (right) shows results for inpainting and colorization achieved with unconditional time-dependent score-based models.

# 6 CONCLUSION

We presented a framework for score-based generative modeling based on SDEs. Our work enables a better understanding of existing approaches, new sampling algorithms, exact likelihood computation, uniquely identifiable encoding, latent code manipulation, and brings new conditional generation abilities to the family of score-based generative models.

While our proposed sampling approaches improve results and enable more efficient sampling, they remain slower at sampling than GANs (Goodfellow et al., 2014) on the same datasets. Identifying ways of combining the stable learning of score-based generative models with the fast sampling of implicit models like GANs remains an important research direction. Additionally, the breadth of samplers one can use when given access to score functions introduces a number of hyper-parameters. Future work would benefit from improved methods to automatically select and tune these hyperparameters, as well as more extensive investigation on the merits and limitations of various samplers.

# ACKNOWLEDGEMENTS

We would like to thank Nanxin Chen, Ruiqi Gao, Jonathan Ho, Kevin Murphy, Tim Salimans and Han Zhang for their insightful discussions during the course of this project. This research was partially supported by NSF (#1651565, #1522054, #1733686), ONR (N000141912145), AFOSR (FA95501910024), and TensorFlow Research Cloud. Yang Song was partially supported by the Apple PhD Fellowship in AI/ML.

# REFERENCES

Eugene L Allgower and Kurt Georg. Numerical continuation methods: an introduction, volume 13. Springer Science & Business Media, 2012.

Brian D O Anderson. Reverse-time diffusion equation models. Stochastic Process. Appl., 12(3): 313–326, May 1982.

Jens Behrmann, Will Grathwohl, Ricky TQ Chen, David Duvenaud, and Jorn-Henrik Jacobsen. ¨ Invertible residual networks. In International Conference on Machine Learning, pp. 573–582, 2019.

Florian Bordes, Sina Honari, and Pascal Vincent. Learning to generate samples from noise through infusion training. arXiv preprint arXiv:1703.06975, 2017.

Andrew Brock, Jeff Donahue, and Karen Simonyan. Large scale gan training for high fidelity natural image synthesis. In International Conference on Learning Representations, 2018.

Ruojin Cai, Guandao Yang, Hadar Averbuch-Elor, Zekun Hao, Serge Belongie, Noah Snavely, and Bharath Hariharan. Learning gradient fields for shape generation. In Proceedings of the European Conference on Computer Vision (ECCV), 2020.

Nanxin Chen, Yu Zhang, Heiga Zen, Ron J Weiss, Mohammad Norouzi, and William Chan. Wavegrad: Estimating gradients for waveform generation. arXiv preprint arXiv:2009.00713, 2020.

Ricky TQ Chen, Yulia Rubanova, Jesse Bettencourt, and David K Duvenaud. Neural ordinary differential equations. In Advances in neural information processing systems, pp. 6571–6583, 2018.

Ricky TQ Chen, Jens Behrmann, David K Duvenaud, and Jorn-Henrik Jacobsen. Residual flows ¨ for invertible generative modeling. In Advances in Neural Information Processing Systems, pp. 9916–9926, 2019.

Laurent Dinh, Jascha Sohl-Dickstein, and Samy Bengio. Density estimation using real nvp. arXiv preprint arXiv:1605.08803, 2016.

John R Dormand and Peter J Prince. A family of embedded runge-kutta formulae. Journal of computational and applied mathematics, 6(1):19–26, 1980.

Yilun Du and Igor Mordatch. Implicit generation and modeling with energy based models. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alche-Buc, E. Fox, and R. Garnett (eds.), ´ Advances in Neural Information Processing Systems, volume 32, pp. 3608–3618. Curran Associates, Inc., 2019.

Bradley Efron. Tweedie’s formula and selection bias. Journal of the American Statistical Association, 106(496):1602–1614, 2011.

Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and Yoshua Bengio. Generative adversarial nets. In Advances in neural information processing systems, pp. 2672–2680, 2014.

Anirudh Goyal Alias Parth Goyal, Nan Rosemary Ke, Surya Ganguli, and Yoshua Bengio. Variational walkback: Learning a transition operator as a stochastic recurrent net. In Advances in Neural Information Processing Systems, pp. 4392–4402, 2017.

Will Grathwohl, Ricky TQ Chen, Jesse Bettencourt, Ilya Sutskever, and David Duvenaud. Ffjord: Free-form continuous dynamics for scalable reversible generative models. In International Conference on Learning Representations, 2018.

Ulf Grenander and Michael I Miller. Representations of knowledge in complex systems. Journal of the Royal Statistical Society: Series B (Methodological), 56(4):549–581, 1994.

Jonathan Ho, Xi Chen, Aravind Srinivas, Yan Duan, and Pieter Abbeel. Flow $^ { + + }$ : Improving flowbased generative models with variational dequantization and architecture design. In International Conference on Machine Learning, pp. 2722–2730, 2019.

Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in Neural Information Processing Systems, 33, 2020.

Michael F Hutchinson. A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines. Communications in Statistics-Simulation and Computation, 19(2):433–450, 1990.

Aapo Hyvarinen. Estimation of non-normalized statistical models by score matching. ¨ Journal of Machine Learning Research, 6(Apr):695–709, 2005.

Alexia Jolicoeur-Martineau, Remi Pich ´ e-Taillefer, R ´ emi Tachet des Combes, and Ioannis Mitliagkas.´ Adversarial score matching and improved sampling for image generation. arXiv preprint arXiv:2009.05475, 2020.

Tero Karras, Timo Aila, Samuli Laine, and Jaakko Lehtinen. Progressive growing of gans for improved quality, stability, and variation. In International Conference on Learning Representations, 2018.

Tero Karras, Samuli Laine, and Timo Aila. A style-based generator architecture for generative adversarial networks. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 4401–4410, 2019.

Tero Karras, Miika Aittala, Janne Hellsten, Samuli Laine, Jaakko Lehtinen, and Timo Aila. Training generative adversarial networks with limited data. Advances in Neural Information Processing Systems, 33, 2020a.

Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten, Jaakko Lehtinen, and Timo Aila. Analyzing and improving the image quality of StyleGAN. In Proc. CVPR, 2020b.

Durk P Kingma and Prafulla Dhariwal. Glow: Generative flow with invertible 1x1 convolutions. In Advances in Neural Information Processing Systems, pp. 10215–10224, 2018.

Peter E Kloeden and Eckhard Platen. Numerical solution of stochastic differential equations, volume 23. Springer Science & Business Media, 2013.

Zhifeng Kong, Wei Ping, Jiaji Huang, Kexin Zhao, and Bryan Catanzaro. Diffwave: A versatile diffusion model for audio synthesis. arXiv preprint arXiv:2009.09761, 2020.

Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. 2009.

Ziwei Liu, Ping Luo, Xiaogang Wang, and Xiaoou Tang. Deep learning face attributes in the wild. In Proceedings of International Conference on Computer Vision (ICCV), December 2015.

Dimitra Maoutsa, Sebastian Reich, and Manfred Opper. Interacting particle solutions of fokker-planck equations through gradient-log-density estimation. arXiv preprint arXiv:2006.00702, 2020.

Radford M Neal et al. Mcmc using hamiltonian dynamics. Handbook of markov chain monte carlo, 2(11):2, 2011.

Chenhao Niu, Yang Song, Jiaming Song, Shengjia Zhao, Aditya Grover, and Stefano Ermon. Permutation invariant graph generation via score-based generative modeling. volume 108 of Proceedings of Machine Learning Research, pp. 4474–4484, Online, 26–28 Aug 2020. PMLR.

Bernt Øksendal. Stochastic differential equations. In Stochastic differential equations, pp. 65–84. Springer, 2003.

Tianyu Pang, Kun Xu, Chongxuan Li, Yang Song, Stefano Ermon, and Jun Zhu. Efficient learning of generative models via finite-difference score matching. arXiv preprint arXiv:2007.03317, 2020.

Giorgio Parisi. Correlation functions and computer simulations. Nuclear Physics B, 180(3):378–384, 1981.

Ali Razavi, Aaron van den Oord, and Oriol Vinyals. Generating diverse high-fidelity images with vq-vae-2. In Advances in Neural Information Processing Systems, pp. 14837–14847, 2019.

Geoffrey Roeder, Luke Metz, and Diederik P Kingma. On linear identifiability of learned representations. arXiv preprint arXiv:2007.00810, 2020.

Simo Sarkk ¨ a and Arno Solin. ¨ Applied stochastic differential equations, volume 10. Cambridge University Press, 2019.

John Skilling. The eigenvalues of mega-dimensional matrices. In Maximum Entropy and Bayesian Methods, pp. 455–466. Springer, 1989.

Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In International Conference on Machine Learning, pp. 2256–2265, 2015.

Yang Song and Stefano Ermon. Generative modeling by estimating gradients of the data distribution. In Advances in Neural Information Processing Systems, pp. 11895–11907, 2019.

Yang Song and Stefano Ermon. Improved techniques for training score-based generative models. Advances in Neural Information Processing Systems, 33, 2020.

Yang Song, Sahaj Garg, Jiaxin Shi, and Stefano Ermon. Sliced score matching: A scalable approach to density and score estimation. In Proceedings of the Thirty-Fifth Conference on Uncertainty in Artificial Intelligence, UAI 2019, Tel Aviv, Israel, July 22-25, 2019, pp. 204, 2019a.

Yang Song, Chenlin Meng, and Stefano Ermon. Mintnet: Building invertible neural networks with masked convolutions. In Advances in Neural Information Processing Systems, pp. 11002–11012, 2019b.

Matthew Tancik, Pratul P. Srinivasan, Ben Mildenhall, Sara Fridovich-Keil, Nithin Raghavan, Utkarsh Singhal, Ravi Ramamoorthi, Jonathan T. Barron, and Ren Ng. Fourier features let networks learn high frequency functions in low dimensional domains. NeurIPS, 2020.

Pascal Vincent. A connection between score matching and denoising autoencoders. Neural computation, 23(7):1661–1674, 2011.

Fisher Yu, Ari Seff, Yinda Zhang, Shuran Song, Thomas Funkhouser, and Jianxiong Xiao. Lsun: Construction of a large-scale image dataset using deep learning with humans in the loop. arXiv preprint arXiv:1506.03365, 2015.

Sergey Zagoruyko and Nikos Komodakis. Wide residual networks. arXiv preprint arXiv:1605.07146, 2016.

Richard Zhang. Making convolutional networks shift-invariant again. In ICML, 2019.

# APPENDIX

We include several appendices with additional details, derivations, and results. Our framework allows general SDEs with matrix-valued diffusion coefficients that depend on the state, for which we provide a detailed discussion in Appendix A. We give a full derivation of VE, VP and sub-VP SDEs in Appendix B, and discuss how to use them from a practitioner’s perspective in Appendix C. We elaborate on the probability flow formulation of our framework in Appendix D, including a derivation of the probability flow ODE (Appendix D.1), exact likelihood computation (Appendix D.2), probability flow sampling with a fixed discretization strategy (Appendix D.3), sampling with blackbox ODE solvers (Appendix D.4), and experimental verification on uniquely identifiable encoding (Appendix D.5). We give a full description of the reverse diffusion sampler in Appendix E, the DDPM-type ancestral sampler for SMLD models in Appendix F, and Predictor-Corrector samplers in Appendix G. We explain our model architectures and detailed experimental settings in Appendix H, with $1 0 2 4 \times 1 0 2 4$ CelebA-HQ samples therein. Finally, we detail on the algorithms for controllable generation in Appendix I, and include extended results for class-conditional generation (Appendix I.1), image inpainting (Appendix I.2), colorization (Appendix I.3), and a strategy for solving general inverse problems (Appendix I.4).

# A THE FRAMEWORK FOR MORE GENERAL SDES

In the main text, we introduced our framework based on a simplified SDE Eq. (5) where the diffusion coefficient is independent of ${ \bf x } ( t )$ . It turns out that our framework can be extended to hold for more general diffusion coefficients. We can consider SDEs in the following form:

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \mathbf { w } ,
$$

where $\mathbf { f } ( \cdot , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d }$ and $\mathbf { G } ( \cdot , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d \times d }$ . We follow the Ito interpretation of SDEs ˆ throughout this paper.

According to (Anderson, 1982), the reverse-time SDE is given by (cf ., Eq. (6))

$$
\mathrm { d } \mathbf { x } = \{ \mathbf { f } ( \mathbf { x } , t ) - \nabla \cdot [ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } ] - \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) \} \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \bar { \mathbf { w } } ,
$$

where we define $\nabla \cdot \mathbf { F } ( \mathbf { x } ) : = ( \nabla \cdot \mathbf { f } ^ { 1 } ( \mathbf { x } ) , \nabla \cdot \mathbf { f } ^ { 2 } ( \mathbf { x } ) , \cdot \cdot \cdot , \nabla \cdot \mathbf { f } ^ { d } ( \mathbf { x } ) ) ^ { \mathsf { T } }$ for a matrix-valued function $\mathbf { F } ( \mathbf { x } ) : = ( \mathbf { f } ^ { 1 } ( \mathbf { x } ) , \mathbf { f } ^ { 2 } ( \mathbf { x } ) , \cdots , \mathbf { f } ^ { d } ( \mathbf { x } ) ) ^ { \top }$ throughout the paper.

The probability flow ODE corresponding to Eq. (15) has the following form $_ { c f }$ ., Eq. (13), see a detailed derivation in Appendix D.1):

$$
\mathbf { d x } = \left\{ \mathbf { f } ( \mathbf { x } , t ) - \frac { 1 } { 2 } \nabla \cdot \left[ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \right] - \frac { 1 } { 2 } \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) \right\} \mathrm { d } t .
$$

Finally for conditional generation with the general SDE Eq. (15), we can solve the conditional reverse-time SDE below $( c f .$ , Eq. (14), details in Appendix I):

$$
\begin{array} { r l } & { \mathrm { d } \mathbf { x } = \{ \mathbf { f } ( \mathbf { x } , t ) - \nabla \cdot [ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } ] - \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) } \\ & { \qquad - \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { y _ { \eta } } \mid \mathbf { x } ) \} \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \bar { \mathbf { w } } . } \end{array}
$$

When the drift and diffusion coefficient of an SDE are not affine, it can be difficult to compute the transition kernel $p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ in closed form. This hinders the training of score-based models, because Eq. (7) requires knowing $\nabla _ { \mathbf { x } ( t ) } \log p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ . To overcome this difficulty, we can replace denoising score matching in Eq. (7) with other efficient variants of score matching that do not require computing $\nabla _ { \mathbf { x } ( t ) } \log p _ { 0 t } \mathbf { \bar { ( x ( t ) \rho | } \mathbf { x } ( 0 ) ) }$ . For example, when using sliced score matching (Song et al., 2019a), our training objective Eq. (7) becomes

$$
\theta ^ { * } = \underset { \theta } { \arg \operatorname* { m i n } } \mathbb { E } _ { t } \bigg \{ \lambda ( t ) \mathbb { E } _ { { \mathbf { x } ( 0 ) } } \mathbb { E } _ { { \mathbf { x } ( t ) } } \mathbb { E } _ { { \mathbf { v } } \sim p _ { \mathrm { v } } } \bigg [ \frac { 1 } { 2 } \left\| { \mathbf { s } } _ { \theta } ( { \mathbf { x } } ( t ) , t ) \right\| _ { 2 } ^ { 2 } + { \mathbf { v } } ^ { \mathsf { T } } { \mathbf { s } } _ { \theta } ( { \mathbf { x } } ( t ) , t ) { \mathbf { v } } \bigg ] \bigg \} ,
$$

where $\lambda : [ 0 , T ]  \mathbb { R } ^ { + }$ is a positive weighting function, $t \sim \mathcal { U } ( 0 , T ) , \mathbb { E } [ \mathbf { v } ] = \mathbf { 0 }$ , and $\mathrm { C o v } [ \mathbf { v } ] = \mathbf { I }$ We can always simulate the SDE to sample from $p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ , and solve Eq. (19) to train the time-dependent score-based model $\mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , t )$ .

# B VE, VP AND SUB-VP SDES

Below we provide detailed derivations to show that the noise perturbations of SMLD and DDPM are discretizations of the Variance Exploding (VE) and Variance Preserving (VP) SDEs respectively. We additionally introduce sub-VP SDEs, a modification to VP SDEs that often achieves better performance in both sample quality and likelihoods.

First, when using a total of $N$ noise scales, each perturbation kernel $p _ { \sigma _ { i } } ( \mathbf { x } \mid \mathbf { x } _ { 0 } )$ of SMLD can be derived from the following Markov chain:

$$
\mathbf { x } _ { i } = \mathbf { x } _ { i - 1 } + \sqrt { \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } } \mathbf { z } _ { i - 1 } , \quad i = 1 , \cdots , N ,
$$

where $\mathbf { z } _ { i - 1 } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ , $\mathbf { x } _ { \mathrm { 0 } } \sim p _ { \mathrm { d a t a } }$ , and we have introduced $\sigma _ { 0 } = 0$ to simplify the notation. In the limit of $N  \infty$ , the Markov chain $\{ { \mathbf { x } } _ { i } \} _ { i = 1 } ^ { N }$ becomes a continuous stochastic process $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { 1 }$ , $\{ \sigma _ { i } \} _ { i = 1 } ^ { N }$ becomes a function $\sigma ( t )$ , and $\mathbf { z } _ { i }$ becomes ${ \bf z } ( t )$ , where we have used a continuous time variable\` ˘ \` ˘ $t \in [ 0 , 1 ]$ for indexing, rather than an integer ˘ $i \in \{ 1 , 2 , \cdots , N \}$ . Let $\begin{array} { r } { { \bf x } \left( \frac { i } { N } \right) = { \bf x } _ { i } } \end{array}$ , $\begin{array} { r } { \sigma \left( \frac { i } { N } \right) ~ = ~ \sigma _ { i } } \end{array}$ , and $\begin{array} { r } { { \bf z } \left( \frac { i } { N } \right) = { \bf z } _ { i } } \end{array}$ for ( $i = 1 , 2 , \cdots , N$ . We can rewrite Eq. (20) as follows with $\Delta t \ = \ { \textstyle { \frac { 1 } { N } } }$ and $\begin{array} { r } { t \in \left\{ 0 , \frac { 1 } { N } , \cdot \cdot \cdot , \frac { N - 1 } { N } \right\} } \end{array}$ :

$$
\mathbf { x } ( t + \Delta t ) = \mathbf { x } ( t ) + \sqrt { \sigma ^ { 2 } ( t + \Delta t ) - \sigma ^ { 2 } ( t ) } \mathbf { z } ( t ) \approx \mathbf { x } ( t ) + \sqrt { \frac { \mathrm { d } \left[ \sigma ^ { 2 } ( t ) \right] } { \mathrm { d } t } \Delta t } \mathbf { z } ( t ) ,
$$

where the approximate equality holds when $\Delta t \ll 1$ . In the limit of $\Delta t \to 0$ , this converges to

$$
\mathrm { d } \mathbf { x } = \sqrt { \frac { \mathrm { d } \left[ \sigma ^ { 2 } ( t ) \right] } { \mathrm { d } t } } \mathrm { d } \mathbf { w } ,
$$

which is the VE SDE.

For the perturbation kernels $\{ p _ { \alpha _ { i } } ( \mathbf { x } \mid \mathbf { x } _ { 0 } ) \} _ { i = 1 } ^ { N }$ used in DDPM, the discrete Markov chain is

$$
\begin{array} { r } { { \bf x } _ { i } = \sqrt { 1 - \beta _ { i } } { \bf x } _ { i - 1 } + \sqrt { \beta _ { i } } { \bf z } _ { i - 1 } , \quad i = 1 , \cdots , N , } \end{array}
$$

where $\mathbf z _ { i - 1 } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ . To obtain the limit of this Markov chain when $N  \infty$ , we define an auxiliary set of noise scales $\{ \bar { \beta } _ { i } = N \beta _ { i } \} _ { i = 1 } ^ { N }$ , and re-write Eq. (22) as below

$$
\mathbf { x } _ { i } = \sqrt { 1 - \frac { \bar { \beta } _ { i } } { N } } \mathbf { x } _ { i - 1 } + \sqrt { \frac { \bar { \beta } _ { i } } { N } } \mathbf { z } _ { i - 1 } , \quad i = 1 , \cdots , N .
$$

In the limit of $N  \infty$ , $\{ \bar { \beta } _ { i } \} _ { i = 1 } ^ { N }$ becomes a function $\beta ( t )$ indexed by $t \in [ 0 , 1 ]$ . Let $\textstyle \beta \left( { \frac { i } { N } } \right) = { \bar { \beta } } _ { i }$ $\mathbf { x } \big ( \frac { i } { N } \big ) = \mathbf { x } _ { i }$ , $\mathbf z ( \frac { i } { N } ) = \mathbf z _ { i }$ . We can rewrite the Markov chain Eq. (23) as the following with $\begin{array} { r } { \Delta t { } = \frac { 1 } { N } } \end{array}$ Nand $t \in \{ 0 , 1 , \cdots , \frac { N - 1 } { N } \}$ :

$$
\begin{array} { l } { { \displaystyle { \bf x } ( t + \Delta t ) = \sqrt { 1 - \beta ( t + \Delta t ) \Delta t } { \bf x } ( t ) + \sqrt { \beta ( t + \Delta t ) \Delta t } { \bf z } ( t ) } } \\ { ~ \approx { \bf x } ( t ) - \frac { 1 } { 2 } \beta ( t + \Delta t ) \Delta t { \bf x } ( t ) + \sqrt { \beta ( t + \Delta t ) \Delta t } { \bf z } ( t ) } \\ { ~ \approx { \bf x } ( t ) - \frac { 1 } { 2 } \beta ( t ) \Delta t { \bf x } ( t ) + \sqrt { \beta ( t ) \Delta t } { \bf z } ( t ) , } \end{array}
$$

where the approximate equality holds when $\Delta t \ll 1$ . Therefore, in the limit of $\Delta t \to 0$ , Eq. (24) converges to the following VP SDE:

$$
\mathrm d \mathbf x = - \frac { 1 } { 2 } \beta ( t ) \mathbf x \mathrm d t + \sqrt { \beta ( t ) } \mathrm d \mathbf w .
$$

So far, we have demonstrated that the noise perturbations used in SMLD and DDPM correspond to discretizations of VE and VP SDEs respectively. The VE SDE always yields a process with exploding variance when $t \to \infty$ . In contrast, the VP SDE yields a process with bounded variance. In addition, the process has a constant unit variance for all $t \in [ 0 , \infty )$ when $p ( \mathbf { x } ( 0 ) )$ has a unit variance. Since the VP SDE has affine drift and diffusion coefficients, we can use Eq. (5.51) in Sarkk ¨ a & Solin ¨ (2019) to obtain an ODE that governs the evolution of variance

$$
\frac { \mathrm { d } \Sigma _ { \mathrm { V P } } ( t ) } { \mathrm { d } t } = \beta ( t ) ( { \bf I } - \Sigma _ { \mathrm { V P } } ( t ) ) ,
$$

where $\Sigma _ { \operatorname { V P } } ( t ) : = \operatorname { C o v } [ \mathbf { x } ( t ) ]$ for $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { 1 }$ obeying a VP SDE. Solving this ODE, we obtain

$$
\begin{array} { r } { \Sigma _ { \mathrm { V P } } ( t ) = \mathbf I + e ^ { \int _ { 0 } ^ { t } { - \beta ( s ) \mathrm { d } s } } \big ( \Sigma _ { \mathrm { V P } } ( 0 ) - \mathbf I \big ) , } \end{array}
$$

from which it is clear that the variance $\pmb { \Sigma } _ { \mathrm { V P } } ( t )$ is always bounded given $\pmb { \Sigma } _ { \mathrm { V P } } ( 0 )$ . Moreover, $\begin{array} { r } { \Sigma _ { \mathrm { V P } } ( t ) \equiv } \end{array}$ I if $\Sigma _ { \mathrm { { V P } } } ( 0 ) = { \bf I }$ . Due to this difference, we name Eq. (9) as the Variance Exploding $( V E ) S D E$ , and Eq. (11) the Variance Preserving $( V P ) S D E$ .

Inspired by the VP SDE, we propose a new SDE called the sub-VP SDE, namely

$$
\mathrm { d } \mathbf { x } = - \frac { 1 } { 2 } \beta ( t ) \mathbf { x } \mathrm { d } t + \sqrt { \beta ( t ) ( 1 - e ^ { - 2 \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } ) } \mathrm { d } \mathbf { w } .
$$

Following standard derivations, it is straightforward to show that $\mathbb { E } [ { \bf x } ( t ) ]$ is the same for both VP and sub-VP SDEs; the variance function of sub-VP SDEs is different, given by

$$
\begin{array} { r } { \Sigma _ { \mathrm { s u b - V P } } ( t ) = \mathbf { I } + e ^ { - 2 \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } \mathbf { I } + e ^ { - \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } ( \Sigma _ { \mathrm { s u b - V P } } ( 0 ) - 2 \mathbf { I } ) , } \end{array}
$$

where $\Sigma _ { \mathrm { s u b - V P } } ( t ) : = \mathrm { C o v } [ { \bf x } ( t ) ]$ for a process $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { 1 }$ obtained by solving Eq. (27). In addition, we observe that (i) $\Sigma _ { \mathrm { s u b - V P } } ( t ) \preccurlyeq \Sigma _ { \mathrm { V P } } ( t )$ for all $t \geqslant 0$ with $\Sigma _ { \mathrm { s u b - V P } } \dot { ( } 0 ) = \bar { \Sigma _ { \mathrm { V P } } } ( \bar { 0 } )$ and shared $\beta ( s )$ ; and (ii) $\begin{array} { r } { \operatorname* { l i m } _ { t \to \infty } \Sigma _ { \mathrm { s u b - V P } } ( t ) = \operatorname* { l i m } _ { t \to \infty } \Sigma _ { \mathrm { V P } } ( t ) = \mathbf { I } } \end{array}$ if $\begin{array} { r } { \operatorname* { l i m } _ { t  \infty } \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s = \infty } \end{array}$ . The former is why we name Eq. (27) the sub-VP SDE—its variance is always upper bounded by the corresponding VP SDE. The latter justifies the use of sub-VP SDEs for score-based generative modeling, since they can perturb any data distribution to standard Gaussian under suitable conditions, just like VP SDEs.

VE, VP and sub-VP SDEs all have affine drift coefficients. Therefore, their perturbation kernels $p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ are all Gaussian and can be computed with Eqs. (5.50) and (5.51) in Sarkk ¨ a & Solin ¨ (2019):

$$
p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) = \left\{ \begin{array} { l l } { \mathcal { N } \big ( \mathbf { x } ( t ) ; \mathbf { x } ( 0 ) , [ \sigma ^ { 2 } ( t ) - \sigma ^ { 2 } ( 0 ) ] \mathbf { I } \big ) , } & { \quad \mathrm { ( V E S ) } } \\ { \mathcal { N } \big ( \mathbf { x } ( t ) ; \mathbf { x } ( 0 ) e ^ { - \frac { 1 } { 2 } \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } , \mathbf { I } - \mathbf { I } e ^ { - \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } \big ) } & { \quad \mathrm { ( V P S ) } } \\ { \mathcal { N } \big ( \mathbf { x } ( t ) ; \mathbf { x } ( 0 ) e ^ { - \frac { 1 } { 2 } \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } , [ 1 - e ^ { - \int _ { 0 } ^ { t } \beta ( s ) \mathrm { d } s } ] ^ { 2 } \mathbf { I } \big ) } & { \quad \mathrm { ( s u b - V I ) } } \end{array} \right.
$$

As a result, all SDEs introduced here can be efficiently trained with the objective in Eq. (7).

# C SDES IN THE WILD

Below we discuss concrete instantiations of VE and VP SDEs whose discretizations yield SMLD and DDPM models, and the specific sub-VP SDE used in our experiments. In SMLD, the noise scales $\{ \sigma _ { i } \} _ { i = 1 } ^ { N }$ is typically a geometric sequence where $\sigma _ { \mathrm { m i n } }$ is fixed to 0.01 and $\sigma _ { \mathrm { m a x } }$ is chosen according to Technique 1 in Song & Ermon (2020). Usually, SMLD models normalize image inputs to the range $[ 0 , 1 ]$ . Since $\{ \sigma _ { i } \} _ { i = 1 } ^ { N }$ is a geometric sequence, we have $\begin{array} { r } { \sigma \big ( \frac { i } { N } \big ) = \sigma _ { i } = \sigma _ { \operatorname* { m i n } } \left( \frac { \overline { { \sigma } } _ { \operatorname* { m a x } } } { \sigma _ { \operatorname* { m i n } } } \right) ^ { \frac { - 1 - 1 } { N - 1 } } } \end{array}$ for $i = 1 , 2 , \cdots , N$ . In the limit of $N  \infty$ , we have $\begin{array} { r } { \sigma ( t ) = \sigma _ { \mathrm { m i n } } \left( \frac { \sigma _ { \mathrm { m a x } } } { \sigma _ { \mathrm { m i n } } } \right) ^ { t } } \end{array}$ for $t \in ( 0 , 1 ]$ . The corresponding VE SDE is

$$
\mathrm { d } \mathbf { x } = \sigma _ { \operatorname* { m i n } } \left( \frac { \sigma _ { \operatorname* { m a x } } } { \sigma _ { \operatorname* { m i n } } } \right) ^ { t } \sqrt { 2 \log \frac { \sigma _ { \operatorname* { m a x } } } { \sigma _ { \operatorname* { m i n } } } } \mathrm { d } \mathbf { w } , \quad t \in ( 0 , 1 ] ,
$$

and the perturbation kernel can be derived via Eq. (29):

$$
p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) = \mathcal { N } \left( \mathbf { x } ( t ) ; \mathbf { x } ( 0 ) , \sigma _ { \operatorname* { m i n } } ^ { 2 } \Big ( \frac { \sigma _ { \operatorname* { m a x } } } { \sigma _ { \operatorname* { m i n } } } \Big ) ^ { 2 t } \mathbf { I } \right) , \quad t \in ( 0 , 1 ] .
$$

There is one subtlety when $t = 0$ : by definition, $\sigma ( 0 ) = \sigma _ { 0 } = 0$ (following the convention in Eq. (20)), but $\sigma ( 0 ^ { + } ) : = \mathrm { l i m } _ { t  0 ^ { + } } \sigma ( t ) = \sigma _ { \mathrm { m i n } } \stackrel { . } { = } 0$ . In other words, $\sigma ( t )$ for SMLD is not differentiable since $\sigma ( 0 ) \neq \sigma ( 0 ^ { + } )$ , causing the VE SDE in Eq. (21) undefined for $t = 0$ . In practice, we bypass this issue by always solving the SDE and its associated probability flow ODE in the range $t \in [ \epsilon , 1 ]$ for some small constant $\epsilon > 0$ , and we use $\epsilon = 1 0 ^ { - 5 }$ in our VE SDE experiments.

![](images/1a59828a2830e73c403d8cb968ce9baf037768938f56240b3769d4afa2ec7efb.jpg)  
Figure 5: Discrete-time perturbation kernels and our continuous generalizations match each other almost exactly. (a) compares the variance of perturbation kernels for SMLD and VE SDE; (b) compares the scaling factors of means of perturbation kernels for DDPM and VP SDE; and (c) compares the variance of perturbation kernels for DDPM and VP SDE.

For DDPM models, $\{ \beta _ { i } \} _ { i = 1 } ^ { N }$ is typically an arithmetic sequence where $\begin{array} { r } { \beta _ { i } = \frac { \bar { \beta } _ { \mathrm { m i n } } } { N } + \frac { i - 1 } { N ( N - 1 ) } ( \bar { \beta } _ { \mathrm { m a x } } - } \end{array}$ $i = 1 , 2 , \cdots , N$ for $t \in [ 0 , 1 ]$ in the limit of $N  \infty$ . This corresponds to the following instantiation of the VP SDE:

$$
\mathrm { d } \mathbf { x } = - \frac { 1 } { 2 } ( \bar { \beta } _ { \operatorname* { m i n } } + t ( \bar { \beta } _ { \operatorname* { m a x } } - \bar { \beta } _ { \operatorname* { m i n } } ) ) \mathbf { x } \mathrm { d } t + \sqrt { \bar { \beta } _ { \operatorname* { m i n } } + t ( \bar { \beta } _ { \operatorname* { m a x } } - \bar { \beta } _ { \operatorname* { m i n } } ) } \mathrm { d } \mathbf { w } , \quad t \in [ 0 , 1 ] ,
$$

where $\mathbf { x } ( 0 ) \sim p _ { \mathrm { d a t a } } ( \mathbf { x } )$ . In our experiments, we let $\bar { \beta } _ { \mathrm { m i n } } = 0 . 1$ and $\bar { \beta } _ { \operatorname* { m a x } } = 2 0$ to match the settings in Ho et al. (2020). The perturbation kernel is given by

$$
\begin{array} { r l } & { p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) } \\ & { \qquad = \mathcal { N } \left( \mathbf { x } ( t ) ; e ^ { - \frac { 1 } { 4 } t ^ { 2 } ( \bar { \beta } _ { \operatorname* { m a x } } - \bar { \beta } _ { \operatorname* { m i n } } ) - \frac { 1 } { 2 } t \bar { \beta } _ { \operatorname* { m i n } } } \mathbf { x } ( 0 ) , \mathbf { I } - \mathbf { I } e ^ { - \frac { 1 } { 2 } t ^ { 2 } ( \bar { \beta } _ { \operatorname* { m a x } } - \bar { \beta } _ { \operatorname* { m i n } } ) - t \bar { \beta } _ { \operatorname* { m i n } } } \right) , \quad t \in [ 0 , 1 ] . } \end{array}
$$

For DDPM, there is no discontinuity issue with the corresponding VP SDE; yet, there are numerical instability issues for training and sampling at $t = 0$ , due to the vanishing variance of ${ \bf x } ( t )$ as $t \to 0$ . Therefore, same as the VE SDE, we restrict computation to $t \in [ \epsilon , 1 ]$ for a small $\epsilon > 0$ . For sampling, we choose $\epsilon = 1 0 ^ { - 3 }$ so that the variance of ${ \bf x } ( \epsilon )$ in VP SDE matches the variance of $\mathbf { x } _ { 1 }$ in DDPM; for training and likelihood computation, we adopt $\epsilon = 1 0 ^ { - 5 }$ which empirically gives better results.

As a sanity check for our SDE generalizations to SMLD and DDPM, we compare the perturbation kernels of SDEs and original discrete Markov chains in Fig. 5. The SMLD and DDPM models both use $N = 1 0 0 0$ noise scales. For SMLD, we only need to compare the variances of perturbation kernels since means are the same by definition. For DDPM, we compare the scaling factors of means and the variances. As demonstrated in Fig. 5, the discrete perturbation kernels of original SMLD and DDPM models align well with perturbation kernels derived from VE and VP SDEs.

For sub-VP SDEs, we use exactly the same $\beta ( t )$ as VP SDEs. This leads to the following perturbation kernel

$$
\begin{array} { r l } & { p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) ) } \\ & { \qquad = { \mathcal { N } } \left( \mathbf { x } ( t ) ; e ^ { - \frac { 1 } { 4 } t ^ { 2 } ( \hat { \beta } _ { \operatorname* { m a x } } - \hat { \beta } _ { \operatorname* { m i n } } ) - \frac { 1 } { 2 } t \hat { \beta } _ { \operatorname* { m i n } } } \mathbf { x } ( 0 ) , [ 1 - e ^ { - \frac { 1 } { 2 } t ^ { 2 } ( \hat { \beta } _ { \operatorname* { m a x } } - \hat { \beta } _ { \operatorname* { m i n } } ) - t \hat { \beta } _ { \operatorname* { m i n } } } ] ^ { 2 } \mathbf { I } \right) , \quad t \in [ 0 , 1 ] . } \end{array}
$$

We also restrict numerical computation to the same interval of $[ \epsilon , 1 ]$ as VP SDEs.

Empirically, we observe that smaller $\epsilon$ generally yields better likelihood values for all SDEs. For sampling, it is important to use an appropriate $\epsilon$ for better Inception scores and FIDs, although samples across different $\epsilon$ look visually the same to human eyes.

# D PROBABILITY FLOW ODE

# D.1 DERIVATION

The idea of probability flow ODE is inspired by Maoutsa et al. (2020), and one can find the derivation of a simplified case therein. Below we provide a derivation for the fully general ODE in Eq. (17). We

consider the SDE in Eq. (15), which possesses the following form:

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \mathbf { w } ,
$$

where $\mathbf { f } ( \cdot , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d }$ and $\mathbf { G } ( \cdot , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d \times d }$ . The marginal probability density $p _ { t } ( \mathbf { x } ( t ) )$ evolves according to Kolmogorov’s forward equation (Fokker-Planck equation) (Øksendal, 2003)

$$
\frac { \hat { c } p _ { t } ( { \bf x } ) } { \hat { c } t } = - \sum _ { i = 1 } ^ { d } \frac { \hat { c } } { \hat { c } x _ { i } } [ f _ { i } ( { \bf x } , t ) p _ { t } ( { \bf x } ) ] + \frac { 1 } { 2 } \sum _ { i = 1 } ^ { d } \sum _ { j = 1 } ^ { d } \frac { \hat { c } ^ { 2 } } { \hat { c } x _ { i } \hat { c } x _ { j } } \Big [ \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) p _ { t } ( { \bf x } ) \Big ] .
$$

We can easily rewrite Eq. (35) to obtain

$$
\begin{array} { l } { \displaystyle \frac { \hat { c } p _ { t } ( { \bf x } ) } { \hat { \sigma } t } = - \sum _ { i = 1 } ^ { d } \frac { \hat { \sigma } } { { \hat { \sigma } x _ { i } } } [ f _ { i } ( { \bf x } , t ) p _ { t } ( { \bf x } ) ] + \frac { 1 } { 2 } \sum _ { i = 1 } ^ { d } \sum _ { j = 1 } ^ { d } \frac { \hat { \sigma } ^ { 2 } } { { \hat { \sigma } x _ { i } } { \hat { \sigma } x _ { j } } } \Big [ \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) p _ { t } ( { \bf x } ) \Big ] } \\ { \displaystyle = - \sum _ { i = 1 } ^ { d } \frac { \hat { \sigma } } { { \hat { \sigma } x _ { i } } } [ f _ { i } ( { \bf x } , t ) p _ { t } ( { \bf x } ) ] + \frac { 1 } { 2 } \sum _ { i = 1 } ^ { d } \frac { \hat { \sigma } } { { \hat { \sigma } x _ { i } } } \Big [ \sum _ { j = 1 } ^ { d } \frac { \hat { \sigma } } { { \hat { \sigma } x _ { j } } } \Big [ \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) p _ { t } ( { \bf x } ) \Big ] \Big ] . } \end{array}
$$

Note that

$$
\begin{array} { r l } & { \displaystyle \sum _ { j = 1 } ^ { d } \frac { \hat { \sigma } } { \hat { \sigma } x _ { j } } \Big [ \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) p _ { t } ( { \bf x } ) \Big ] } \\ & { \displaystyle = \sum _ { j = 1 } ^ { d } \frac { \hat { \sigma } } { \partial x _ { j } } \Big [ \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) \Big ] p _ { t } ( { \bf x } ) + \sum _ { j = 1 } ^ { d } \sum _ { k = 1 } ^ { d } G _ { i k } ( { \bf x } , t ) G _ { j k } ( { \bf x } , t ) p _ { t } ( { \bf x } ) \frac { \hat { \sigma } } { \hat { \sigma } x _ { j } } \log p _ { t } ( { \bf x } ) } \\ & { \displaystyle = p _ { t } ( { \bf x } ) \nabla \cdot \big [ { \bf G } ( { \bf x } , t ) { \bf G } ( { \bf x } , t ) ^ { \top } \big ] + p _ { t } ( { \bf x } ) { \bf G } ( { \bf x } , t ) { \bf G } ( { \bf x } , t ) ^ { \top } \nabla _ { \bf x } \log p _ { t } ( { \bf x } ) , } \end{array}
$$

based on which we can continue the rewriting of Eq. (36) to obtain

$$
\begin{array} { r l r } { \frac { \partial \rho _ { \phi } ( \mathbf x ) } { \partial t } - \displaystyle - \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \left[ f _ { i } ( \mathbf x , \phi ) p _ { i } ( \mathbf x ) \right] + \frac { 1 } { 2 } \left. \frac { \partial ^ { 2 } } { \partial x _ { i } } \left[ \displaystyle \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \right| \displaystyle \sum _ { j = 1 } ^ { k } \frac { \partial } { \partial x _ { j } } \right| \displaystyle \sum _ { k = 1 } ^ { k } G _ { i i } ( \mathbf x , t ) G _ { j k } ( \mathbf x , t ) p _ { i } ( \mathbf x ) \right] \Big | } & \\ & { } & { = - \displaystyle \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \left[ f _ { i } ( \mathbf x , t ) p _ { i } ( \mathbf x ) \right] } \\ & { } & { + \displaystyle \frac { 1 } { 2 } \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \left[ p _ { i } ( \mathbf x ) \nabla \cdot \left[ \mathbf G ( \mathbf x , t ) \mathbf G ( \mathbf x , t ) ^ { \top } \right] + p _ { i } ( \mathbf x ) G ( \mathbf x , t ) G ( \mathbf x , t ) ^ { \top } \nabla _ { \mathbf x } \log p _ { i } ( \mathbf x ) \right] } \\ & { } & { = - \displaystyle \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \left\{ \int _ { 0 } ^ { t } ( \mathbf x , \phi ) \theta ( \mathbf x ) \right. } \\ & { } & { - \displaystyle \frac { 1 } { 2 } \left[ \nabla \cdot \left[ \mathbf G ( \mathbf x , t ) \phi ( \mathbf x , t ) ^ { \top } \right] + \mathbf G ( \mathbf x , t ) G ( \mathbf x , t ) ^ { \top } \nabla _ { \mathbf x } \log p _ { i } ( \mathbf x ) \right\} p _ { i } ( \mathbf x ) } \\ & { } &  - \displaystyle \sum _ { i = 1 } ^ { n } \frac { \partial } { \partial x _ { i } } \left[ \hat { f } _ { i } ( \mathbf x , t ) p  \end{array}
$$

where we define

$$
\tilde { \mathbf { f } } ( \mathbf { x } , t ) : = \mathbf { f } ( \mathbf { x } , t ) - \frac { 1 } { 2 } \nabla \cdot \left[ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \right] - \frac { 1 } { 2 } \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) .
$$

Inspecting Eq. (37), we observe that it equals Kolmogorov’s forward equation of the following SDE with $\tilde { \mathbf { G } } ( \mathbf { x } , t ) : = \mathbf { 0 }$ (Kolmogorov’s forward equation in this case is also known as the Liouville equation.)

$$
\mathrm { d } \mathbf { x } = \tilde { \mathbf { f } } ( \mathbf { x } , t ) \mathrm { d } t + \tilde { \mathbf { G } } ( \mathbf { x } , t ) \mathrm { d } \mathbf { w } ,
$$

which is essentially an ODE:

$$
\mathrm { d } \mathbf { x } = \tilde { \mathbf { f } } ( \mathbf { x } , t ) \mathrm { d } t ,
$$

same as the probability flow ODE given by Eq. (17). Therefore, we have shown that the probability flow ODE Eq. (17) induces the same marginal probability density $p _ { t } ( \mathbf { x } )$ as the SDE in Eq. (15).

The probability flow ODE in Eq. (17) has the following form when we replace the score $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ with the time-dependent score-based model " $\mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , t )$ :

$$
\mathbf { d x } = \underbrace { \left. \mathbf { f } ( \mathbf { x } , t ) - \frac { 1 } { 2 } \nabla \cdot \left[ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \right] - \frac { 1 } { 2 } \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \mathbf { s } _ { \theta } ( \mathbf { x } , t ) \right. } _ { = : \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t ) } \mathrm { d } t .
$$

With the instantaneous change of variables formula (Chen et al., 2018), we can compute the loglikelihood of $p _ { 0 } ( \mathbf { x } )$ using

$$
\log p _ { 0 } ( \mathbf { x } ( 0 ) ) = \log p _ { T } ( \mathbf { x } ( T ) ) + \int _ { 0 } ^ { T } \nabla \cdot \tilde { \mathbf { f } } _ { \pmb { \theta } } ( \mathbf { x } ( t ) , t ) \mathrm { d } t ,
$$

where the random variable ${ \bf x } ( t )$ as a function of $t$ can be obtained by solving the probability flow ODE in Eq. (38). In many cases computing $\nabla \cdot \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t )$ is expensive, so we follow Grathwohl et al. (2018) to estimate it with the Skilling-Hutchinson trace estimator (Skilling, 1989; Hutchinson, 1990). In particular, we have

$$
\begin{array} { r } { \nabla \cdot \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t ) = \mathbb { E } _ { p ( \epsilon ) } [ \epsilon ^ { \top } \nabla \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t ) \epsilon ] , } \end{array}
$$

where $\nabla \mathbf { \tilde { f } } _ { \theta }$ denotes the Jacobian of $\tilde { \mathbf { f } } _ { \pmb { \theta } } ( \cdot , t )$ , and the random variable $\epsilon$ satisfies $\mathbb { E } _ { p ( \epsilon ) } [ \epsilon ] = \mathbf { 0 }$ and $\mathrm { C o v } _ { p ( \epsilon ) } [ \epsilon ] = \mathbf { I }$ . The vector-Jacobian product $\epsilon ^ { \top } \nabla \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t )$ can be efficiently computed using reversemode automatic differentiation, at approximately the same cost as evaluating $\tilde { \mathbf { f } } _ { \pmb { \theta } } ( \mathbf { x } , t )$ . As a result, we can sample $\epsilon \sim p ( \epsilon )$ and then compute an efficient unbiased estimate to $\nabla \cdot \tilde { \mathbf { f } } _ { \pmb { \theta } } ( \mathbf { x } , t )$ using $\epsilon ^ { \top } \nabla \tilde { \mathbf { f } } _ { \theta } ( \mathbf { x } , t ) \epsilon$ . Since this estimator is unbiased, we can attain an arbitrarily small error by averaging over a sufficient number of runs. Therefore, by applying the Skilling-Hutchinson estimator Eq. (40) to Eq. (39), we can compute the log-likelihood to any accuracy.

In our experiments, we use the RK45 ODE solver (Dormand & Prince, 1980) provided by scipy.integrate.solve_ivp in all cases. The bits/dim values in Table 2 are computed with $\mathsf { a t o l } \mathop { = } 1 \mathsf { e } ^ { - 5 }$ and $\mathtt { r t o l } { = } 1 { \ : } \mathrm { e } ^ { - 5 }$ , same as Grathwohl et al. (2018). To give the likelihood results of our models in Table 2, we average the bits/dim obtained on the test dataset over five different runs with $\epsilon = 1 0 ^ { - 5 }$ (see definition of $\epsilon$ in Appendix C).

# D.3 PROBABILITY FLOW SAMPLING

Suppose we have a forward SDE

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + \mathbf { G } ( t ) \mathrm { d } \mathbf { w } ,
$$

and one of its discretization

$$
\mathbf { x } _ { i + 1 } = \mathbf { x } _ { i } + \mathbf { f } _ { i } ( \mathbf { x } _ { i } ) + \mathbf { G } _ { i } \mathbf { z } _ { i } , \quad i = 0 , 1 , \cdots , N - 1 ,
$$

where $\mathbf z _ { i } \sim \mathcal { N } ( \mathbf 0 , \mathbf I )$ . We assume the discretization schedule of time is fixed beforehand, and thus we absorb the dependency on $\Delta t$ into the notations of $\mathbf { f } _ { i }$ and $\mathbf { G } _ { i }$ . Using Eq. (17), we can obtain the following probability flow ODE:"

$$
\mathrm { d } \mathbf { x } = \left\{ \mathbf { f } ( \mathbf { x } , t ) - \frac { 1 } { 2 } \mathbf { G } ( t ) \mathbf { G } ( t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) \right\} \mathrm { d } t .
$$

We may employ any numerical method to integrate the probability flow ODE backwards in time for sample generation. In particular, we propose a discretization in a similar functional form to Eq. (41):

$$
\mathbf { x } _ { i } = \mathbf { x } _ { i + 1 } - \mathbf { f } _ { i + 1 } ( \mathbf { x } _ { i + 1 } ) + \frac { 1 } { 2 } \mathbf { G } _ { i + 1 } \mathbf { G } _ { i + 1 } ^ { \top } \mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } _ { i + 1 } , i + 1 ) , \quad i = 0 , 1 , \cdots , N - 1 ,
$$

where the score-based model $\mathbf { s } _ { \pmb { \theta } ^ { * } } ( \mathbf { x } _ { i } , i )$ is conditioned on the iteration number $i$ . This is a deterministic iteration rule. Unlike reverse diffusion samplers or ancestral sampling, there is no additional randomness once the initial sample $\mathbf { x } _ { N }$ is obtained from the prior distribution. When applied to SMLD models, we can get the following iteration rule for probability flow sampling:

$$
\mathbf { x } _ { i } = \mathbf { x } _ { i + 1 } + { \frac { 1 } { 2 } } ( \sigma _ { i + 1 } ^ { 2 } - \sigma _ { i } ^ { 2 } ) \mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } _ { i + 1 } , \sigma _ { i + 1 } ) , \quad i = 0 , 1 , \cdots , N - 1 .
$$

Similarly, for DDPM models, we have

$$
\mathbf { x } _ { i } = ( 2 - \sqrt { 1 - \beta _ { i + 1 } } ) \mathbf { x } _ { i + 1 } + \frac { 1 } { 2 } \beta _ { i + 1 } \mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } _ { i + 1 } , i + 1 ) , \quad i = 0 , 1 , \cdots , N - 1 .
$$

# D.4 SAMPLING WITH BLACK-BOX ODE SOLVERS

For producing figures in Fig. 3, we use a DDPM model trained on $2 5 6 \times 2 5 6$ CelebA-HQ with the same settings in Ho et al. (2020). All FID scores of our models in Table 2 are computed on samples from the RK45 ODE solver implemented in scipy.integrate.solve_ivp with a $\mathtt { \ c o l = 1 e - 5 }$ and $\mathtt { r t o l } { = } 1 \mathtt { e } { - } 5$ . We use $\epsilon = 1 0 ^ { - 5 }$ for VE SDEs and $\epsilon = 1 0 ^ { - 3 }$ for VP SDEs (see also Appendix C).

Aside from the interpolation results in Fig. 3, we demonstrate more examples of latent space manipulation in Fig. 6, including interpolation and temperature scaling. The model tested here is a DDPM model trained with the same settings in Ho et al. (2020).

Although solvers for the probability flow ODE allow fast sampling, their samples typically have higher (worse) FID scores than those from SDE solvers if no corrector is used. We have this empirical observation for both the discretization strategy in Appendix D.3, and black-box ODE solvers introduced above. Moreover, the performance of probability flow ODE samplers depends on the choice of the SDE—their sample quality for VE SDEs is much worse than VP SDEs especially for high-dimensional data.

# D.5 UNIQUELY IDENTIFIABLE ENCODING

As a sanity check, we train two models (denoted as “Model A” and “Model B”) with different architectures using the VE SDE on CIFAR-10. Here Model A is an ${ \mathrm { N C S N } } { + + }$ model with 4 layers per resolution trained using the continuous objective in Eq. (7), and Model B is all the same except that it uses 8 layers per resolution. Model definitions are in Appendix H.

We report the latent codes obtained by Model A and Model B for a random CIFAR-10 image in Fig. 7. In Fig. 8, we show the dimension-wise differences and correlation coefficients between latent encodings on a total of 16 CIFAR-10 images. Our results demonstrate that for the same inputs, Model A and Model B provide encodings that are close in every dimension, despite having different model architectures and training runs.

# E REVERSE DIFFUSION SAMPLING

Given a forward SDE

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + \mathbf { G } ( t ) \mathrm { d } \mathbf { w } ,
$$

and suppose the following iteration rule is a discretization of it:

$$
\mathbf { x } _ { i + 1 } = \mathbf { x } _ { i } + \mathbf { f } _ { i } ( \mathbf { x } _ { i } ) + \mathbf { G } _ { i } \mathbf { z } _ { i } , \quad i = 0 , 1 , \cdots , N - 1
$$

where $\mathbf z _ { i } \sim \mathcal { N } ( \mathbf 0 , \mathbf I )$ . Here we assume the discretization schedule of time is fixed beforehand, and thus we can absorb it into the notations of $\mathbf { f } _ { i }$ and $\mathbf { G } _ { i }$ .

Based on Eq. (45), we propose to discretize the reverse-time SDE

$$
\mathrm { d } \mathbf { x } = [ \mathbf { f } ( \mathbf { x } , t ) - \mathbf { G } ( t ) \mathbf { G } ( t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) ] \mathrm { d } t + \mathbf { G } ( t ) \mathrm { d } \bar { \mathbf { w } } ,
$$

with a similar functional form, which gives the following iteration rule for $i \in \{ 0 , 1 , \cdots , N - 1 \}$

$$
\begin{array} { r } { \mathbf { x } _ { i } = \mathbf { x } _ { i + 1 } - \mathbf { f } _ { i + 1 } \big ( \mathbf { x } _ { i + 1 } \big ) + \mathbf { G } _ { i + 1 } \mathbf { G } _ { i + 1 } ^ { \top } \mathbf { s } _ { \theta ^ { * } } \big ( \mathbf { x } _ { i + 1 } , i + 1 \big ) + \mathbf { G } _ { i + 1 } \mathbf { z } _ { i + 1 } , } \end{array}
$$

where our trained score-based model $\mathbf { s } _ { \pmb { \theta } ^ { * } } ( \mathbf { x } _ { i } , i )$ is conditioned on iteration number $i$ .

When applying Eq. (46) to Eqs. (10) and (20), we obtain a new set of numerical solvers for the reverse-time VE and VP SDEs, resulting in sampling algorithms as shown in the “predictor” part of Algorithms 2 and 3. We name these sampling methods (that are based on the discretization strategy in Eq. (46)) reverse diffusion samplers.

As expected, the ancestral sampling of DDPM (Ho et al., 2020) (Eq. (4)) matches its reverse diffusion counterpart when $\beta _ { i } \to 0$ for all $i$ (which happens when $\Delta t \to 0$ since $\beta _ { i } = \bar { \beta } _ { i } \Delta t$ , see Appendix B),

![](images/1f3174b5f1e1f56ee49b58982b2575fef4bce0aee5a60bec31db4a432b69326d.jpg)  
Figure 6: Samples from the probability flow ODE for VP SDE on $2 5 6 \times 2 5 6$ CelebA-HQ. Top: spherical interpolations between random samples. Bottom: temperature rescaling (reducing norm of embedding).

![](images/7ba55bcf3aa527d150b28dbb5b1fbf267d746f69ab2893c3701dc5b043194f6f.jpg)  
Figure 7: Comparing the first 100 dimensions of the latent code obtained for a random CIFAR-10 image. “Model $\mathbf { A } ^ { \prime \prime }$ and “Model $\mathbf { B } ^ { \ast }$ are separately trained with different architectures.

![](images/959f01f6bce42e4e9a035f0cf9e6ebd4bed5958d69cdbfaee1273c3eb59490d4.jpg)  
Figure 8: Left: The dimension-wise difference between encodings obtained by Model A and B. As a baseline, we also report the difference between shuffled representations of these two models. Right: The dimension-wise correlation coefficients of encodings obtained by Model A and Model B.

because

$$
\begin{array} { r l } & { \mathbf { x _ { i } } - \frac { 1 } { \sqrt { 1 - \beta _ { i + 1 } } } ( \mathbf { x _ { i + 1 } } + \beta _ { i + 1 } \mathbf { s _ { i } \phi _ { i } \left( \mathbf { X _ { i + 1 } } , i + 1 \right) } ) + \sqrt { \beta _ { i - 1 } } \mathbf { z _ { i + 1 } } } \\ & { \quad = \left( 1 - \frac { 1 } { 2 } \delta _ { i + 1 } + \sigma \delta _ { i + 1 } \right) \Big ( \mathbf { x _ { i + 1 } } + \beta _ { i + 1 } \mathbf { s _ { i } \phi _ { i } \left( \mathbf { X _ { i + 1 } } , i - 1 \right) } ) + \sqrt { \beta _ { i + 1 } } \mathbf { z _ { i + 1 } } } \\ & { \quad \approx \left( 1 \frac { 1 } { 2 } \right) ^ { \alpha } \mathbf { s _ { i } } ( 1 ) \Big ( \mathbf { s _ { i + 1 } } ) \Big ( \beta _ { i + 1 } \mathbf { s _ { i } } \Big ( \mathbf { x _ { i + 1 } } , i + 1 \Big ) \Big ) \uparrow } \\ & { \quad - \left( 1 + \frac { 1 } { 2 } \alpha _ { i + 1 } ^ { 2 } \right) \mathbf { s _ { i + 1 } } + \beta _ { i + 1 } \mathbf { s _ { i } \phi _ { i } \left( \mathbf { x _ { i + 1 } } , i + 1 \right) } + \frac { 1 } { 2 } \beta _ { i + 1 } ^ { 2 } \mathbf { s _ { i } \phi _ { i } \left( \mathbf { x _ { i + 1 } } , i + 1 \right) } + \sqrt { \beta _ { i - 1 } } \mathbf { z _ { i - 1 } } } \\ &  \quad \approx \left( 1 - \frac { 1 } { 2 } \delta _ { i + 1 } \right) \mathbf { s _ { i + 1 } } + \beta _ { i + 1 } \mathbf { s _ { i } \phi _ { i } \left( \mathbf { x _ { i + 1 } } , i + 1 \right) } + \frac { 1 } { 2 } \beta _ { i + 1 } ^ { 2 } \mathbf { s _ { i } \phi _ { i + 1 } \left( \mathbf { x _ { i + 1 } } , i + 1 \right) } + \sqrt \end{array}
$$

Therefore, the original ancestral sampler of Eq. (4) is essentially a different discretization to the same reverse-time SDE. This unifies the sampling method in Ho et al. (2020) as a numerical solver to the reverse-time VP SDE in our continuous framework.

# F ANCESTRAL SAMPLING FOR SMLD MODELS

The ancestral sampling method for DDPM models can also be adapted to SMLD models. Consider a sequence of noise scales $\sigma _ { 1 } < \sigma _ { 2 } < \cdots < \sigma _ { N }$ as in SMLD. By perturbing a data point $\mathbf { x } _ { \mathrm { 0 } }$ with these noise scales sequentially, we obtain a Markov chain $\mathbf { x } _ { 0 } \to \mathbf { x } _ { 1 } \to \cdot \cdot \cdot \to \mathbf { x } _ { N }$ , where

$$
p ( \mathbf { x } _ { i } \mid \mathbf { x } _ { i - 1 } ) = { \mathcal { N } } ( \mathbf { x } _ { i } ; \mathbf { x } _ { i - 1 } , ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) \mathbf { I } ) , \quad i = 1 , 2 , \cdots , N .
$$

# Algorithm 1 Predictor-Corrector (PC) sampling

# Require:

$N$ : Number of discretization steps for the reverse-time SDE $M$ : Number of corrector steps 1: Initialize $\mathbf { x } _ { N } \sim p _ { T } ( \mathbf { x } )$ 2: for $i = N - 1$ to 0 do 3: xi Ð Predictorpxi\`1q 4: for $j = 1$ to $M$ do 5: xi Ð Correctorpxiq 6: return $\mathbf { x } _ { \mathrm { 0 } }$

Here we assume $\sigma _ { 0 } = 0$ to simplify notations. Following Ho et al. (2020), we can compute

$$
q ( \mathbf { x } _ { i - 1 } \mid \mathbf { x } _ { i } , \mathbf { x } _ { 0 } ) = { \mathcal { N } } \left( \mathbf { x } _ { i - 1 } ; { \frac { \sigma _ { i - 1 } ^ { 2 } } { \sigma _ { i } ^ { 2 } } } \mathbf { x } _ { i } + \left( 1 - { \frac { \sigma _ { i - 1 } ^ { 2 } } { \sigma _ { i } ^ { 2 } } } \right) \mathbf { x } _ { 0 } , { \frac { \sigma _ { i - 1 } ^ { 2 } ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) } { \sigma _ { i } ^ { 2 } } } \mathbf { I } \right) .
$$

If we parameterize the reverse transition kernel as $p _ { \theta } ( \mathbf { x } _ { i - 1 } \mid \mathbf { x } _ { i } ) = \mathcal { N } ( \mathbf { x } _ { i - 1 } ; \pmb { \mu } _ { \theta } ( \mathbf { x } _ { i } , i ) , \tau _ { i } ^ { 2 } \mathbf { I } )$ , then

$$
\begin{array} { r l } & { L _ { t - 1 } = \mathbb { E } _ { q } \big [ D _ { \mathrm { K L } } \big ( q \big ( \mathbf { x } _ { i - 1 } ~ \big \vert ~ \mathbf { x } _ { i } , \mathbf { x } _ { 0 } \big ) \big ) ~ \big \Vert ~ p _ { \theta } \big ( \mathbf { x } _ { i - 1 } ~ \big \vert ~ \mathbf { x } _ { i } \big ) \big ] } \\ & { \qquad = \mathbb { E } _ { q } \left[ \displaystyle \frac { 1 } { 2 \tau _ { i } ^ { 2 } } \left. \frac { \sigma _ { i - 1 } ^ { 2 } } { \sigma _ { i } ^ { 2 } } \mathbf { x } _ { i } + \left( 1 - \frac { \sigma _ { i - 1 } ^ { 2 } } { \sigma _ { i } ^ { 2 } } \right) \mathbf { x } _ { 0 } - \mu _ { \theta } \big ( \mathbf { x } _ { i } , i \big ) \right. _ { 2 } ^ { 2 } \right] + C } \\ & { \qquad = \mathbb { E } _ { \mathbf { x } _ { 0 } , \mathbf { z } } \left[ \displaystyle \frac { 1 } { 2 \tau _ { i } ^ { 2 } } \left. \mathbf { x } _ { i } ( \mathbf { x } _ { 0 } , \mathbf { z } ) - \frac { \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } } { \sigma _ { i } } \mathbf { z } - \mu _ { \theta } \big ( \mathbf { x } _ { i } \big ( \mathbf { x } _ { 0 } , \mathbf { z } ) , i \big ) \right. _ { 2 } ^ { 2 } \right] + C , } \end{array}
$$

where $L _ { t - 1 }$ is one representative term in the ELBO objective (see Eq. (8) in Ho et al. (2020)), $C$ is a constant that does not depend on $\theta , \mathbf { z } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ , and $\mathbf { x } _ { i } ( \mathbf { x } _ { 0 } , \mathbf { z } ) = \mathbf { x } _ { 0 } + \sigma _ { i } \mathbf { z }$ . We can therefore parameterize $\mu _ { \theta } ( \mathbf { x } _ { i } , i )$ via

$$
\mu _ { \theta } ( \mathbf { x } _ { i } , i ) = \mathbf { x } _ { i } + ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) \mathbf { s } _ { \theta } ( \mathbf { x } _ { i } , i ) ,
$$

where ${ \bf s } _ { \pmb { \theta } } ( { \bf x } _ { i } , i )$ is to estimate $\mathbf { z } / \sigma _ { i }$ . As in Ho et al. (2020), we let $\begin{array} { r } { \tau _ { i } = \sqrt { \frac { \sigma _ { i - 1 } ^ { 2 } ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) } { \sigma _ { i } ^ { 2 } } } } \end{array}$ σ2i´1pσ2i ´σ2i´1q . Through ancestral sampling on $\begin{array} { r } { \prod _ { i = 1 } ^ { N } p _ { \pmb { \theta } } ( \mathbf { x } _ { i - 1 } \mid \mathbf { x } _ { i } ) } \end{array}$ , we obtain the following iteration rule

$$
\mathbf { x } _ { i - 1 } = \mathbf { x } _ { i } + ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) \mathbf { s } _ { \theta ^ { * } } ( \mathbf { x } _ { i } , i ) + \sqrt { \frac { \sigma _ { i - 1 } ^ { 2 } ( \sigma _ { i } ^ { 2 } - \sigma _ { i - 1 } ^ { 2 } ) } { \sigma _ { i } ^ { 2 } } } \mathbf { z } _ { i } , i = 1 , 2 , \cdots , N ,
$$

where $\mathbf { x } _ { N } \sim \mathcal { N } ( \mathbf { 0 } , \sigma _ { N } ^ { 2 } \mathbf { I } )$ , $\pmb { \theta } ^ { * }$ denotes the optimal parameter of $\mathbf { s } _ { \pmb { \theta } }$ , and $\mathbf { z } _ { i } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ . We call Eq. (47) the ancestral sampling method for SMLD models.

# G PREDICTOR-CORRECTOR SAMPLERS

Predictor-Corrector (PC) sampling The predictor can be any numerical solver for the reversetime SDE with a fixed discretization strategy. The corrector can be any score-based MCMC approach. In PC sampling, we alternate between the predictor and corrector, as described in Algorithm 1. For example, when using the reverse diffusion SDE solver (Appendix E) as the predictor, and annealed Langevin dynamics (Song & Ermon, 2019) as the corrector, we have Algorithms 2 and 3 for VE and VP SDEs respectively, where tiuN´1i“0 are step sizes for Langevin dynamics as specified below.

The corrector algorithms We take the schedule of annealed Langevin dynamics in Song & Ermon (2019), but re-frame it with slight modifications in order to get better interpretability and empirical performance. We provide the corrector algorithms in Algorithms 4 and 5 respectively, where we call $r$ the “signal-to-noise” ratio. We determine the step size $\epsilon$ using the norm of the Gaussian noise $\left\| \mathbf { z } \right\| _ { 2 }$ norm of the score-based model $\| \mathbf { s } _ { \pmb { \theta } ^ { * } } \| _ { 2 }$ and the signal-to-noise ratio $r$ . When sampling a large batch of samples together, we replace the norm $\lVert \cdot \rVert _ { 2 }$ with the average norm across the mini-batch. When the batch size is small, we suggest replacing $\left\| \mathbf { z } \right\| _ { 2 }$ with $\sqrt { d }$ , where $d$ is the dimensionality of $\mathbf { z }$ .

<table><tr><td>Algorithm 2 PC sampling (VE SDE)</td><td colspan="3">Algorithm 3 PC sampling (VP SDE)</td></tr><tr><td>1: XN ∼ N (0, σ2axI)</td><td>1: xN ~ N (0, I)</td><td colspan="2"></td></tr><tr><td>2: for i = N − 1 to 0 do</td><td>2: for i = N − 1 to 0 do</td><td colspan="2"></td></tr><tr><td>3: x&#x27; Xi+1 + (σ+1 −σ{)Sθ*(xi+1,σi+1) 4 z∼ N(0,I)</td><td>3 x&#x27;i ← (2 − √1− βi+1)xi+1 + βi+1Sθ*(Xi+1, i + 1)</td><td colspan="2"></td></tr><tr><td>5 Xi ← x&#x27;i + \ σ²z</td><td>4 z ∼ N(0,I) xi ← xi + √βi+1z</td><td>Predictor</td><td></td></tr><tr><td>for j = 1 to M do</td><td>5: 6: for j = 1 to M do</td><td></td><td>Corrector</td></tr><tr><td>7: z~ N(0, I)</td><td>7: z~ N (0, I)</td><td colspan="2"></td></tr><tr><td>8: Xi ← xi + iSθ*(Xi,σi) + √2iZ 9: return x0</td><td>8: Xi ← xi + éiSθ*(xi, i) + √2iz 9: return x0</td><td colspan="2"></td></tr></table>

<table><tr><td>Algorithm 4 Corrector algorithm (VE SDE).</td><td>Algorithm 5 Corrector algorithm (VP SDE).</td></tr><tr><td>Require: {σi}N=1,r, N, M .</td><td>Require: {βi}N=1, {αi}i=1, r, N, M .</td></tr><tr><td>1: x0 ∼ N (0, σ2axI)</td><td>1: xN ∼ N (0, I)</td></tr><tr><td>2: for i ← N to 1 do</td><td>2: for i ← N to 1 do</td></tr><tr><td>3: for j ← 1 to M do</td><td>3: for j ← 1 to M do</td></tr><tr><td>4: Z ~ N (0, I)</td><td>4: Z ~ N (0, I)</td></tr><tr><td>5: g ← Sθ*(x j−1, σi)</td><td>5: g ← Sθ*(x j−1, i)</td></tr><tr><td>6: ← 2(r kzk2 /∥k)2</td><td>6: ← 2αi(r ∥zk2 / ∥k2)2</td></tr><tr><td>xj ← xj−1 +  g + 2 z 7:</td><td>xj ← xj−1 +  g + √2 z</td></tr><tr><td></td><td>7:</td></tr><tr><td>xi−1 ← xM 8:</td><td>xi−1 ← xM 8:</td></tr></table>

Denoising For both SMLD and DDPM models, the generated samples typically contain small noise that is hard to detect by humans. As noted by Jolicoeur-Martineau et al. (2020), FIDs can be significantly worse without removing this noise. This unfortunate sensitivity to noise is also part of the reason why NCSN models trained with SMLD has been performing worse than DDPM models in terms of FID, because the former does not use a denoising step at the end of sampling, while the latter does. In all experiments of this paper we ensure there is a single denoising step at the end of sampling, using Tweedie’s formula (Efron, 2011).

![](images/49ed7dbfcddb24c4305ccf06a06a851940e4a438984fcb886604794c66b52f3e.jpg)  
Figure 9: PC sampling for LSUN bedroom and church. The vertical axis corresponds to the total computation, and the horizontal axis represents the amount of computation allocated to the corrector. Samples are the best when computation is split between the predictor and corrector.

Training We use the same architecture in Ho et al. (2020) for our score-based models. For the VE SDE, we train a model with the original SMLD objective in Eq. (1); similarly for the VP SDE, we use the original DDPM objective in Eq. (3). We apply a total number of 1000 noise scales for training both models. For results in Fig. 9, we train an ${ \mathrm { N C S N } } { + + }$ model (definition in Appendix H) on

Table 4: Comparing different samplers on CIFAR-10, where “P2000” uses the rounding interpolation between noise scales. Shaded regions are obtained with the same computation (number of score function evaluations). Mean and standard deviation are reported over five sampling runs.   

<table><tr><td></td><td colspan="4">Variance Exploding SDE (SMLD)</td><td colspan="4">Variance Preserving SDE (DDPM)</td></tr><tr><td>FID Sampler Predictor</td><td>P1000</td><td>P2000</td><td>C2000</td><td>PC1000</td><td>P1000</td><td>P2000</td><td>C2000</td><td>PC1000</td></tr><tr><td>ancestral sampling</td><td>4.98 ± .06</td><td>4.92 ±.02</td><td rowspan="2">20.43 ± .07</td><td>3.62 ± .03</td><td>3.24 ± .02</td><td>3.11 ±.03</td><td></td><td>3.21 ± .02</td></tr><tr><td>reverse diffusion</td><td>4.79 ± .07</td><td>4.72±.07</td><td>3.60 ± .02</td><td>3.21 ± .02</td><td>3.10 ± .03</td><td>19.06 ± .06</td><td>3.18±.01</td></tr><tr><td>probability flow</td><td>15.41 ±.15</td><td>12.87 ± .09</td><td rowspan="2"></td><td>3.51 ± .04</td><td>3.59 ± .04</td><td>3.25 ± .04</td><td></td><td>3.06 ± .03</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr></table>

Table 5: Optimal signal-to-noise ratios of different samplers. $\mathbf { \dot { P } } 1 0 0 0 ^ { , }$ or $\mathrm { } ^ { 6 6 } \mathrm { P } 2 0 0 0 ^ { \mathrm { } 9 }$ : predictor-only samplers using 1000 or 2000 steps. “C2000”: corrector-only samplers using 2000 steps. $\mathrm { ^ { 6 } P C 1 0 0 0 ^ { 3 } }$ : PC samplers using 1000 predictor and 1000 corrector steps.   

<table><tr><td rowspan=1 colspan=1></td><td rowspan=1 colspan=4>VE SDE (SMLD)</td><td rowspan=1 colspan=4>VP SDE (DDPM)</td></tr><tr><td rowspan=1 colspan=1>r        SamplerPredictor</td><td rowspan=1 colspan=1>P1000</td><td rowspan=1 colspan=1>P2000</td><td rowspan=1 colspan=1>C2000</td><td rowspan=1 colspan=1>PC1000</td><td rowspan=1 colspan=1>P1000</td><td rowspan=1 colspan=1>P2000</td><td rowspan=1 colspan=1>C2000</td><td rowspan=1 colspan=1>PC1000</td></tr><tr><td rowspan=1 colspan=1>ancestral samplingreverse diffusionprobability flow</td><td rowspan=1 colspan=1>---</td><td rowspan=1 colspan=1>---</td><td rowspan=1 colspan=1>0.22</td><td rowspan=1 colspan=1>0.170.160.17</td><td rowspan=1 colspan=1>---</td><td rowspan=1 colspan=1>---</td><td rowspan=1 colspan=1>0.27</td><td rowspan=1 colspan=1>0.010.010.04</td></tr></table>

$2 5 6 \times 2 5 6$ LSUN bedroom and church outdoor (Yu et al., 2015) datasets with the VE SDE and our continuous objective Eq. (7). The batch size is fixed to 128 on CIFAR-10 and 64 on LSUN.

Ad-hoc interpolation methods for noise scales Models in this experiment are all trained with 1000 noise scales. To get results for P2000 (predictor-only sampler using 2000 steps) which requires 2000 noise scales, we need to interpolate between 1000 noise scales at test time. The specific architecture of the noise-conditional score-based model in Ho et al. (2020) uses sinusoidal positional embeddings for conditioning on integer time steps. This allows us to interpolate between noise scales at test time in an ad-hoc way (while it is hard to do so for other architectures like the one in Song & Ermon (2019)). Specifically, for SMLD models, we keep $\sigma _ { \mathrm { m i n } }$ and $\sigma _ { \mathrm { m a x } }$ fixed and double the number of time stSuppose M models, we halve is a score-based m $\beta _ { \mathrm { m i n } }$ and l tra $\beta _ { \mathrm { m a x } }$ doubling the numbme steps, and let $\{ \mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , i ) \} _ { i = 0 } ^ { N - 1 }$ $N$ $\{ \mathbf { s } _ { \pmb { \theta } } ^ { \prime } ( \mathbf { x } , i ) \} _ { i = 0 } ^ { 2 N - 1 }$ denote the corresponding interpolated score-based model at $2 N$ time steps. We test two different interpolation strategies for time steps: linear interpolation where $\mathbf { s } _ { \pmb { \theta } } ^ { \prime } ( \mathbf { x } , i ) = \mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , i / 2 )$ and rounding interpolation where $\mathbf { s } _ { \pmb { \theta } } ^ { \prime } ( \mathbf { x } , i ) = \mathbf { s } _ { \pmb { \theta } } ( \mathbf { x } , \lfloor i / 2 \rfloor )$ . We provide results with linear interpolation in Table 1, and give results of rounding interpolation in Table 4. We observe that different interpolation methods result in performance differences but maintain the general trend of predictor-corrector methods performing on par or better than predictor-only or corrector-only samplers.

Hyper-parameters of the samplers For Predictor-Corrector and corrector-only samplers on CIFAR-10, we search for the best signal-to-noise ratio $( r )$ over a grid that increments at 0.01. We report the best $r$ in Table 5. For LSUN bedroom/church outdoor, we fix $r$ to 0.075. Unless otherwise noted, we use one corrector step per noise scale for all PC samplers. We use two corrector steps per noise scale for corrector-only samplers on CIFAR-10. For sample generation, the batch size is 1024 on CIFAR-10 and 8 on LSUN bedroom/church outdoor.

# H ARCHITECTURE IMPROVEMENTS

We explored several architecture designs to improve score-based models for both VE and VP SDEs. Our endeavor gives rise to new state-of-the-art sample quality on CIFAR-10, new state-of-the-art likelihood on uniformly dequantized CIFAR-10, and enables the first high-fidelity image samples of resolution $1 0 2 4 \times 1 0 2 4$ from score-based generative models. Code and checkpoints are open-sourced at https://github.com/yang-song/score sde.

# H.1 SETTINGS FOR ARCHITECTURE EXPLORATION

Unless otherwise noted, all models are trained for $1 . 3 { \bf M }$ iterations, and we save one checkpoint per $5 0 \mathrm { k }$ iterations. For VE SDEs, we consider two datasets: $3 2 \times 3 2$ CIFAR-10 (Krizhevsky et al., 2009) and $6 4 \times 6 4$ CelebA (Liu et al., 2015), pre-processed following Song & Ermon (2020). We compare different configurations based on their FID scores averaged over checkpoints after 0.5M iterations. For VP SDEs, we only consider the CIFAR-10 dataset to save computation, and compare models based on the average FID scores over checkpoints obtained between 0.25M and 0.5M iterations, because FIDs turn to increase after $0 . 5 \mathbf { M }$ iterations for VP SDEs.

All FIDs are computed on $5 0 \mathrm { k }$ samples with tensorflow gan. For sampling, we use the PC sampler discretized at 1000 time steps. We choose reverse diffusion (see Appendix E) as the predictor. We use one corrector step per update of the predictor for VE SDEs with a signal-to-noise ratio of 0.16, but save the corrector step for VP SDEs since correctors there only give slightly better results but require double computation. We follow Ho et al. (2020) for optimization, including the learning rate, gradient clipping, and learning rate warm-up schedules. Unless otherwise noted, models are trained with the original discrete SMLD and DDPM objectives in Eqs. (1) and (3) and use a batch size of 128. The optimal architectures found under these settings are subsequently transferred to continuous objectives and deeper models. We also directly transfer the best architecture for VP SDEs to sub-VP SDEs, given the similarity of these two SDEs.

![](images/9a092a070bd660e4cf99e07a44dea1ecfbd645afda328649ba96cb78754da2c9.jpg)  
Figure 10: The effects of different architecture components for score-based models trained with VE perturbations.

Our architecture is mostly based on Ho et al. (2020). We additionally introduce the following components to maximize the potential improvement of score-based models.

1. Upsampling and downsampling images with anti-aliasing based on Finite Impulse Response (FIR) (Zhang, 2019). We follow the same implementation and hyper-parameters in StyleGAN-2 (Karras et al., 2020b).   
2. Rescaling all skip connections by $\boldsymbol { 1 } / \sqrt { 2 }$ . This has been demonstrated effective in several bestin-class GAN models, including ProgressiveGAN (Karras et al., 2018), StyleGAN (Karras et al., 2019) and StyleGAN-2 (Karras et al., 2020b).   
3. Replacing the original residual blocks in DDPM with residual blocks from BigGAN (Brock et al., 2018).   
4. Increasing the number of residual blocks per resolution from 2 to 4.

5. Incorporating progressive growing architectures. We consider two progressive architectures for input: “input skip” and “residual”, and two progressive architectures for output: “output skip” and “residual”. These progressive architectures are defined and implemented according to StyleGAN-2.

We also tested equalized learning rates, a trick used in very successful models like Progressive-GAN (Karras et al., 2018) and StyleGAN (Karras et al., 2019). However, we found it harmful at an early stage of our experiments, and therefore decided not to explore more on it.

The exponential moving average (EMA) rate has a significant impact on performance. For models trained with VE perturbations, we notice that 0.999 works better than 0.9999, whereas for models trained with VP perturbations it is the opposite. We therefore use an EMA rate of 0.999 and 0.9999 for VE and VP models respectively.

# H.2 RESULTS ON CIFAR-10

All architecture components introduced above can improve the performance of score-based models trained with VE SDEs, as shown in Fig. 10. The box plots demonstrate the importance of each component when other components can vary freely. On both CIFAR-10 and CelebA, the additional components that we explored always improve the performance on average for VE SDEs. For progressive growing, it is not clear which combination of configurations consistently performs the best, but the results are typically better than when no progressive growing architecture is used. Our best score-based model for VE SDEs 1) uses FIR upsampling/downsampling, 2) rescales skip connections, 3) employs BigGAN-type residual blocks, 4) uses 4 residual blocks per resolution instead of 2, and 5) uses “residual” for input and no progressive growing architecture for output. We name this model $\mathbf { \hat { N C S N + + } } ^ { * }$ , following the naming convention of previous SMLD models (Song & Ermon, 2019; 2020).

We followed a similar procedure to examine these architecture components for VP SDEs, except that we skipped experiments on CelebA due to limited computing resources. The ${ \mathrm { N C S N } } { + + }$ architecture worked decently well for VP SDEs, ranked 4th place over all 144 possible configurations. The top configuration, however, has a slightly different structure, which uses no FIR upsampling/downsampling and no progressive growing architecture compared to ${ \mathrm { N C S N } } { + + }$ . We name this model $\mathbf { \cdot D D P M + + } ^ { \prime \prime }$ , following the naming convention of Ho et al. (2020).

The basic ${ \mathrm { N C S N } } { + + }$ model with 4 residual blocks per resolution achieves an FID of 2.45 on CIFAR-10, whereas the basic $\mathrm { D D P M + + }$ model achieves an FID of 2.78. Here in order to match the convention used in Karras et al. (2018); Song & Ermon (2019) and Ho et al. (2020), we report the lowest FID value over the course of training, rather than the average FID value over checkpoints after $0 . 5 \mathbf { M }$ iterations (used for comparing different models of VE SDEs) or between $0 . 2 5 \mathbf { M }$ and 0.5M iterations (used for comparing VP SDE models) in our architecture exploration.

Switching from discrete training objectives to continuous ones in Eq. (7) further improves the FID values for all SDEs. To condition the ${ \mathrm { N C S N } } { + + }$ model on continuous time variables, we change positional embeddings, the layers in Ho et al. (2020) for conditioning on discrete time steps, to random Fourier feature embeddings (Tancik et al., 2020). The scale parameter of these random Fourier feature embeddings is fixed to 16. We also reduce the number of training iterations to 0.95M to suppress overfitting. These changes improve the FID on CIFAR-10 from 2.45 to 2.38 for ${ \mathrm { N C S N } } { + + }$ trained with the VE SDE, resulting in a model called $\mathrm { \ddot { \Sigma } N C S N { + + } }$ cont.”. In addition, we can further improve the FID from 2.38 to 2.20 by doubling the number of residual blocks per resolution for ${ \mathrm { N C S N } } { + + }$ cont., resulting in the model denoted as $\mathrm { ^ { 6 6 } N C S N + + }$ cont. (deep)”. All quantitative results are summarized in Table 3, and we provide random samples from our best model in Fig. 11.

Similarly, we can also condition the $\mathrm { D D P M + + }$ model on continuous time steps, resulting in a model “DDPM $^ { + + }$ cont.”. When trained with the VP SDE, it improves the FID of 2.78 from $\mathrm { D D P M + + }$ to 2.55. When trained with the sub-VP SDE, it achieves an FID of 2.61. To get better performance, we used the Euler-Maruyama solver as the predictor for continuously-trained models, instead of the ancestral sampling predictor or the reverse diffusion predictor. This is because the discretization strategy of the original DDPM method does not match the variance of the continuous process well when $t  0$ , which significantly hurts FID scores. As shown in Table 2, the likelihood values are 3.21 and 3.05 bits/dim for VP and sub-VP SDEs respectively. Doubling the depth, and trainin with

![](images/2e6597b7be8fc22781378d031e3533c8302a1bc23097b76397fd8dd52c0d30ac.jpg)  
Figure 11: Unconditional CIFAR-10 samples from ${ \mathrm { N C S N } } { + + }$ cont. (deep, VE).

![](images/4220818b553b0ef468ccdb079f2f1ae7bf1af25d93503c7fc72d321811d95a66.jpg)  
Figure 12: Samples on $1 0 2 4 \times 1 0 2 4$ CelebA-HQ from a modified ${ \mathrm { N C S N } } { + + }$ model trained with the VE SDE.

0.95M iterations, we can improve both FID and bits/dim for both VP and sub-VP SDEs, leading to a model $\mathbf { \partial } ^ { \mathrm {  { \cdot } } } \mathrm { D } \mathrm { D P M + + }$ cont. (deep)”. Its FID score is 2.41, same for both VP and sub-VP SDEs. When trained with the sub-VP SDE, it can achieve a likelihood of 2.99 bits/dim. Here all likelihood values are reported for the last checkpoint during training.

# H.3 HIGH RESOLUTION IMAGES

Encouraged by the success of ${ \mathrm { N C S N } } { + + }$ on CIFAR-10, we proceed to test it on $1 0 2 4 \times 1 0 2 4$ CelebA-HQ (Karras et al., 2018), a task that was previously only achievable by some GAN models and VQ-VAE-2 (Razavi et al., 2019). We used a batch size of 8, increased the EMA rate to 0.9999, and trained a model similar to ${ \mathrm { N C S N } } { + + }$ with the continuous objective (Eq. (7)) for around 2.4M iterations (please find the detailed architecture in our code release.) We use the PC sampler discretized at 2000 steps with the reverse diffusion predictor, one Langevin step per predictor update and a signal-to-noise ratio of 0.15. The scale parameter for the random Fourier feature embeddings is fixed to 16. We use the “input skip” progressive architecture for the input, and “output skip” progressive architecture for the output. We provide samples in Fig. 12. Although these samples are not perfect (e.g., there are visible flaws on facial symmetry), we believe these results are encouraging and can demonstrate the scalability of our approach. Future work on more effective architectures are likely to significantly advance the performance of score-based generative models on this task.

# I CONTROLLABLE GENERATION

Consider a forward SDE with the following general form

$$
\mathrm { d } \mathbf { x } = \mathbf { f } ( \mathbf { x } , t ) \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \mathbf { w } ,
$$

and suppose the initial state distribution is $p _ { 0 } ( \mathbf { x } ( 0 ) \mid \mathbf { y } )$ . The density at time $t$ is $p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } )$ when conditioned on $\mathbf { y }$ . Therefore, using Anderson (1982), the reverse-time SDE is given by

$$
\mathrm { d } \mathbf { x } = \{ \mathbf { f } ( \mathbf { x } , t ) - \nabla \cdot \left[ \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \right] - \mathbf { G } ( \mathbf { x } , t ) \mathbf { G } ( \mathbf { x } , t ) ^ { \top } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } \mid \mathbf { y } ) \} \mathrm { d } t + \mathbf { G } ( \mathbf { x } , t ) \mathrm { d } \bar { \mathbf { w } } .
$$

Since $p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ) { \propto } p _ { t } ( \mathbf { x } ( t ) ) p ( \mathbf { y } \mid \mathbf { x } ( t ) )$ , the score $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } )$ can be computed easily by

$$
\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ) = \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) ) + \nabla _ { \mathbf { x } } \log p ( \mathbf { y } \mid \mathbf { x } ( t ) ) .
$$

This subsumes the conditional reverse-time SDE in Eq. (14) as a special case. All sampling methods we have discussed so far can be applied to the conditional reverse-time SDE for sample generation.

# I.1 CLASS-CONDITIONAL SAMPLING

When y represents class labels, we can train a time-dependent classifier $p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ for classconditional sampling. Since the forward SDE is tractable, we can easily create a pair of training data $( { \bf x } ( t ) , { \bf y } )$ by first sampling $( \mathbf { x } ( 0 ) , \mathbf { y } )$ from a dataset and then obtaining $\mathbf { x } ( t ) \sim p _ { 0 t } ( \mathbf { x } ( t ) \mid \mathbf { x } ( 0 ) )$ Afterwards, we may employ a mixture of cross-entropy losses over different time steps, like Eq. (7), to train the time-dependent classifier $p _ { t } ( \mathbf { y } \mid \mathbf { x } ( t ) )$ .

To test this idea, we trained a Wide ResNet (Zagoruyko & Komodakis, 2016) $( \mathtt { W i d e \mathrm { - } R e s N e t - } 2 8 \mathrm { - } 1 0 )$ on CIFAR-10 with VE perturbations. The classifier is conditioned on $\log \sigma _ { i }$ using random Fourier features (Tancik et al., 2020), and the training objective is a simple sum of cross-entropy losses sampled at different scales. We provide a plot to show the accuracy of this classifier over noise scales in Fig. 13. The score-based model is an unconditional ${ \mathrm { N C S N } } { + + }$ (4 blocks/resolution) in Table 3, and we generate samples using the PC algorithm with 2000 discretization steps. The class-conditional samples are provided in Fig. 4, and an extended set of conditional samples is given in Fig. 13.

# I.2 IMPUTATION

Imputation is a special case of conditional sampling. Denote by $\Omega ( \mathbf { x } )$ and $\bar { \Omega } ( { \bf x } )$ the known and unknown dimensions of $\mathbf { x }$ respectively, and let $\mathbf { f } _ { \bar { \Omega } } ( \cdot , t )$ and $\mathbf { G } _ { \bar { \Omega } } ( \cdot , t )$ denote $\mathbf { f } ( \cdot , t )$ and $\mathbf { G } ( \cdot , t )$ restricted to the unknown dimensions. For VE/VP SDEs, the drift coefficient $\mathbf { f } ( \cdot , t )$ is element-wise, and the diffusion coefficient $\mathbf { G } ( \cdot , t )$ is diagonal. When $\mathbf { f } ( \cdot , t )$ is element-wise, $\mathbf { \tilde { f } } _ { \bar { \Omega } } ( \cdot , t )$ denotes the same element-wise function applied only to the unknown dimensions. When $\mathbf { G } ( \cdot , t )$ is diagonal, ${ \bf G } _ { \bar { \Omega } } ( \cdot , t )$ denotes the sub-matrix restricted to unknown dimensions.

![](images/707f3068b69712b97c9585e99d7c3301a11105a84195dd57cbcf099529a691a6.jpg)  
Figure 13: Class-conditional image generation by solving the conditional reverse-time SDE with PC. The curve shows the accuracy of our noise-conditional classifier over different noise scales.

For imputation, our goal is to sample from $p ( \bar { \Omega } ( { \bf x } ( 0 ) ) \mid \Omega ( { \bf x } ( 0 ) ) = { \bf y } )$ . Define a new diffusion process $\mathbf { z } ( t ) = \bar { \Omega } ( \mathbf { x } ( t ) )$ , and note that the SDE for ${ \bf z } ( t )$ can be written as

$$
\mathrm { d } \mathbf { z } = \mathbf { f } _ { \bar { \Omega } } ( \mathbf { z } , t ) \mathrm { d } t + \mathbf { G } _ { \bar { \Omega } } ( \mathbf { z } , t ) \mathrm { d } \mathbf { w } .
$$

The reverse-time SDE, conditioned on $\Omega ( { \bf x } ( 0 ) ) = { \bf y }$ , is given by

$$
\begin{array} { r l } & { \mathrm { d } \mathbf { z } = \big \{ \mathbf { f } _ { \widehat { \Omega } } ( \mathbf { z } , t ) - \nabla \cdot [ \mathbf { G } _ { \widehat { \Omega } } ( \mathbf { z } , t ) \mathbf { G } _ { \widehat { \Omega } } ( \mathbf { z } , t ) ^ { \top } ] } \\ & { \qquad - \mathbf { G } _ { \widehat { \Omega } } ( \mathbf { z } , t ) \mathbf { G } _ { \widehat { \Omega } } ( \mathbf { z } , t ) ^ { \top } \nabla _ { \mathbf { z } } \log p _ { t } ( \mathbf { z } \mid \Omega ( \mathbf { z } ( 0 ) ) = \mathbf { y } ) \big \} \mathrm { d } t + \mathbf { G } _ { \widehat { \Omega } } ( \mathbf { z } , t ) \mathrm { d } \mathbf { \bar { w } } . } \end{array}
$$

Although $p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( 0 ) ) = \mathbf { y } )$ is in general intractable, it can be approximated. Let $A$ denote the event $\Omega ( { \bf x } ( 0 ) ) = { \bf y }$ . We have

$$
\begin{array} { r l } { p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( 0 ) ) = \mathbf { y } ) = p _ { t } ( \mathbf { z } ( t ) \mid A ) = \displaystyle \int p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( t ) ) , A ) p _ { t } ( \Omega ( \mathbf { x } ( t ) ) \mid A ) \mathrm { d } \Omega ( \mathbf { x } ( t ) ) } & { } \\ { \displaystyle } & { = \mathbb { E } _ { p _ { t } ( \Omega ( \mathbf { x } ( t ) ) \mid A ) } [ p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( t ) ) , A ) ] } \\ { \displaystyle } & { \approx \mathbb { E } _ { p _ { t } ( \Omega ( \mathbf { x } ( t ) ) \mid A ) } [ p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( t ) ) ) ] } \\ { \displaystyle } & { \approx p _ { t } ( \mathbf { z } ( t ) \mid \hat { \Omega } ( \mathbf { x } ( t ) ) ) , } \end{array}
$$

where $\hat { \Omega } ( { \bf x } ( t ) )$ is a random sample from $p _ { t } ( \Omega ( \mathbf { x } ( t ) ) \mid A )$ , which is typically a tractable distribution. Therefore,

$$
\begin{array} { r l r } & { } & { \nabla _ { \mathbf { z } } \log p _ { t } ( \mathbf { z } ( t ) \mid \Omega ( \mathbf { x } ( 0 ) ) = \mathbf { y } ) \approx \nabla _ { \mathbf { z } } \log p _ { t } ( \mathbf { z } ( t ) \mid \hat { \Omega } ( \mathbf { x } ( t ) ) ) } \\ & { } & { = \nabla _ { \mathbf { z } } \log p _ { t } ( [ \mathbf { z } ( t ) ; \hat { \Omega } ( \mathbf { x } ( t ) ) ] ) , } \end{array}
$$

where $[ \mathbf { z } ( t ) ; \hat { \Omega } ( \mathbf { x } ( t ) ) ]$ denotes a vector ${ \bf \delta u } ( t )$ such that $\Omega ( { \mathbf { u } } ( t ) ) \ = \ \hat { \Omega } ( { \mathbf { x } } ( t ) )$ and $\bar { \Omega } ( { \bf u } ( t ) ) \ =$ ${ \bf z } ( t )$ , and the identity holds because $\nabla _ { \mathbf { z } } \log { p _ { t } ( [ \mathbf { z } ( t ) ; \hat { \Omega } ( \mathbf { x } ( t ) ) ] ) } = \nabla _ { \mathbf { z } } \log { p _ { t } ( \mathbf { z } ( t ) \mid \hat { \Omega } ( \mathbf { x } ( t ) ) ) } +$ $\nabla _ { \mathbf { z } } \log p ( \hat { \Omega } ( \mathbf { x } ( t ) ) ) = \nabla _ { \mathbf { z } } \log p _ { t } ( \mathbf { z } ( t ) \mid \hat { \Omega } ( \mathbf { x } ( t ) ) )$ .

We provided an extended set of inpainting results in Figs. 14 and 15.

# I.3 COLORIZATION

Colorization is a special case of imputation, except that the known data dimensions are coupled. We can decouple these data dimensions by using an orthogonal linear transformation to map the gray-scale image to a separate channel in a different space, and then perform imputation to complete the other channels before transforming everything back to the original image space. The orthogonal matrix we used to decouple color channels is

$$
\left( { \begin{array} { c c c } { 0 . 5 7 7 } & { - 0 . 8 1 6 } & { 0 } \\ { 0 . 5 7 7 } & { 0 . 4 0 8 } & { 0 . 7 0 7 } \\ { 0 . 5 7 7 } & { 0 . 4 0 8 } & { - 0 . 7 0 7 } \end{array} } \right) .
$$

Because the transformations are all orthogonal matrices, the standard Wiener process ${ \bf w } ( t )$ will still be a standard Wiener process in the transformed space, allowing us to build an SDE and use the same imputation method in Appendix I.2. We provide an extended set of colorization results in Figs. 16 and 17.

# I.4 SOLVING GENERAL INVERSE PROBLEMS

Suppose we have two random variables $\mathbf { x }$ and $\mathbf { y }$ , and we know the forward process of generating y from x, given by $p ( \mathbf { y } \mid \mathbf { x } )$ . The inverse problem is to obtain $\mathbf { x }$ from y, that is, generating samples from $p ( \mathbf { x } \mid \mathbf { y } )$ . In principle, we can estimate the prior distribution $p ( \mathbf { x } )$ and obtain $p ( \mathbf { x } \mid \mathbf { y } )$ using Bayes’ rule: $p ( \mathbf { x } \mid \mathbf { \bar { y } } ) = p ( \mathbf { x } ) p ( \mathbf { y } \mid \mathbf { x } ) / p ( \mathbf { y } )$ . In practice, however, both estimating the prior and performing Bayesian inference are non-trivial.

Leveraging Eq. (48), score-based generative models provide one way to solve the inverse problem. Suppose we have a diffusion process $\{ \mathbf { x } ( t ) \} _ { t = 0 } ^ { T }$ generated by perturbing $\mathbf { x }$ with an SDE, and a time-dependent score-based model $\mathbf { s } _ { \theta * } ( \mathbf { x } ( t ) , t )$ trained to approximate $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) )$ . Once we have an estimate of $\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } )$ , we can simulate the reverse-time SDE in Eq. (48) to sample from $p _ { 0 } ( \mathbf { x } ( 0 ) \mid \mathbf { y } ) = p ( \mathbf { x } \mid \mathbf { y } )$ . To obtain this estimate, we first observe that

$$
\nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ) = \nabla _ { \mathbf { x } } \log \int p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ( t ) , \mathbf { y } ) p ( \mathbf { y } ( t ) \mid \mathbf { y } ) \mathrm { d } \mathbf { y } ( t ) ,
$$

where $\mathbf { y } ( t )$ is defined via ${ \bf x } ( t )$ and the forward process $p ( \mathbf { y } ( t ) \mid \mathbf { x } ( t ) )$ . Now assume two conditions:

• $p ( \mathbf { y } ( t ) \mid \mathbf { y } )$ is tractable. We can often derive this distribution from the interaction between the forward process and the SDE, like in the case of image imputation and colorization. • $p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ( t ) , \mathbf { y } ) \approx p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ( t ) )$ . For small $t$ , $\mathbf { y } ( t )$ is almost the same as $\mathbf { y }$ so the approximation holds. For large $t$ , y becomes further away from ${ \bf x } ( t )$ in the Markov chain, and thus have smaller impact on ${ \bf x } ( t )$ . Moreover, the approximation error for large $t$ matter less for the final sample, since it is used early in the sampling process.

Given these two assumptions, we have

$$
\begin{array} { r l } & { \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ) \approx \nabla _ { \mathbf { x } } \log \int p _ { t } ( \mathbf { x } ( t ) \mid \mathbf { y } ( t ) ) p ( \mathbf { y } ( t ) \mid \mathbf { y } ) \mathrm { d } \mathbf { y } } \\ & { \qquad \approx \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) \mid \hat { \mathbf { y } } ( t ) ) } \\ & { \qquad = \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ( t ) ) + \nabla _ { \mathbf { x } } \log p _ { t } ( \hat { \mathbf { y } } ( t ) \mid \mathbf { x } ( t ) ) } \\ & { \qquad \approx \mathbf { s } _ { \theta ^ { \ast } } ( \mathbf { x } ( t ) , t ) + \nabla _ { \mathbf { x } } \log p _ { t } ( \hat { \mathbf { y } } ( t ) \mid \mathbf { x } ( t ) ) , } \end{array}
$$

where $\hat { \mathbf { y } } ( t )$ is a sample from $p ( \mathbf { y } ( t ) \mid \mathbf { y } )$ . Now we can plug Eq. (50) into Eq. (48) and solve the resulting reverse-time SDE to generate samples from $p ( \mathbf { x } \mid \mathbf { y } )$ .

![](images/f1a53fd7a49ee529286ea8fdd81c6e7b923ebfea89cc746f3ec445191949fa2a.jpg)  
Figure 14: Extended inpainting results for $2 5 6 \times 2 5 6$ bedroom images.

![](images/ffd602f7dc286e7e22f965ad135fda316f19a32d9ef3362874a6c63852ccf516.jpg)  
Figure 15: Extended inpainting results for $2 5 6 \times 2 5 6$ church images.

![](images/457871d342d714d4d559952957eb3e5c512c344a0829040999036b7789e6a58d.jpg)  
Figure 16: Extended colorization results for $2 5 6 \times 2 5 6$ bedroom images.

![](images/5292d50f7ab301894e7cbcece6fddbe77ac06fae26eea8228eb68fd5f3286fe9.jpg)  
Figure 17: Extended colorization results for $2 5 6 \times 2 5 6$ church images.