# JGR Machine Learning

# RESEARCH ARTICLE

10.1029/2025JH000941

# Key Points:

• A novel wavelet diffusion model for $1 0 \times$ downscaling of multi-radar multisensor precipitation fields to 1-km resolution Our method outperforms deterministic and diffusion-based baselines across a comprehensive range of evaluation metrics Our framework yields up to $9 \times$ faster inference than standard pixel-space diffusion model while maintaining high accuracy

# Supporting Information:

Supporting Information may be found in the online version of this article.

# Correspondence to:

H. Yang and Y. Wen, hzyang@umd.edu; yixin.wen@ufl.edu

# Citation:

Yi, C., Yu, M., Qian, W., Wen, Y., & Yang, H. (2026). Efficient kilometer-scale precipitation downscaling with conditional wavelet diffusion. Journal of Geophysical Research: Machine Learning and Computation, 3, e2025JH000941. https:// doi.org/10.1029/2025JH000941

Received 19 AUG 2025   
Accepted 18 JAN 2026

# Author Contributions:

Conceptualization: Chugang Yi,   
Yixin Wen, Haizhao Yang   
Data curation: Chugang Yi,   
Weikang Qian, Yixin Wen   
Formal analysis: Chugang Yi, Yixin Wen   
Funding acquisition: Yixin Wen,   
Haizhao Yang   
Investigation: Chugang Yi, Weikang Qian   
Methodology: Chugang Yi, Haizhao Yang   
Project administration: Yixin Wen,   
Haizhao Yang

$©$ 2026 The Author(s). Journal of Geophysical Research: Machine Learning and Computation published by Wiley Periodicals LLC on behalf of American Geophysical Union. This is an open access article under the terms of the Creative Commons Attribution-NonCommercial License, which permits use, distribution and reproduction in any medium, provided the original work is properly cited and is not used for commercial purposes.

# Efficient Kilometer-Scale Precipitation Downscaling With Conditional Wavelet Diffusion

Chugang Yi1 , Minghan $\mathbf { V } \mathbf { u } ^ { 1 } \oplus$ , Weikang Qian2 , Yixin Wen2 , and Haizhao Yang1,3

1Department Mathematics, Universiy f Maryland, College ark, MD, USA, Department o Geography, Universiy Florida, Gainesville, FL, USA, 3Department of Computer Science, University of Maryland, College Park, MD, USA

Abstract Precipitation products such as Integrated Multi-satellitE Retrievals have coarse resolution $( \sim 1 0$ $\mathrm { k m } ,$ ), which limits their application in hydrological modeling and extreme weather analysis. We propose the Wavelet Diffusion Model (wDM), a fast generative framework for high-quality precipitation downscaling trained on multi-radar multi-sensor radar data $( \sim 1 \mathrm { k m } )$ . WDM employs a conditional diffusion model to learn multiscale precipitation structures in the wavelt domain and toreconstruct high resolution precipitationfrom low resolution data. Compared with pixel space baselines, our approach produces more realistic fields with fewer artifacts and offers $9 \times$ faster inference to kilometer scale resolution. Our results demonstrate that WDM addresses both accuracy and speed, providing a promising method for enhancing hydrological forecasts and other geoscience downscaling tasks.

PlaiLanguagSuaryCaptug prepian at e spatial scale s eal r understanding extreme weather and managing water resources. We introduce a new machine learning approach that uses wavelet analysis and diffusion models togenerate high-resolution precipitation maps rom coars data. Our model produces better results with $1 0 \times$ spatial super-resolution with $9 \times$ reduced computational time than current methods, which may significantly improve the efficiency and accuracy of weather simulations and forecasting tools.

# Introduction

Accate,hg-reout prepiatdatorestiydoloelas design, and disaster response (Adler et al., 2012; Behrangi & Wen, 2017; Behrangi et al., 2012; Cerveny e a 007).The inherent stron spatio-temporal variabilityof precipitation poss substantial modelin hal lenas resolve small-scalfuctuations can propagateintargencainescrucaloutputs runoff calculations and flod inundation maps (Behrangi & Wen, 2017; Li et al., 2020; Wen et al., 2021). Couenyhebili  pia ta  etalhseiste reolethes ne-scal eatures. Whil ideal sensors would or continuous, hig-resolutioobservatios at kilometer or even sub-kilometer scales, such comprehensive coverage is often impeded by the economic and tlait eplyiensttorks  ar  uge, parularspars regions (Behrangi etal 024). Global satelite-derive products, such as thosefrom the Global Preiitation Measurement mission's Integrated Multi-satelit Retrievals (IMERG) algorithm, represent a significant advancement by providing consistent global precipitation estimates (e.g., at ${ \sim } 1 0 \ \mathrm { k m }$ resolution and 30-min intervl (Hufan &Tan, 20; Scnider  al 0 However, his eolutin evel isnsufficent t pue localize extremes, such as intense convective rainfll in mountainous or urban environments, wheevarliy often occurs at scales less than $1 0 \ \mathrm { k m }$ (Mazzoglio et al., 2019). The resolution gap between global data like IMERG (Huffman & Tan, 2025) and the needs of local applications necessitates the development of effective downscaling methodologies.

In this paper, our goal is to transform coarse-resolution inputs (e.g., $1 0 ~ \mathrm { k m }$ )into observational high-resolution fields (e.g., $1 \ \mathrm { k m } ) ,$ that better capture the spatial variability of precipitation, especially in regions with complex topography or intense convective activity. Traditional statistical downscaling methods such as regression-based models include bias correction with spatial disaggregation and kriging (Tareghian & Rasmussen, 2013; Wilby & Wigley, 1997; Wilby et al 198). While these methods are computationally efficent and interpretable, hey re primariy desige or inear anstatinary narios, whic lmits theefectiveness when applied tocompex, non-linear system like precipitation. Traditional dynamical downscaling methods—using regional climate

Software: Chugang Yi, Minghan Yu   
Supervision: Yixin Wen, Haizhao Yang   
Validation: Chugang Yi, Yixin Wen   
Visualization: Chugang Yi,   
Weikang Qian, Yixin Wen   
Writing  original draft: Chugang Yi,   
Minghan Yu   
Writing  review & editing: Chugang Yi   
Minghan Yu, Weikang Qian, Yixin Wen,   
Haizhao Yang

models or Earth system models (ESMs)—numerically solve governing equations at higher resolutions, preserving physical consistency through explicit fluid dynamics and thermodynamics. These methods offer greater physical consistency but are computationally intensive, making them impractical for many operational or real-time applications (Dai & Ushijima-Mwesigwa, 2025; Fowler et al., 2007; Glotter et al., 2014; Hong & Kanamitsu, 2014; J. Wang et al., 2021; Wood et al., 2004).

To overcome the previously mentioned limitations, deep generative models such as Diffusion models (Ho et al 2020; Y. Song et al., 2020), generative adversarial networks (GANs) (Ledig et al, 2017), variational autoencoders (VAEs) (Harris et al., 2022) and normalizing flows (Lugmayr et al., 2020) offer a promising new avenue for statistical downscaling. Among these, we adopt diffusion models because they combine (a) stable taihat destes hestabiliy GANs, higidlietrucisithout heveothi oservinAEs wit Gaussidecoder and (exile probabilis mplhat natually el ensembles forunertainty quantiication, whileavoidinghearchitecturalinvertibilityrequirementsfromnormalizinws. Difusion models have proven epecially powerful, achieving state-of-the-rt results in high-fidelityage rain (Dhariwal &Nichol, 201; Ho el 2020;.Soneal 020 Diusn oels arelso well-id t gcienceaplcations due o thebily  capturecompex oraphipattens, interat ete data sources (., satelite, radar, reanalysis), and generate ensembles foruncertainty quantification (Harder Har  li n sk ee eatresolution fields conditioned on the coarser inputs (Lopez-Gomez et al. 2025; Mardani et al., 2025; Watt & Mansfield, 2024), and have shown strong results, particularly for smooth variables such as temperature or reanalysis data like ERA5 (Bell et al., 2021).

In particular, preipitatin smarkeymorechallengiut higteitey,haradient, cpe multi-scale structures, and strongly non-Gaussian behavior (Kumar & Foufoula-Georgiou, 1994; Lussana e al 022Whilreanalysi products ikeERA5 provievaluable global coverag, ther spatl soothiBell e al 20 Hersbach et al 02Smmns etal 020) leads to the los critical fine-scaledetails an n underetacalizh-tensiyvent whibe preevedireseatinalat the Multi-Radar Multi-Sensor (MRMS) product (Zhang et al., 2016). Our work specifically addresses the challenge of generating high-fidelity, kilometer-scale precipitation fields consistent with MRMS observations. However, accurately learningMRMS precipitation fields at hig spatial resolutions presents substantial modeln difficulties. Many contemporary diffusion models typically operate in the pixel domain (Karras et al, 202; Y. Liu et al., 2024; Lopez-Gomez et al., 2025; Mardani et al., 2025; Watt & Mansfield, 2024). This makes it inherently challenging for them to effectively learn and reproduce the complex, multi-scale dependencies and sharp features of precipitation, often resulting in overly smooth or artifact-laden outputs.

To address this critical gap, we introduce a novel Wavelet Diffusion Model (WDM). WDM is specifically designed to overcome the lmitations of pixel-space models by operating entirely in the wavelet domain. Wavelet transforms perform a Multi-Resolution Analysis (MRA), decomposing signals into different scale components, frombroad patterns localizeements, whic are particularly wel-suite o representin the complex,ulscale structures found in precipitation fields (Kumar & Foufoula-Georgiou, 1994; Lussana et al., 2022). By wavelet decomposition, WDM can more effectively learn the low-frequency components (overall structure) and the high-frequency components (details) separately. This wavelet decomposition strategy has also proven highly v s    0y wavele analysis, WDM significantly improves the quality of generated high-resolution precipitation fields from observational data and increases inference efficiency.

The primary contributions of this work are summarized as follows:

1We propose a novel WDM, a conditional generative model that performs downscaling in the wavelet domain. This approach is specifically designed to capturecomplex spatial sructures moreefectively than pixel-space methods.   
2. We apply the proposed model to achieve 1-km resolution precipitation downscaling using observational MRMS ardasebasRA alsi atThe e   e, thi the first successful applications of diffusion models to kilometer-scale precipitation generation.   
3. We demonstrate—both quantitatively and visually—that our new model outperforms pixel-based diffusion models in capturing fine spatial detail, reducing artifacts, and achieving better alignment with evaluation

metrics. Under identical setup, our model yields a $9 \times$ faster inference than a standard pixel-space diffusion model.

Thetu tis pape niz  owsTheehoogihi papereeS including the formulation of our WDM. The data sets utilized in the numerical examples are described in Section 3.1, including the MRMS high-resolution precipitation fields and the data preprocessing procedures. Comprehensive experimental results are presented in Section 3, including quantitative evaluations, spectral analyses, and meteorological skill assessments.The mplementationdetails  ournumerical examples are discused i Sc Dn  plais as nren  roie S

# 2. Methodology

Our methodology addresses the task of precipitation downscaling by learning the conditional distribution $p \big ( \mathbf { x } ^ { \mathrm { H R } } \mid \mathbf { x } ^ { \mathrm { L R } } \big )$ where $\mathbf { x } ^ { \mathrm { H R } }$ is a high-resolution precipitation field (target) and ${ \bf x } ^ { \mathrm { L R } }$ is its low-resolution observation (condition). To this end, we propose the WDM that integrates the generative power of diffusion models with the waveet transform's ability to disentangle low-frequency patterns from itunique,high-frequency directional cas. Inh e shealoehe the wavelet decomposition as a powerful representation for meteorological data, and finally present the complete WDM framework for high-fidelity downscaling.

# 2.1. Diffusion Models

Weisuchenel setthen odeusihev reiocas equation formulation from (Y. Song et al., 2020).

# 2.1.1. The Forward and Reverse Process

Let ${ \bf x } _ { 0 } \sim p _ { 0 } ( { \bf x } )$ denotes samples from a general target distribution. The forward process $\mathbf { X } _ { t }$ progressively injects Gaussian noise into target samples over time $t$ , which is governed by the SDE:

$$
d \mathbf { x } _ { t } = - \frac { 1 } { 2 } \beta ( t ) \mathbf { x } _ { t } d t + \sqrt { \beta ( t ) } d \mathbf { W } _ { t } ,
$$

where $\mathbf { W } _ { t }$ is a Wiener process, and $\beta ( t ) > 0$ is a predefined schedule. Let $p _ { t } ( \mathbf { x } )$ be the probability distribution function of $\mathbf { X } _ { t }$ , $p _ { t } ( \mathbf { x } )$ will converge to $p _ { \infty } ( \mathbf { x } ) = \mathcal { N } ( 0 , \mathbf { I } )$ as $t  \infty$ .

The correponding reverse process, as derived in (Anderson, 1982; Y. Song et al. 2020), provides amechani to transform the Gaussian noise back into samples from the target distribution:

$$
d \overline { { \mathbf { x } } } _ { t } = \left[ - \frac { 1 } { 2 } \beta ( T - t ) \overline { { \mathbf { x } } } _ { t } - \beta ( T - t ) \nabla _ { \mathbf { x } } \log p _ { T - t } ( \overline { { \mathbf { x } } } _ { t } ) \right] d t + \sqrt { \beta ( T - t ) } d \bar { \mathbf { W } } _ { t } , \quad t \in [ 0 , T ]
$$

where $\bar { \mathbf { W } } _ { t }$ is a reverse-time Wiener process, $\stackrel {  } { \mathbf { x } } _ { T - t } = \mathbf { x } _ { t }$ and $\stackrel {  } { \mathbf { x } } _ { 0 } \sim p _ { T } ( \mathbf { x } )$ When $T$ is sufficiently large, we can initialize the backward process (Equation 2) with $\mathbf { \Pi } _ { \mathbf { X } _ { 0 } } ^ {  } \sim \mathcal { N } ( 0 , \mathbf { I } )$ to obtain samples from the target distribution $p _ { 0 } ( \mathbf { x } )$ The score function, defined as $S ( \mathbf { x } , t ) : = \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ , is typically achieved by training a neural network $S _ { \theta } ( \mathbf { x } , t )$ with parameters $\theta$ by minimizing the following score-matching loss (Ho et al., 2020; Y. Song et al., 2020; Vincent, 2011):

$$
L _ { \mathrm { s c o r e } } ( \theta ) : = \mathbb { E } _ { t } \bigg \{ w ( t ) \mathbb { E } _ { \mathbf { x } _ { 0 } \sim \hat { p } _ { 0 } } \mathbb { E } _ { \mathbf { x } _ { t } \sim p _ { t } ( \cdot | \mathbf { x } _ { 0 } ) } \bigg [ \big \| S _ { \theta } ( \mathbf { x } _ { t } , t ) - \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } _ { t } | \mathbf { x } _ { 0 } ) \big \| _ { 2 } ^ { 2 } \bigg ] \bigg \} ,
$$

where $t \sim \mathcal { V } [ 0 , T ] , p _ { t } ( \cdot | \mathbf { x } _ { 0 } )$ is the distribution of $\mathbf { X } _ { t }$ in the forward SDE (Equation 1) initialized at $\mathbf { x } _ { 0 } , \mathbf { \boldsymbol { \hat { p } _ { 0 } } }$ is empirical target distribution and $w ( t )$ is a prescribed positive weighting function. Using the trained score function $S _ { \theta } ( \mathbf { x } _ { t } , t ) \approx \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } )$ , numerical solvers for SDEs (e.g., Euler-Maruyama) can be employed to simulate the reverse SDE in Equation 2, which can generate samples of the target distribution $p _ { 0 } ( \mathbf { x } )$ from Gaussian noise.

# 2.1.2. Conditional Diffusion Model for Downscaling

For downscaling tasks, given low-resolution data ${ \bf x } ^ { \mathrm { L R } }$ , our goal is to generate corresponding high-resolution samples $\mathbf { x } ^ { \mathrm { H R } }$ fomadtonal pbiliyst $p _ { 0 } ^ { \mathrm { H R } } \big ( \cdot | \mathbf { x } ^ { \mathrm { L R } } \big ) .$ Thecal bas gerativemodel .So l 0is to rerame te problem learni  taredistriut the task of learning its score function. As an analog of Equation 3, we parameterized the conditional score function $\nabla _ { \mathbf { x } } \log p _ { t } \left( \mathbf { x } _ { t } ^ { \mathrm { H R } } \mid \mathbf { x } ^ { \mathrm { L R } } \right)$ by a neural network $S _ { \theta } \bigl ( \mathbf { x } _ { t } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } , t \bigr )$ , and trained by:

$$
L _ { \mathrm { c o n d } } ( \theta ) : = \mathbb { E } _ { t } \bigg \{ w ( t ) \mathbb { E } _ { \left( \mathbf { x } _ { 0 } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } \right) } \mathbb { E } _ { \mathbf { x } _ { t } ^ { \mathrm { H R } } } \bigg [ \Big \| \ S _ { \theta } \big ( \mathbf { x } _ { t } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } , t \big ) - \nabla _ { \mathbf { x } } \log p _ { t } \big ( \mathbf { x } _ { t } ^ { \mathrm { H R } } | \mathbf { x } _ { 0 } ^ { \mathrm { H R } } \big ) \Big \| _ { 2 } ^ { 2 } \bigg ] \bigg \} ,
$$

where $\left( \mathbf { x } _ { 0 } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } \right)$ $\begin{array} { r } { \hat { p } _ { 0 } \big ( \mathbf { x } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } \big ) , \mathbf { x } _ { t } ^ { \mathrm { H R } } \sim p _ { t } \big ( \cdot \mid \mathbf { x } _ { 0 } ^ { \mathrm { H R } } \big ) , } \end{array}$ and $p _ { t } \big ( \cdot | \mathbf { x } _ { 0 } ^ { \mathrm { H R } } \big )$ till omhe m E q  iz $\mathbf { x } _ { 0 } ^ { \mathrm { H R } }$ Te underlying conditional score function $\nabla _ { \mathbf { x } } \log p _ { t } \left( \mathbf { x } _ { t } ^ { \mathrm { H R } } \mid \mathbf { x } ^ { \mathrm { L R } } \right)$ when given sufficient data (Y. Song et al., 2020). To sample from $p _ { 0 } ^ { \mathrm { H R } } \big ( \cdot | \mathbf { x } ^ { \mathrm { L R } } \big ) ,$ we can directly replace the unconditional score function in Equation 2 with $S _ { \theta } \big ( \mathbf { x } _ { t } ^ { \mathrm { H R } } , \mathbf { x } ^ { \mathrm { L R } } , t \big ) .$ and solve the $\stackrel {  } { \mathbf { x } } _ { T }$ for target samples as before.

# 2.2. Wavelet Decomposition

Toeectiveymodel thecmpexmulicaluctueherent  preipitation els,eleverage hDis Wavelet Transform (DWT). Meteorological phenomena such as precipitation are characterized by a wide range of spaial patterns, from large-scalfrontal systems (low-frequency components) to localized intense convective cells (high-frequency components). By wavelet transform, our model can learn the coarse structure and fine dtl e n wnn ha only in the pixel domain.

The 2D DWT, denoted by $\mathcal { W }$ , is an invertible transformation that decomposes an image into these frequency components. For  hgh-resolutionge $\mathbf { x } _ { 0 } ^ { \mathrm { H R } } \in \mathbb { R } ^ { H \times W }$ e  n efficients, each of size $\begin{array} { r } { \frac { H } { 2 } \times \frac { W } { 2 } } \end{array}$ :one low-frequency approximation sub-band $\left( A ^ { \mathrm { H R } } \right)$ and three high-frequency detail sub-bands capturing vertical $( V ^ { \mathrm { H R } } ) _ { \ l }$ horizontal $\left( H ^ { \mathrm { H R } } \right)$ ,and diagonal $\left( D ^ { \mathrm { H R } } \right)$ features. We concatenate these sub-bands along the channel dimension to form a single coefficient tensor:

$$
\begin{array} { r } { \mathbf { c } _ { 0 } ^ { \mathrm { H R } } = \mathcal { W } \left( \mathbf { x } _ { 0 } ^ { \mathrm { H R } } \right) \in \mathbb { R } ^ { \frac { H } { 2 } \times \frac { W } { 2 } \times 4 } . } \end{array}
$$

Similarly, the low-resolution conditional input ${ \bf x } ^ { \mathrm { L R } }$ is transformeinto its waveet representation, $\mathbf { c } ^ { \mathrm { L R } } = \mathcal { W } \big ( \mathbf { x } ^ { \mathrm { L R } } \big ) ,$ to provide conditioning inormation within the same domain. A key property of the DWT is that it is a lossles transormation, and the original image can be perfectly recoveredfrom  wavelet coefficients by aplyin the Inverse DWT, denoted as $\mathcal { W } ^ { - 1 }$ .

# 2.3. Wavelet Diffusion Model

Our proposed WDM applies the conditional diffusion process directly to the wavelet coefficients defined in $\mathbf { c } _ { 0 } ^ { \mathrm { H R } }$ into Gaussian noise $\mathbf { c } _ { T } ^ { \mathrm { H R } }$ , and the reverse process (Equation ) then denoise $\mathbf { c } _ { T } ^ { \mathrm { H R } }$ back to $\hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } }$ after learning the conditional score function $\begin{array} { r } { S _ { \theta } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , t \big ) \approx \nabla _ { \mathbf { c } } \log p _ { t } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } \mid \mathbf { c } ^ { \mathrm { L R } } \big ) . } \end{array}$ In a similar vein, the primary training objective of WDM is the conditional score-matching loss adapted for the wavelet domain:

$$
L _ { \mathrm { c o n d } } ( \theta ) : = \mathbb { E } _ { t } \bigg \{ w ( t ) \mathbb { E } _ { \big ( \mathbf { c } _ { 0 } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } \big ) } \mathbb { E } _ { \mathbf { c } _ { t } ^ { \mathrm { H R } } } \bigg [ \left\| S _ { \theta } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , t \big ) - \nabla _ { \mathbf { c } } \log p _ { t } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } | \mathbf { c } _ { 0 } ^ { \mathrm { H R } } \big ) \right\| _ { 2 } ^ { 2 } \bigg ] \bigg \} ,
$$

where $\mathbf { c } _ { 0 } ^ { \mathrm { H R } } = \mathcal { W } ( \mathbf { x } _ { 0 } ^ { \mathrm { H R } } )$ and $\mathbf { c } ^ { \mathrm { L R } } = \mathcal { W } ( \mathbf { x } ^ { \mathrm { L R } } )$

While effective, relying solely on the primary loss term, $L _ { \mathrm { c o n d } }$ , can result in unwanted noise or artifacts. This issue is particularly prominent in the detail channels $( V , H , D )$ , which not only capture important edge and texture inmation but are lso where random noise predominantl resides.For radar data, this noise tenmaniests as unrealistic speckles or chaotic, pixel-to-pixel fluctuations in dBZ values, which leads to significant errsin meteorological products (Argenti et al., 2013; Goodman, 1976; Lee & Pottier, 2017; Lee et al., 1994). Models otize only to mnimize a pixel-wise loss will attempt to reproduce these artifactsaithfuly, resutiin meteorological incoherence. To address this, we introduce a Total Variation (TV) regularization term (Osher et al., 2005; Strong & Chan, 2003), $R$ , applied specifically to the detail coefficients $( V , H , D )$ , to suppress speckle while preserving important edge-like features. To compute this regularization during training without a full $\hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } } = \left\{ \hat { \boldsymbol { A } } ^ { \mathrm { H R } } , \hat { \boldsymbol { V } } ^ { \mathrm { H R } } , \hat { \boldsymbol { H } } ^ { \mathrm { H R } } , \hat { \boldsymbol { D } } ^ { \mathrm { H R } } \right\}$ ,using Tweedie's formula (Efron, 2011), which provides a one-step denoising prediction from step $t$ Suppose we discretize the time interval $[ 0 , T ]$ into $N$ timesteps,

![](images/63f377e9df4b11e9d0e80992bb9ccba3e3756a5836c5d667e5b16b02aff4f062.jpg)  
Figure 1. Diagram for Wavelet Diffusion Model. After training the score network $S _ { \theta }$ , the low-resolution field ${ \bf x } ^ { \mathrm { L R } }$ is first interpolated to the high-resolution grid and transformed by a Discrete Wavelet Transform (DWT) to produce the conditional input $\mathbf { c } ^ { \mathrm { { L R } } }$ . During sampling, $S _ { \theta }$ performs iterative denoising in wavelet space, conditioning on $\mathbf { c } ^ { \mathrm { { L R } } }$ at each step $T , T - 1 , \dots , 0 .$ to generate wavelet coefficients $\mathbf { c } ^ { \mathrm { H R } }$ fro high-resolution. An inverse DWT (IDWT) is then applied to $\mathbf { c } ^ { \mathrm { H R } }$ to reconstruct the high-resolution field xHR.

$$
\hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } } ( t ) \approx \frac { 1 } { \sqrt { \bar { \alpha } _ { t } } } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } + ( 1 - \bar { \alpha } _ { t } ) \cdot S _ { \theta } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , t \big ) \big ) ,
$$

where $\begin{array} { r } { \alpha _ { t } \triangleq 1 - \beta _ { t } , \bar { \alpha } _ { t } \triangleq \prod _ { j = 1 } ^ { t } \alpha _ { j } } \end{array}$ , and $\beta _ { t } \triangleq \beta ( t T / N )$ The TV regularization is then imposed on the detail channels of this estimate:

$$
\begin{array} { r } { R \big ( \hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } } \big ) = \mathrm { T V } \big ( \hat { V } ^ { \mathrm { H R } } \big ) + \mathrm { T V } \big ( \hat { H } ^ { \mathrm { H R } } \big ) + \mathrm { T V } \big ( \hat { D } ^ { \mathrm { H R } } \big ) . } \end{array}
$$

The final training objective for the WDM is a weighted sum of the two losses:

$$
{ \cal L } _ { \mathrm { W D M } } = { \cal L } _ { \mathrm { c o n d } } + \lambda { \cal R } ,
$$

where $\lambda$ is a hyperparameter balancing the two terms.

During inference, low-resolution observations are first transformed by $\mathbf { c } ^ { \mathrm { L R } } = \mathcal { W } ( \mathbf { x } ^ { \mathrm { L R } } )$ By analogy, the score network $S _ { \theta } \big ( \mathbf { c } _ { t } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , t \big )$ guides the denoising process to generate wavelet coefficients for high-resolution targets $\hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } }$

$$
\hat { \mathbf { x } } _ { 0 } ^ { \mathrm { H R } } = \mathcal { W } ^ { - 1 } \big ( \hat { \mathbf { c } } _ { 0 } ^ { \mathrm { H R } } \big ) .
$$

The overall workflow of the WDM framework is depicted in Figure 1.

# 3 Numerical Results

# 3.1. Data

Our study is based on the MRMS composite reflectivity product, which served as our high-resolution (HR) ground truth. MRMS provides radar reflectivity at a $1 { - } \mathrm { k m }$ spatial resolution by integrating data from multiple radar systems, offering a comprehensive view of precipitation (Smith et al., 2016). Data were collected over a $3 0 0 \ \mathrm { k m } \times 3 0 0 \ \mathrm { k m }$ domain in Oklahoma, bounded by $3 4 . 5 ^ { \circ } \mathrm { N } { - } 3 7 . 5 ^ { \circ } \mathrm { N }$ latitude and $9 9 ^ { \circ } \mathrm { W } \mathrm { - } 9 6 ^ { \circ } \mathrm { W }$ longitude. To fous on sgnificant precipitation events, wefirst selected data corresponding toconvective storms (ihose producing hail, tornadoes, or wind gusts) from the Storm Events Database (National Centers for Environmental Information (NCEI) & (NWS), 2013). Following this, we refined the data set by retaining only samples where at least $5 0 \%$ of the pixels exhibited non-zero reflectivity. The filtered data were then partitioned chronologically. The training set consists of approximately 2,000 samples covering the period from 2 January 2021, to 20 May 2021. For evaluation, the test set contains 160 samples from a separate period, 6 May 2024, to 2 April 2025. Finally, we prepared the input-target pairs for our downscaling task from the $3 0 0 \times 3 0 0 ~ \mathrm { H R }$ data. The lowresolution (LR) data were generated by downsampling the HR grid to $3 0 \times 3 0$ pixels $1 0 \mathrm { k m }$ resolution) using spatial averaging, and the HR target was obtained by taking a crop from the original $3 0 0 ~ \times ~ 3 0 0$ grid to the $2 8 8 \times 2 8 8$ grid. The corresponding model learns the mapping from the $3 0 \times 3 0$ LR grid to the $2 8 8 \times 2 8 8$ HR grid. This cropping strategy ensures dimensional compatibility with our network architecture and avoids the use of padding.

# 3.2. Evaluation Metrics

We denote the generated high-resolution field as $\hat { \mathbf { x } } ^ { \mathrm { H R } }$ and it  uth c s $\mathbf { x } ^ { \mathrm { H R } }$ , with $\hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ]$ and $\mathbf { x } ^ { \mathrm { H R } } [ i , j ]$ representing the $( i , j )$ pixel, $i = 1 , \ldots , H , j = 1 , \ldots , W .$ To evaluate the performance of our method, we employ comprehensive metrics that capture both perceptual image quality and meteorological accuracy. We define each metric in detail as follows.

# 3.2.1. Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)

RMSE and Mean Absolute Eor (MAE) are standard metrics used to quantify the average pixel-wise differences between $\hat { \mathbf { x } } ^ { \mathrm { H R } }$ and $\mathbf { x } ^ { \mathrm { H R } }$ They are defined as:

$$
\mathbf { M A E } = \frac { 1 } { H W } \sum _ { i = 1 } ^ { H } \sum _ { j = 1 } ^ { W } | \mathbf { x } ^ { \mathrm { H R } } [ i , j ] - \hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] | , \quad \mathrm { R M S E } = \sqrt { \frac { 1 } { H W } \sum _ { i = 1 } ^ { H } \sum _ { j = 1 } ^ { W } ( \mathbf { x } ^ { \mathrm { H R } } [ i , j ] - \hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] ) ^ { 2 } } .
$$

# 3.2.2. Peak Signal-to-Noise Ratio (PSNR)

PSNR Sethi al 0 is a widely us met or evaluati mage reonstrucin qualiy. It quantis the ratio between the maximum possible power of a sigal and the power of the corrupting noise, and higher PSNR values indicate better reconstruction quality. Here $M A X ( \mathbf { x } ^ { \mathrm { { H R } } } ) = 8 0$ represents the maximum possible values. PSNR is computed by

$$
\mathrm { P S N R } = 1 0 \cdot \log _ { 1 0 } \left( \frac { \mathrm { M A X } \big ( \mathbf { x } ^ { \mathrm { H R } } \big ) } { \frac { 1 } { H W } \sum _ { i = 1 } ^ { H } \sum _ { j = 1 } ^ { W } ( \mathbf { x } ^ { \mathrm { H R } } \big [ i , j \big ] - \hat { \mathbf { x } } ^ { \mathrm { H R } } \big [ i , j \big ] ) ^ { 2 } } \right) .
$$

# 3.2.3. Structural Similarity Index Measure (SSIM)

Structural Smilarity Index Measure (SSM) (Z. Wang &Bovik, 2009), unlike pixe-wiseerrors, is a metricthat better aligns with human visual perception by comparing the similarity of luminances $( l )$ ,contrasts $( c )$ and structures $( s )$ between local patches of two images. With $\mathbf { x } _ { w } ^ { \mathrm { H R } }$ and $\hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } }$ denoting the local $K \times K$ (in our case, $K = 7$ ) windows extracted from $\mathbf { x } ^ { \mathrm { H R } }$ and $\hat { \mathbf { x } } ^ { \mathrm { H R } }$ respectively, the SSIM between them is defined as:

$$
\begin{array} { r l } & { \mathrm { S S I M } ( \mathbf { x } _ { w } ^ { \mathrm { H R } } , \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } ) = l ( \mathbf { x } _ { w } ^ { \mathrm { H R } } , \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } ) \cdot c ( \mathbf { x } _ { w } ^ { \mathrm { H R } } , \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } ) \cdot s ( \mathbf { x } _ { w } ^ { \mathrm { H R } } , \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } ) } \\ & { \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad \quad = \ \bigg ( \frac { 2 \mu _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } \mu _ { \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } } + C _ { 1 } } { \mu _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } ^ { 2 } + \mu _ { \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } } ^ { 2 } + C _ { 1 } } \bigg ) \cdot \bigg ( \frac { 2 \sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } \sigma _ { \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } } + C _ { 2 } } { \sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } ^ { 2 } + \sigma _ { \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } } ^ { 2 } + C _ { 2 } } \bigg ) \cdot \bigg ( \frac { \sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } } { \sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } } ^ { 2 } + C _ { 3 } } + C _ { 3 } \bigg ) , } \end{array}
$$

where $\mu _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } }$ and $\mu _ { \hat { \mathbf { X } } } \mathrm { w }$ are the local window means, $\sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } }$ and $\sigma _ { \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } }$ are the local window standard deviations, and $\sigma _ { \mathbf { x } _ { w } ^ { \mathrm { H R } } \hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } } }$ is the covariance between $\mathbf { x } _ { w } ^ { \mathrm { H R } }$ and $\hat { \mathbf { x } } _ { w } ^ { \mathrm { H R } }$ . $C _ { 1 }$ , $C _ { 2 }$ , and $C _ { 3 }$   
during division. The final SSIM score between the entire image $\mathbf { x } ^ { \mathrm { H R } }$ and $\hat { \mathbf { x } } ^ { \mathrm { H R } }$ is computed by sliding the $K \times K$ window across the image pixel by pixel and averaging all the local SSIM scores. Its value ranges from $^ { - 1 }$ to 1, with 1 signifying perfect similarity in spatial patterns.

# 3.2.4. Critical Success Index (CSI)

The Critical Success Index (CSI) (Lin et al., 005), alsoknown as the Threat Score, is a standardmeteoroa metric that quantifies a model's skill in predicting an event based on a given intensity threshold. Given a reflectivity intensity threshold $\tau$ , let $H _ { \tau }$ be the number of Hits (where $\hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] > \tau$ and $\mathbf { x } ^ { \mathrm { H R } } [ i , j ] > \tau )$ , $M _ { \tau }$ be the number of Misses (where $\mathbf { x } ^ { \mathrm { H R } } [ i , j ] > \tau$ and $\hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] \leq \tau )$ , and $F _ { \tau }$ be the number of False Alarms (where $\mathbf { x } ^ { \mathrm { H R } } [ i , j ] \leq \tau$ and $\hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] > \tau )$ . $\mathrm { C S I } _ { \tau }$ is then computed by

$$
\mathrm { C S I } _ { \tau } = \frac { H _ { \tau } } { H _ { \tau } + M _ { \tau } + F _ { \tau } } ,
$$

which ranges from 0 to 1, with 1 indicating perfect prediction skill. We consider thresholds $\tau$ in $\mathcal { T } = [ 0 , 2 0 , 4 0 , 5 0 , 6 5 ]$ , which represent different precipitation intensities (National Oceanic and Atmospheric Administration, 2025). Our final CSI is computed by $\begin{array} { r } { \mathrm { C S I } = \frac { 1 } { | T | } \sum _ { \tau \in \tau } \mathrm { C S I } _ { \tau } } \end{array}$ .

# 3.2.5. High-Intensity MSE (HIMSE)

This metri isolates model performance on extree precipitation (represented byhigh reflectivity) by computing the Mean Squared Error only over pixels where the ground truth intensity exceeds a high threshold $\tau { } _ { \cdot }$ Let ${ { T } _ { \tau } } = \left\{ { \left( { i , j } \right) | { { \bf { x } } ^ { \mathrm { { H R } } } } [ { i , j } ] > \tau } \right\}$ be the set of indices for high-intensity pixels, and let $N _ { \tau } = | I _ { \tau } |$ be the number of such pixels. HIMSE is computed by:

$$
\mathrm { H I M S E } = \frac { 1 } { N _ { \tau } } \sum _ { ( i , j ) \in { \cal I } _ { \tau } } \big ( { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] - \hat { \mathbf { x } } ^ { \mathrm { H R } } [ i , j ] \big ) ^ { 2 } .
$$

Here we choose $\tau = 6 5$ , which represents extremely heavy precipitation including water-coated hail by NOAA (National Oceanic and Atmospheric Administration, 2025).

# 3.3. Benchmarks

We implement the following methods and compare their performances:

1.Bicubic (Bradski, 2000): An bicubic interpolation method from OpenCV package provides upsampling.   
UNet Roneberger al. 015): standardU-Net trainedto directly regress hig-reolution felds fro resolution inputs.   
3.EDM (Karras et al., 2022): A score-based conditional diffusion model that operates in pixel space.   
4. FourierDM: A conditional diffusion model that performs in the frequency domain.   
5. WDM: Our proposed WDM.

# 3.4. Quantitative Downscaling Performance

We first evaluate the downscaling performance for different metrics in Table 1. The proposed WDM achieves the best performance across nearly all metrics. It produces the highest PSNR, as well as the lowest RMSE and MAE, i preservation of multi-scale spatial patterns. Furthermore, WDM yields the highest CSI and HIMSE, demonstrating accurate event reproduction across different intensities.

Table 1 Quantitative Comparison of Downscaling Performance Across Different Models   

<table><tr><td>Metric (averaged)</td><td>Bicubic</td><td>U-net</td><td>EDM</td><td>FourierDM</td><td>WDM</td></tr><tr><td>MAE↓</td><td>3.397</td><td>2.582</td><td>2.372</td><td>2.475</td><td>2.081</td></tr><tr><td>RMSE</td><td>5.546</td><td>3.827</td><td>3.446</td><td>3.429</td><td>3.127</td></tr><tr><td>PSNR ↑</td><td>23.430</td><td>26.537</td><td>27.387</td><td>27.422</td><td>28.243</td></tr><tr><td>SSIM↑</td><td>0.518</td><td>0.474</td><td>0.469</td><td>0.459</td><td>0.556</td></tr><tr><td>HIMSE↓</td><td>420.617</td><td>146.188</td><td>157.947</td><td>152.431</td><td>133.860</td></tr><tr><td>CSI ↑</td><td>0.467</td><td>0.605</td><td>0.618</td><td>0.602</td><td>0.623</td></tr></table>

Note. Arrows indicate preferred direction (↑ higher is better, ↓ lower is better). Best and second best performance for each metric is highlighted in bold and underline.

Overall, the quantitative evaluation presented in Table 1 provides strong evidence for the effectiveness of the proposed WDM framework for the task of high-resolution precipitation downscaling, outperforming both deterministic baselines and standard pixel-based diffusion models, especially in accurately reproducing spatial structures and statistical properties.

The CSI curves in Figure 2 (Left) show that WDM achieves the highest skill across most intensity thresholds; Figure 2 (Right) reports advantage ΔCSI relative to bicubic at each threshold, where larger values indicate a larger advantage over bicubic. We present the average CSI across all thresholds in Table 1.

We also conducted a quantile analysis which provides a more comprehensive performance assessment than standard aggregate metrics such as Mean Absolute Error (MAE) or Root Mean Square Error (RMSE). For reflectivity data, we are more concerned with extreme events when reflectivity is large, which corresponds to the higher quantiles of the distribution. We calculate the corresponding percentiles for 20, 40, 50 (dBZ), and present the absolute quantile differenceover thee quantiles r diffrent method betwee the round truth  Figure and Table.Webserve that ur WDM model is much better at fitting the overall distribution than other approaches.

# 3.5. Qualitative Visualizations

# 3.5.1. Visualization Comparisons

Figure 4 provides a qualitative comparison of downscaled fields from representative examples to visually illustrate the effectiveness of WM.As expected, bicubiinterpolation produces an overly mooth outut that fail tapturenecalelectiviydetailsWhilehedeteriistNetproves heenderinrgal structures, it also introduces spurious artifacts that were not presented in the ground truth.

The diffusion-based methods generally achieve more detailed reconstructions. However, both the pixel-space EDM and FourierDM exhibit granular artifacts, particularly in regions of high reflectivity, which undermine the reliability of their extreme events modeling. Our proposed WDM yields more visually consistent results, with mor ealisxtue nd bet pevatin he ar geheeectiviotabe hen is te Wbipre rt venhos pen hergialrasevaisWettri to the TV regularization term, which by design penalizes spurious oscillations (noise) while maintaining sharp ege and textures within the generated reflectivityfields. To support theobserved visual advantages, wealso provide auxiliary quantitative metrics in Table 3 for the corresponding comparisons above. WDM achieves top scores on both pixel-level and multi-scale spatial metrics, which aligns with the qualitative observations and further highlights its ability to generate realistic and high-fidelity reflectivity fields across all scales.

![](images/9def933ec0659beb98fac553ae05134e1ccde300087242b432859d780db4b87b.jpg)  
n thresholds over bicubic method (higher is better).

![](images/9420421b77080c3ac486d0edbcd5f42d1aad5edbc95d719b0dec3feeeb46f1fb.jpg)  
Figure 3. Quantile absolute error of different methods.

# 3.5.2. Ensemble Visualizations

Since our model is probabilistic, we draw $N = 2 1$ samples per LR input and visualize uncertainty in Figure 5. For the three representative cases in Figure 4, we display the ensemble mean, the ensemble standard deviation, and one additional ensemble member that is different from the member shown previously. The ensemble mean is smerthan ny sig ample yet sl preserve theesoscl ganizatinand the igh-preipitatio ins. The ensemble standard deviation concentrates along sharp transitions and within fragmented cells, indicating whereuncertainty i larger.Theaditional eseblemember provide a plausiblerealization that is consistent with the ensemble mean and ground truth.

# 3.6. Efficiency

Our WDM framework achieves significant speedup in inference compared to standard diffusion models, while maintaining roughly the same size of parameters. The speedup arises from operating the entire U-Net at hal spatial size. A single-level wavelet decomposition transforms maps an $H \times W \times 1$ input tensor to a multichannel $H / 2 \times W / 2 \times 4$ tensor representing its frequency sub-bands. For a single 2-D convolution, the

Table 2 Mean Absolute Error for the Quantile for Different Range, Where the Corresponding Percentiles for 20, 40, 50 (dBZ) Are $6 8 . 3 \%$ 93.6%, and $9 7 . 5 \%$   

<table><tr><td>Quantile range</td><td>Bicubic</td><td>U-net</td><td>EDM</td><td>FourierDM</td><td>WDM</td></tr><tr><td>68.3% ~ 93.6%</td><td>0.258</td><td>0.855</td><td>0.149</td><td>0.250</td><td>0.127</td></tr><tr><td>93.6% ~ 97.5%</td><td>1.578</td><td>1.185</td><td>0.588</td><td>1.353</td><td>0.485</td></tr><tr><td>&gt;97.5%</td><td>1.922</td><td>1.140</td><td>0.600</td><td>1.903</td><td>0.334</td></tr></table>

Note. Lower quantile errors indicate better distribution preservation. Best performance is highlighted in bold.

FLOPs scale as $H _ { \mathrm { o u t } } W _ { \mathrm { o u t } } C _ { \mathrm { i n } } C _ { \mathrm { o u t } } k ^ { 2 }$ .Comparing these two inputs, the first layer's cost is comparable ( $1 / 4$ spatial factor and $\times 4$ channels cancel), but every subsequent convolution, through the encoder, decoder, and skip paths, sees feature maps that are $1 / 4$ the area, yielding an approximate $4 \times$ reduction in FLOPs. At the bottleneck, self-attention further benefits. The token count $N = H _ { \mathrm { b o t } } W _ { \mathrm { b o t } }$ is reduced by $4 \times$ , resulting in $1 6 \times$ reduction in FLOPs in the quadratic $O \big ( N ^ { 2 } \big )$ attention term. Collectively, these effects reduce both cumulative compute and activation memory, since the most expensive layers operate on smaller spatial grids.

To empirically quantify the computational efficiency of our method, we benchmarked its inference time against competing diffusion models. All experiments were conducted on a single NVIDIA A100 GPU. For a standardized comparison, each model was tasked with gneratin 12samples usin a batch size  32. To ensurereliable measurements, the benchmarkor eac mode was executed five times, and the averageinference time was reportedWealso provide the gigaFLOPs (GFLOPs) and peak memory for generating single sample. As shown in Table 4, our WDM framework demonstrated a significant reduction in computation time with single-level wavelet decomposition (WDM-1). By further applying two-level wavelet decomposition (WDM-2) to transform the input from $H \times W \times 1$ to $H / 4 \times W / 4 \times 1 6$ , we obtain an approximate $9 \times$ acceleration in time and $1 0 \times$ reduction in FLOPs with comparable image quality. We provide the performance for WDM-1 and WDM-2 in Supporting Information S1.

![](images/21771ac31a96afd195196d0ee089aaf8999083eed7c00c30cd096614b7f52644.jpg)  
igure 4. Visual comparison of downscaling results for different representative reflectivity event

Table 3 Quantitative Comparison of Downscaling Results for Figure 4   

<table><tr><td rowspan="2">Time Method</td><td colspan="3">2024-05-07 03:00</td><td colspan="3">2024-05-20 06:40</td><td colspan="3">2025-04-02 10:10</td></tr><tr><td>PSNR</td><td>RMSE</td><td>SSIM</td><td>PSNR</td><td>RMSE</td><td>SSIM</td><td>PSNR</td><td>RMSE</td><td>SSIM</td></tr><tr><td>Bicubic</td><td>21.660</td><td>6.609</td><td>0.535</td><td>22.409</td><td>6.062</td><td>0.518</td><td>20.645</td><td>7.427</td><td>0.546</td></tr><tr><td>UNet</td><td>26.272</td><td>3.886</td><td>0.467</td><td>23.618</td><td>5.275</td><td>0.398</td><td>27.063</td><td>3.548</td><td>0.572</td></tr><tr><td>EDM</td><td>27.639</td><td>3.320</td><td>0.484</td><td>25.267</td><td>4.363</td><td>0.404</td><td>28.139</td><td>3.134</td><td>0.585</td></tr><tr><td>FourierDM</td><td>26.993</td><td>3.576</td><td>0.456</td><td>26.142</td><td>3.945</td><td>0.461</td><td>27.469</td><td>3.386</td><td>0.481</td></tr><tr><td>WDM</td><td>28.270</td><td>3.087</td><td>0.555</td><td>26.512</td><td>3.780</td><td>0.542</td><td>28.793</td><td>2.907</td><td>0.649</td></tr></table>

Note. The best results are in bold, and the second-best are underlined.

![](images/e4b42a1213cfe2dc43f5e36f1a743ce17951c074b58673e769ab23e8fcd6e412.jpg)  
igure 5. Ensemble visualizations for different representative events by Wavelet Diffusion Mod

Table 4 Comparison of Efficiency Across Different Diffusion Models   

<table><tr><td>Method</td><td>Number of parameters</td><td>Input size</td><td>Sampling time</td><td>GFLOPs</td></tr><tr><td>EDM</td><td>28,316,545</td><td>H × W</td><td>9m 16.5 s</td><td>21.03</td></tr><tr><td>FourierDM</td><td>28,320,002</td><td>H × W × 2</td><td>12 m 41.9 s</td><td>90.38</td></tr><tr><td>WDM-1</td><td>28,313,092</td><td>$\f\fra{2} x 4$</td><td>2 m 34.4 s</td><td>7.76</td></tr><tr><td>WDM-2</td><td>28,347,664</td><td>$ff{x } x16$</td><td>53.4 s</td><td>2.04</td></tr></table>

Nonoe-evendto-veWave odls ivey. mu o eati 2 s   b   wes s  p meoyeort gle-sample generation. The best performance are highlighted in bold and the second-best are underlined.

# 4. Implementation Details

# 4.1. Experimental Setup

Almodels use the sameU-Net (Ronneberger et al., 201) backbone or fircomparison. The low-resoluti ut ${ \bf x } ^ { \mathrm { L R } }$ $\mathbf { x } _ { t } ^ { \mathrm { H R } }$ The encoder includes multiple downsampling stages with progressively increasing channels (96, 192, 384), each consisting of two convolutional residual blocks. Each stage employs two convolutional residual blocks. Self-attention layers aradded at the bottleneck (coarsest resolution) before beginning the upsamplingdecoder path. In diffusion models (EDM, FourierDM and WDM), the diffusion timestep $t$ is encoded using Fourier features (Tancik et al., 2020) and injected into residual blocks via affine transformations. We implement our codes in JAX (Brbury e al 018), with Flax (Heek et al, 202) forneural architecture and Optax (DeeMindet al 0) for optimization. All models were trained using the Adam optimizer (Loshchilov & Hutter, 2017) with $1 \times 1 0 ^ { - 4 }$ stepsize. An exponential moving average of the model weights was maintained with a decay factor of 0.999. All mes weeraine or 1,00epocs wit a batch size 32 n a singe 00 GU.Specicaly, we tue the TV weight via a small grid search $\lambda \in \left\{ 1 0 ^ { - 3 } , 1 0 ^ { - 4 } , 1 0 ^ { - 5 } , 1 0 ^ { - 6 } , 0 \right\}$ and selected $\lambda = 1 0 ^ { - 5 }$ , which achieved the lowest RMSE on the validation set. We provide details for the selection of $\lambda$ in Supporting Information S1. To improve learning efficiency, all models adopt a residual formulation as in Mardani et al. (2025), Watt and Mansfield (2024). Let $\tilde { x } _ { \mathrm { L R } }$ be the LR field upsampled to the HR grid from size $3 0 \times 3 0$ to $2 8 8 \times 2 8 8$ by bicubic o $x _ { \mathrm { H R } }$ d $r = { \bf x } ^ { \mathrm { H R } } - \widetilde { { \bf x } } ^ { \mathrm { L R } }$ , and the final estimate is. $\hat { \mathbf { x } } ^ { \mathrm { H R } } = \widetilde { \mathbf { x } } ^ { \mathrm { L R } } + \hat { r } .$

# 4.2. Diffusion Model Implementation

The objective in diffusion models can be parameterized in several equivalent ways. While our methodology section introduces the framework via the score function $S _ { \theta }$ , for practical implementation, we adopt the preconditioned denoising framework proposed in EDM (Karrs et al., 2022). The network is parameterized as a denoiser, $D _ { \theta } \big ( \mathbf { c } _ { \sigma } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , \sigma \big )$ $\mathbf { c } _ { 0 } ^ { \mathrm { H R } }$ Here, the network's goal is to directly predict the clean data from a noisy version. This denoiser $D _ { \theta }$ is mathematically equivalent to the scoreprediction network $S _ { \theta }$ (Y. Song et al., 2020):

$$
S _ { \theta } \big ( \mathbf { c } _ { \sigma } , \mathbf { c } ^ { \mathrm { L R } } , \sigma \big ) \approx \frac { D _ { \theta } \big ( \mathbf { c } _ { \sigma } ^ { \mathrm { H R } } , \mathbf { c } ^ { \mathrm { L R } } , \sigma \big ) - \mathbf { c } _ { \sigma } ^ { \mathrm { H R } } } { \sigma ^ { 2 } }
$$

Here we replace $t$ with $\sigma$ for the noise level follows Appendix C.1 in (Karras et al., 2022). More specifically, the drift $\begin{array} { r } { f ( t ) = - \frac { 1 } { 2 } \beta ( t ) } \end{array}$ and diffusion $g ( t ) = \sqrt { \beta ( t ) }$ coefficients in Karras et al. (2022) are reparametrize by

$$
s ( t ) = \exp \left( \int _ { 0 } ^ { t } f ( \xi ) d \xi \right) \mathrm { ~ a n d ~ } \sigma ( t ) = \sqrt { \int _ { 0 } ^ { t } \frac { g ^ { 2 } ( \xi ) \ d } { s ^ { 2 } ( \xi ) \ d } d \xi } .
$$

In    phe yalizi hav e n v $\begin{array} { r } { s ( t ) = \frac { 1 } { \sqrt { 1 + \sigma ^ { 2 } ( t ) } } } \end{array}$ and $\sigma ( t )$ with a cosine schedule (Dhariwal &

Nichol, 2021). We sample $p _ { \sigma } ( \sigma )$ uniformly sampled in $t .$ This formulation provides better performance in practice. The specific choices for noise loss weighting $w ( \sigma )$ in training are critical hyperparameters, and we follow the recommendations provided in Table 1 in Karras et al. (2022). For solving the SDE (sampling), we use the Euler-Maruyama method with 300 steps and employ Equation 5 in (Karras et al., 2022).

# 4.3. Wavelet Transform Implementation

A central component of WDM is the use of a single-level DWT with a Haar basis (Haar, 1909), implemented via th jawt (Woler, 20 pcage. Specfically, applying DT t $\mathbf { x } _ { 0 } ^ { \mathrm { H R } }$ results ur-hane $\mathbf { c } _ { 0 }$ with spatial dimensions of $1 4 4 \times 1 4 4$ The DWT maps the $2 8 8 \times 2 8 8$ image into a four-channel $1 4 4 \times 1 4 4$ tensor, representing low- and high-frequency components $( A , V , H , D )$ . Conditions on coarse images are first upscaled by bicubic interpolation to $2 8 8 \times 2 8 8$ such that its wavelet coefficients have the same size as our target resolution. The wavelet coefficients of interpolated conditions are then concatenated channel-wise to the network input directly. In the inference stage, after the reverse SDE generates the denoised wavelet coefficients $\hat { \mathbf { c } } _ { 0 }$ during e $\hat { \mathbf { x } } _ { 0 } ^ { \mathrm { H R } }$ b $2 8 8 \times 2 8 8 )$ s ton DWT (IDWT) $\mathcal { W } ^ { - 1 }$ .

# 5. Conclusion and Discussion

Our WDM couples an invertible multiresolution wavelet representation with conditional diffusion. The 2D DWT provides spatially localized basis functions that are concentrated in frequency bands and guarantees perfect reconstruction. By reorganizing the field into the LL, LH, HL, and HH subbands at hal resolution per subband, WDM operates on four $H / 2 \times W / 2$ feature maps instead of a single $H \times W$ map, enabling frequency-aware trainig on localized components andreducing the size of feature maps per branch without losing information. In contrast, Fourier-based (FourierDM) or pixel-based multi-scale models (e.g., $\mathrm { U N e t / U N e t + + }$ ,Zhou e al 01) prode coficint aays wih the same spaialdimensinalityas the iput and do not iherently redueature-map sizes. Together withafrequeny-awareloss inhe wavee domai and aT regularizerhat curbs speckle while preserving sharptransiions, this desi achieve efficient ierenc and hig-qualiyhighrelu uinsribebaaneun enan -paF space formulations.

Our proposed WDM offers a valuable tool for enhancing a variety of geoscience products (Huffman & Tan, 2025; Mazzoglioet al, 01; Smith et al. 201). Similarly, the versatility o our framework could be explore by apyi hcucgehysileha equclet   oal soil moisture, and wind speed. Beyond refining observational data sets, WDM can complement the outputs of avanmachielearnirest moels ike PanGu-Weather (Bi etal, 2023), GenCast (Lam etal., 2023), and FourCastNet (Kurth et al., 2023). While these global models achieve remarkable speed and skill at a $0 . 2 5 ^ { \circ }$ reolun, hututs an rtve ealp sud thatequ deai v as aneficint brie,rapidlytranormi coarslobal modeutputs nto targetehig-resolution eal forecasts. Furthermore, by generating hig-resolution regional data, WDM can be used to create kilometer-scale data sets, which can in turn be used to pre-train and improve the capabilities of these large-scale ML models Ha  al ; Lop-Gome l Marani  al 0. Thi esrate he wi ppliabil WDM in both observation-based and model-based workflows.

While our results are promisng, we recognize several avenues for future improvement. The current evaluation was conducted exclusively using data from Oklahoma; future work should extend analysis to other geographical regons to test the mode's perormance ndifferentmeteorological phenomena. Sinceour model is conditinal on MRMS low-resolution inputs, systematic errors or biases in MRMS can propagate to the downscaled outputs. Alth MRMS applies radar-speciic quality control (Liet al. 2020; We e al. 2018; Zhang et al, 201 ad gauge bias correction (Martinaitis et al., 2018), residual artifacts and coverage gaps remain. Extending the appch tother products . IMERGis feasble but nontrivial MERGdiffer rom MRMS in ri saci, samplnadence, rerieva physi, and gaugeajustet sratey directyubstitutth LRdriver woul introduce cross-product bias and degrade a model trained on MRMS. In practice, transfer requires harmonizing the grid and accumulation window and then aligningdistributions (eg quantile-mappingbased bias correctin and optimal transport, Maraun, 201; Wan et al., 2024; Wu et al. 2025)over an overlap period; designing and operateson fixed time instances, and a natural extension would b to incorporate temporal dynamics or patiotemporal downscaling. Beyond temporal extensions, our WDM framework is also structurally compatible with physics-informed diffusion approaches. Specificaly, physical constraints (e.g., conservation properties or PDEbased residual penalties) could be incorporated within the sampling process via physics-informed diffusion mes (Bastek et al, 024)or diffusin posterior sampling (Chun e al 03) applie i the wavelet dmi. Developing such physics-aware variants of WDM is an important direction for future work and lies beyond the scopeof the present, purely data-driven study.Methodologically, our study s based on the Haar wavelet basis, chosen for its simplicity and computational effciency. A comprehensive evaluation of other bases, such as Daubechies or biorthogonal wavelets (Daubechies, 1992), could yield different performance trade-offs for ie ype atanrent  i workFy pan techniques for accelerating the sampling process, such as Ordinary Differential Equation (ODE)-based samplers (L  l 0; J.Sone al 021 o parale smplin stratei (Shih et a 023, t ehanc he es efficiency for real-world applications.

In summary, the WDM presents a significant advancement in generative downscaling by effectively unifying conditional diffusion modeling with wavele-domain representations. Its strong empirical performance in genercvi role i ehanc ophysicaldata producs.Theramework not nl utpeors existimethos but alsopen new possibilities for improving both observational data and prognostic model outputs across the geoscience.

# Inclusion in Global Research Statement

Th rer otvowokl parhips  at collect eutse hetho insituions.All data used in this study were obtained from the NOAA MRMS system, which is publicly available through the U.. National Centersor Environmental Informatio.Accordingly, the study does not fallunder the scope of AGU's Inclusion in Global Research policy.

# Acknowledgments

C. Yi, M. Yu, and H. Yang were partially supported by the US National Science Foundation under awards DMS-2244988, DMS-2206333, IIS-2520978, CAIG-RISE2530596, the Office of Naval Research Award N00014-23-1-2007, and the DARPA D24AP00325-00. Y. Wen and W. Qian were supported by the US National Science Foundation under award CAIG-RISE2530597. This work is approved for public release; distribution is unlimited. The authors thank Lingcheng Li, Zhi Li, Songkun Yan, and SiyuZhu for valuable feedback. The authors are grateful to the reviewers for their constructive comments and suggestions during the revision process. The authors utilized ChatGPT to refine the manuscript's spelling and grammar. The implementation in this study was significantly based on JAX templates from the Swirl-Dynamics package, and C. Yi gratefully acknowledges its authors for making this resource available.

# Conflict of Interest

The authors declare no conflicts of interest relevant to this study.

# Data Availability Statement

NOAA Multi-Radar/Multi-Sensor System (MRMS) is publicly accessible from https:/registry.opendata.aws/ noaa-mrms-pds. The Storm Event Database from NOAA National Centers for Environmental Information is publicly ccessiberomhts:/wwwnce.oaa.gov/stormevents/The surce codeof this sudy sattaei Supporting Information S1 and available in Zenodo (Yi et al., 2025).

# References

A  . Journal of Applied Meteorology and Climatology, 51(1), 8499. https://doi.org/10.1175/JAMC-D-11-052.1 .   
1016/0304-4149(82)90051-5 and remote sensing magazine, 1(3), 635. https://doi.org/10.1109/mgrs.2013.2277512 Bs J.H Sun W & M.0 is. IXirXiv:20 Geophysical Research, 117(D20), 137. https://doi.org/10.1029/2012jd017979 V07 and GPCP V3.2 products. Journal of Hydromteorology, 25(2), 293309. https://doi.org/10.1175/JHM-D-23-0082.1   
1127. https://doi.org/10.3390/rs9111127 B   
1950. Quarterly Journal of the Royal Meteorological Society, 147(741), 41864227. https:/doi.org/10.1002/qj.4174 B  X     .  . Nature, 619(7970), 533538. https://doi.org/10.1038/s41586-023-06185-3 Python $^ +$ NumPy programs. http://github.com/jax-ml/jax Bradski, G. (2000). The OpenCV library. Dr. Dobb's Journal of Software Tools. ,   
88(6), 853860.https://doi.org/10.1175/BAMS-88-6-853 international conference on learning representations, Iclr 2023. vations. In arXiv preprint arXiv:2501.07447. https://doi.org/10.48550/arXiv.2501.07447   
Daubechies, I. (1992). Ten lectures on wavelets. SIAM.   
thub.com/google-deepmind   
87808794. 1198/jasa.2011.tm11181   
27(12), 15471578. https://doi.org/10.1002/joc.1556   
G   
G7 pc6 1161   
Haar, A. (1909). Zur theorie der orthogonalen funktionensysteme. Georg-August-Universitat, Gottingen. downscaling. Journal of Machine Learning Research, 24(1), 140. https://doi.org/10.5555/3648699.3649064   
uro0   
H for JAX. http://github.com/google/flax   
of the Royal Meteorological Society, 146(730), 19992049. https://doi.org/10.1002/qj.3803   
Ho J. 6851. https://doi.org/10.48550/arXiv.2006.11239   
H. Pacific Journal of Atmospheric Sciences, 50(1), 83104. https:/doi.org/10.1007/s13143-014-0029-2   
H pitation-measurement-mission   
J H. A H. H Graphics, 42(6), 114. https://doi.org/10.1145/3618373   
Information Processing Systems, 35, 2656526577. https://doi.org/10.5555/3600270.3602196   
. 1016/B978-0-08-052087-2.50007-4 Association for Computing Machinery. https://doi.org/10.1145/3592979.3593412   
10.1126/science.adi2336   
doi.org/10.48550/arXiv.1609.04802 Remote Sensing Reviews, 8(4), 313340. https://doi.org/10.1080/02757259409532206   
Lee, J.-S., & Pottier, E. (2017). Polarimetric radar imaging: From basics to applications. CRC Press.   
L  H Sensing, 12(8), 1258. https://doi.org/10.3390/rs12081258   
L C. nowcasts. Geophysical Research Letters, 32(14), L14801. https://doi.org/10.1029/2005GL023451   
L cliatereconstuction. pj ClimateanAtmospheriScience, 7(1),131.https://doi.org/10.1038/s41612-24-00679-1   
L P computer vision and pattern recognition workshops (pp. 773782).   
L Wasserstein regularization. arXiv preprint arXiv:2410.00381. https:/doi.org/10.48550/arXiv.2410.00381   
ao/   
1711.05101 steps. Advances in Neural Information Processing Systems, 35, 57755787.   
48550/arXiv.2006.14200   
. https://doi.org/10.1175/jcli-d-12-00821.1   
amospheiownscalingComications Earth&Envionmet, 6(1), 124.ttps://doi.org10.1038/s43247-025-02042-5   
mosicke pritati atios.ouralHyrology 191,87tts://doi.r/10.1/jh03.1 Remote Sensing, 11(6), 677. https://doi.org/10.3390/rs11060677   
at  E .01. noaa.gov/stormevents/ m/reflectivity Multiscale Modeling and Simulation, 4(2), 460489. https://doi.org/10.1137/040605412   
conference on computer vision and pattern recognition (pp. 1019910208).   
III (Vol. 18, pp. 234241). American Geophysical Union, 94(13), 121122. https://doi.org/10.1002/2013EO130001 work. Artificial Intelligence in Medicine, 129, 102314. https://doi.org/10.1016/j.artmed.2022.102314   
S . processing systems (Vol. 36, pp. 42634276).   
21957/rcxqfmg0 org/10.1175/BAMS-D-14-00173.1   
differential equations. arXiv preprint arXiv:2011.13456. htps://doi.org/10.48550/arXiv.2011.13456   
S187. https://doi.org/10.1088/0266-5611/19/6/059 5555/3495724.3496356 https://doi.org/10.1016/j.jhydrol.2013.02.029   
. 1162/NECO_a_00142   
Y 08079v1   
l  0   
Magazine, 26(1), 98117.https://doi.org/10.1109/MSP.2008.930649   
R.ii   
org/10.1002/qj.3253   
D-19-0286.1   
W outpu: A comparison of methods. Water Resources Research, 34(11), 29953008. https://doi.org/10.1029/98WR02577   
Geography, 21(4), 530548. https://doi.org/10.1177/030913339702100403   
Friedrich-Wilhelms-Universität Bonn. Retrieved from https:/nbn-resolving.org/urn:nbn:de:hbz:5-63361   
nalioetpsClhae,6(), 18916ttps:/r10.023/:LIM.0000.9   
2502.03749. Retrieved from https://arxiv.org/abs/2502.03749   
Y C.   . H wavelet diffusion. Zenodo. https://doi.org/10.5281/zenodo.18663402   
00174.1   
Zhou, Z., Rahman Siddiquee, M. M., Tajbakhsh, N., & Liang, J. (2018). Une $^ { + + }$ : A nested u-net architecture for medical image segmentation. In International workshop on deep learning in medical image analysis (pp. 311).