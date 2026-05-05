# Hard-Constrained Deep Learning for Climate Downscaling

paula.harder@mila.quebec

Paula Harder Fraunhofer ITWM, Kaiserslautern, Germany Mila Quebec AI Institute, Montreal, Canada

Alex Hernandez-Garcia∗ Mila Quebec AI Institute, Montreal, Canada University of Montreal, Montreal, Canada

Venkatesh Ramesh∗ Mila Quebec AI Institute, Montreal, Canada University of Montreal, Montreal, Canada

Qidong Yang Mila Quebec AI Institute, Montreal, Canada New York University, New York, USA

Prasanna Sattegeri IBM Research, New York, USA

Daniela Szwarcman IBM Research, Brazil

Campbell D. Watson IBM Research, New York, USA

David Rolnick Mila Quebec AI Institute, Montreal, Canada McGill University, Montreal, Canada

# Abstract

The availability of reliable, high-resolution climate and weather data is important to inform long-term decisions on climate adaptation and mitigation and to guide rapid responses to extreme events. Forecasting models are limited by computational costs and, therefore, often generate coarse-resolution predictions. Statistical downscaling, including superresolution methods from deep learning, can provide an efficient method of upsampling low-resolution data. However, despite achieving visually compelling results in some cases, such models frequently violate conservation laws when predicting physical variables. In order to conserve physical quantities, here we introduce methods that guarantee statistical constraints are satisfied by a deep learning downscaling model, while also improving their performance according to traditional metrics. We compare different constraining approaches and demonstrate their applicability across different neural architectures as well as a variety of climate and weather data sets. Besides enabling faster and more accurate climate predictions through downscaling, we also show that our novel methodologies can improve super-resolution for satellite data and natural images data sets.

Harder et al.

# 1. Introduction

Accurate modeling of weather and climate is critical for taking effective action to combat climate change. In addition to shaping global understanding of climate change, local and regional predictions guide adaptation decisions and provide the impetus for action to reduce greenhouse gas emissions (Gutowski et al., 2020). Predicted and observed quantities such as precipitation, wind speed, and temperature impact decisions in sectors such as agriculture, energy, and transportation. While these quantities are often required at a fine geographical and temporal scale to ensure informed decision-making, most climate and weather models are extremely computationally expensive to run (sometimes taking months even on supercomputers), resulting in coarse-resolution predictions. Thus, there is a need for fast methods that can generate high-resolution data based on the low-resolution models that are commonly available.

The terms downscaling in climate science and super-resolution (SR) in machine learning (ML) refer to a map from low-resolution (LR) input data to high-resolution (HR) versions of that same data; the high-resolution output is referred to as the super-resolved (SR) data. Downscaling via established statistical methods—statistical downscaling—has been long used by the climate science community to increase the resolution of climate data (Maraun and Widmann, 2018). In statistical downscaling, there are two subfields, perfect prognosis and model output statistics (Maraun and Widmann, 2018). Whereas perfect prognosis learns the relationship between LR and HR observations, model output statistics learns directly the function from model output to observations, including a form of bias correction.

In perfect prognosis, predictands and predictors usually include different variables. If both inputs and outputs consist of the same variables, this is referred to as super-resolution, even in a climate context. In parallel, computer vision SR has evolved rapidly using various deep learning architectures, with such methods now including super-resolution convolutional neural networks (CNNs) (Dong et al., 2016), generative adversarial models (GANs) (Wang et al., 2018a), vision transformers (Yang et al., 2020), and normalizing flows (Lugmayr et al., 2020). Increasing the temporal resolution via frame interpolation is also an active area of research for video enhancement (Liu et al., 2017) that can be transferred to spatiotemporal climate data. Recently, deep learning approaches have been applied to a variety of climate and weather data sets, covering both model output data and observations. In addition to using neural networks to learn parametrization, replace model parts in a hybrid setup, or run full forecasts, downscaling is a field for deep learning to improve and accelerate Earth system simulations (Reichstein et al., 2019). Climate super-resolution has mostly focused on CNNs (Vandal et al., 2017), recently shifting toward GANs (Stengel et al., 2020; Wang et al., 2021).

Most statistical downscaling tools are applied offline as a tool for post-processing. In that case, machine learning methods can be directly employed on the output data, following data reformatting. However, downscaling tools could be applied online within a global climate model too (e.g. Quiquet et al. (2018)), where a lower resolution output of a climate model part is downscaled, and its high-resolution version is fed back into the climate model.

There are certain tasks that are more suited for hard-constraining than others. One important point is that there exists a relationship between low-resolution and high-resolution samples for downscaling or between input and output for other tasks, given by an equation. This can be the case when modeling physical quantities, with, for example, mass or energy conservation that exists between LR and HR pairs. On the one hand, if we consider compressed or blurry images and the task is to remove the effects of compression or blur, there may be no known constraint between low and high resolution, so constraining methodologies would not be applicable. On the other hand, for some data from e.g. satellites or telescopes, images are created by summing photons across a given field of view, so the value at a given pixel can be interpreted as the sum of values at unobserved subpixels; in such cases, hard constraints could potentially be useful.

In this work, we introduce novel methods to strictly enforce physics-inspired consistency constraints between low-resolution (input) and high-resolution (output) images. We do this via a constraint layer at the end of a neural architecture, which renormalizes the prediction either additively, multiplicatively, or with an adaptation of the softmax layer. We use climate and weather data sets based on European Center for Medium-Range Weather Forecasts (ECMWF) reanalysis data version 5 (ERA5) (Hersbach et al., 2020), Weather Research and Forecast Model (WRF) data (Auger et al., 2021), and the Norwegian Earth System Model (NorESM) (Seland et al., 2020) data, spanning different quantities such as water content, temperature, water vapor, and liquid water content. For the ERA5 data, we increase the resolution by different factors, we create data sets with an enhancement of factors ranging from 2 over 4 and 8 to 16. We show the utility of our methods across architectures including CNNs, GANs, CNN-RNNs, and a novel architecture that we introduce to apply super-resolution in both spatial and temporal dimensions. Besides climate data sets, we show that our methods are able to improve predictive accuracies for lunar satellite imagery super-resolution as well as on standard image super-resolution benchmark data sets, like Set5, Set14, Urban100 and BSD100. Our code is available at https://github. com/RolnickLab/constrained-downscaling and our main data set can be found at https: //drive.google.com/file/d/1IENhP1-aTYyqOkRcnmCIvxXkvUW2Qbdx/view.

Contributions Our main contributions can be summarized as follows:

• We introduce a novel constraining methodology for deep learning-based downscaling methods, which guarantees that physical consistency constraints such as mass and energy conservation between low-resolution and high-resolution are satisfied.   
• We show that our method improves predictive performance across different deep learning architectures on a variety of climate data sets.   
• Additionally, we show that our method increases the accuracy of super-resolution in other domains, such as natural images and satellite imagery.   
• Finally, we introduce a new deep learning architecture for downscaling along both spatial and temporal dimensions.

# 2. Related work

Deep Learning for Climate Downscaling There exists extensive work on ML methods for climate and weather observation and prediction downscaling, from CNN architectures (Vandal et al., 2017) to GANs (Stengel et al., 2020) and normalizing flows (Groenke et al., 2020). Recently, GANs have become a very popular architecture choice, including many

Harder et al.

works on precipitation model downscaling (Wang et al., 2021; Watson et al., 2020; Chaudhuri and Robertson, 2020) as well as other quantities such as wind and solar data (Stengel et al., 2020). Unified frameworks comparing methods and benchmarks were introduced by Baño Medina et al. (2020) to assess different SR-CNN setups and by Kurinchi-Vendhan et al. (2021) with the introduction of a new data set for wind and solar SR. To date, there has been limited work on spatiotemporal SR with climate data. Some authors have looked at super-resolving multiple time steps at once without increasing the temporal resolution (Harilal et al., 2021; Leinonen et al., 2021). Serifi et al. (2021) did increase the temporal resolution by simply treating the time steps as different channels and using a standard SR-CNN.

Constrained Learning for Climate Various works on ML for climate science have attempted to enforce certain physical constraints via soft penalties in the loss (Beucler et al., 2019), linearly constrained neural networks for convection (Beucler et al., 2021), or aerosol microphysics emulation (Harder et al., 2022) using completion or correction methods. Zanna and Bolton (2020) and Zanna and Bolton (2021) use a final fixed convolutional layer to achieve momentum and vorticity conservation in an ML ocean model. A different line of work incorporates constraints into machine learning based on flux balances (Sturm and Wexler, 2020, 2022; Yuval et al., 2021). These strategies use domain knowledge of how properties flow to ensure conservation of different quantities. Instead of predicting tendencies directly, fluxes are predicted. Hess et al. (2022) introduces one global constraint to be applied to bias-correct the precipitation prediction generated by a GAN. Outside of climate science, recent work has emerged on enforcing hard constraints on the output of neural networks (e.g. Donti et al. (2021)).

Constrained Learning for Downscaling In super-resolution for turbulent flows, MeshfreeFlowNet (Jiang et al., 2020) employs a physics-informed model which adds PDEs as regularization terms to the loss function. In parallel to our work, the first approaches employing hard constraints for climate-related downscaling were introduced: Geiss and Hardin (2023) introduced an enforcement operator applied to multiple CNN architectures for scientific data sets. A CNN with a multiplicative renormalization layer is used for atmospheric chemistry model downscaling in Geiss et al. (2022). We are the first to compare a variety of different hard-constraining approaches and also apply them to multiple deep learning architectures.

# 3. Enforcing constraints

When modeling physical quantities such as precipitation or water mass, principled relationships such as mass conservation can naturally be established between low-resolution and high-resolution samples. Here, we introduce a new methodology to incorporate these constraints within a neural network architecture. We choose hard constraints enforced through the architecture over soft constraints that use an additional loss term. Hard constraints guarantee certain constraints even at inference time, whereas soft constraining encourages the network to output values that are close to satisfying constraints, by minimizing a penalty during training, but do not provide any guarantees. Additionally, for our case hard constraining increases the predictive ability, and soft constraining can lead to unstable training and an accuracy-constraints trade-off (Harder et al., 2022). Adding hard constraints restricts the hypothesis space to a smaller subspace that satisfies the constraints. With that, we reformulate the learning problem to an easier problem and achieve better results including prior knowledge.

# 3.1 Setup

Consider the case of downscaling low-resolution pixels $x$ by a factor of $N$ in each linear dimension, and let $n : = N ^ { 2 }$ . Let $y _ { i } , i = 1 , \ldots , n$ be the values in the predicted high-resolution patch that correspond to $x$ . The set $\{ y _ { i } \}$ for $i = 1 , \ldots , n$ is also referred to as a super-pixel. Then, a conservation law takes the form of the following constraint:

$$
{ \frac { 1 } { n } } \sum _ { i = 1 } ^ { n } y _ { i } = x .
$$

Depending on the predicted quantity, there may additionally be an inequality constraint associated with the data. In our work, there was only one example, concerning the positivity of several physical quantities (e.g. water mass). The inequality for this case would be:

$$
\forall i \in [ [ 1 , n ] ] , y _ { i } \geq 0 .
$$

We note that the methodologies we suggest in this work only deal with this special case.

# 3.2 Constraint layer

We introduce three different alternatives as constraint layers: additive constraining, multiplicative constraining, and softmax-based constraining. These are all added at the end of any neural architecture, as shown in Figure 2, and all satisfy Eq. 1 by construction. The constraints are applied for each pair of input pixel $x$ and the corresponding SR $N \times N$ patch. An illustration is shown in Figure 1. We will use $\tilde { y } _ { i } , i = 1 , \ldots , n$ to denote the intermediate outputs of the neural network before the constraint layer and $y _ { i } , i = 1 , \ldots , n$ to be the final outputs after applying the constraints.

Additive constraining For our Additive Constraint Layer (AddCL), we take the intermediate outputs and reset them using the following operation:

$$
y _ { j } = \tilde { y } _ { j } + x - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \tilde { y } _ { i } .
$$

We also consider a more complex additive approach, the Scaled Additive Constraint Layer (ScAddCL), which was introduced in parallel work to ours by Geiss and Hardin (2023):

$$
y _ { j } = \tilde { y } _ { j } + ( x - \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \tilde { y } _ { i } ) \cdot \frac { \sigma + \tilde { y } _ { i } } { \sigma + \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \tilde { y } _ { i } } ,
$$

with $\begin{array} { r } { \sigma : = \mathrm { s i g n } \big ( \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \tilde { y } _ { i } - x \big ) } \end{array}$ , so $\sigma \in \{ - 1 , 1 \}$ The pixel values are assumed to in $\lfloor - 1 , 1 \rfloor$ . For more details see Geiss and Hardin (2023).

Harder et al.

Multiplicative constraining For the Multiplicative Constraint Layer (MultCL) approach, we rescale the intermediate output using the corresponding input value $x$ :

$$
y _ { j } = \tilde { y } _ { j } \cdot \frac { x } { \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \tilde { y } _ { i } } .
$$

A similar approach is used in Geiss et al. (2022). Note that this approach can violate non-negativity constraints (e.g. 18 pixels per 128x128 patch for 8 $\times$ upsampling, see Table 5), so it is sometimes detrimental. Multiplicative constraining can however be generalized by introducing any function $g$ :

$$
y _ { j } = g ( \tilde { y } _ { j } ) \cdot \frac { x } { \frac { 1 } { n } \sum _ { i = 1 } ^ { n } g ( \tilde { y } _ { i } ) } .
$$

If $g$ is positive, the output is guaranteed to be positive too.

![](images/43382891fac1ea5f0408711f9f72fb25a7dbe8e281881dc59d67b9dcd7a238dc.jpg)  
Figure 1: Our Softmax Constraining Layer (SmCL) is shown for one input pixel $x$ and the corresponding predicted $2 \times 2$ super-pixel for the case of 2 $\times$ upsampling. This layer is added at the end of a NN and enforces given constraints guaranteed by construction. Besides equality constraints, it enforces positivity of the outputs.

Softmax constraining For predicting quantities like atmospheric water content, we want to enforce the output to be non-negative for it to be physically valid. Here, we use a softmax multiplied by the corresponding input pixel value $x$ :

$$
y _ { j } = \exp { ( \tilde { y } _ { j } ) } \cdot \frac { x } { \frac { 1 } { n } \sum _ { i = 1 } ^ { n } \exp { ( \tilde { y } _ { i } ) } } .
$$

This Softmax Constraint Layer (SmCL) is a special case of Eq. (6) with $g = \exp$ and enforces $y _ { i } \geq 0 , i = 1 , \ldots , n$ .

![](images/c3472b447c5979b052f81b2dca055cc21467f9823db286bfae84695965997fd7.jpg)  
Figure 2: The CNN architecture used here for $2 \times$ upsampling including the constraint layer (in red). The LR input is passed to the last layer, the constraint layer, to enforce the constraint and produce a consistent HR output.

Differences of Constraint Layers The four different constraint layers have in common that they all enforce Eq. (1) by construction and we will see in Section 6 that the differences in performance are rather small. To point out and summarize the differences: Whereas ScAddCl $( [ - 1 , 1 ] )$ and MultCL (non-zero) are restricted in the range of input values they can handle, AddCL and SmCL work with any inputs. SmCL gives only positive outputs, which can be either beneficial by serving as an additional physical constraint or too restrictive if the output domain includes negative values. MultCL might get unstable for values close to zero. Additionally, the choice of constraint layer influences the variance among super-pixels, with SmCL having the highest variance (see Table 13):

# 3.3 Generalization of our constraining methodologies

The focus of this work is on a consistency constraint for downscaling, but the methodology is not limited to this and can be applied to different setups. It can be slightly adapted to e.g. enforce a weighted formulation of Eq. (1), global constraint, or mass conservation constraints for emulation. Here we show how our constraint layers can be employed for different cases, starting with a more general setup and then formulating special relevant cases.

# 3.3.1 Generalization setup

We consider the learning task (supervised or unsupervised), where $X \in \mathbb { R } ^ { n _ { \mathrm { i n } } }$ is our input and $y \in \mathbb { R } ^ { n _ { \mathrm { o u t } } }$ the final output. Let $( I _ { j } ) _ { j = 1 , \ldots , n _ { p } }$ be a partition of $\{ 1 , \dots , n _ { \mathrm { o u t } } \}$ into $n _ { p }$ subsets ( $n _ { p }$ determines how many different constraints are imposed, e.g. $n _ { \mathrm { i n } }$ for our downscaling setup), $g _ { i j } : \mathcal { D } \subset \mathbb { R } \to \mathbb { R } , \ i \in I _ { j }$ an invertible function and $h _ { j } : \mathbb { R } ^ { n _ { \mathrm { o u t } } }  \mathbb { R }$ an arbitrary function. The set of constraints is given by

$$
\sum _ { i \in I _ { j } } g _ { i j } ( y _ { i } ) = h _ { j } ( X ) ,
$$

for each $j = 1 , \dotsc , n _ { p }$ .

These constraints can then be enforced with the above-introduced layers restated as follows

$$
\begin{array} { r c l } { { y _ { i } ^ { \mathrm { A d d C L } } } } & { { = } } & { { g _ { i j } ^ { - 1 } ( \tilde { y } _ { i } + \displaystyle \frac { 1 } { n } h _ { j } ( X ) - \displaystyle \frac { 1 } { n } \sum _ { k \in I _ { j } } \tilde { y } _ { k } ) , } } \\ { { } } & { { } } & { { } } \\ { { y _ { i } ^ { \mathrm { M u l t C L } } } } & { { = } } & { { g _ { i j } ^ { - 1 } ( \tilde { y } _ { i } \cdot \displaystyle \frac { h _ { j } ( X ) } { \sum _ { k \in I _ { j } } \tilde { y } _ { k } } ) , } } \\ { { } } & { { } } & { { } } \\ { { y _ { i } ^ { \mathrm { S m C L } } } } & { { = } } & { { g _ { i j } ^ { - 1 } ( \exp { ( \tilde { y } _ { i } ) } \cdot \displaystyle \frac { h _ { j } ( X ) } { \sum _ { k \in I _ { j } } \exp { ( \tilde { y } _ { k } ) } } ) , } } \end{array}
$$

for $i \in I _ { j }$ and $j = 1 , \dotsc , n _ { p }$ .

The main case considered in this work (Eq. (1) is a special case with $h _ { j } ( X ) = n X _ { j }$ for $j$ indexing all super-pixels and $g$ being the identity function. Note that MultCl and SmCL cannot be directly applied if $h _ { j } \equiv 0$ for any $j$ , leading to a constant prediction.

# 3.3.2 Weighted formulation

In an Earth system modeling context data often originates from a latitude-longitude grid. This implies that the areas in each field are not exactly the same. The downscaling consistency constraint (Eq. (1)) is then changed to a weighted formulation:

$$
{ \frac { 1 } { n } } \sum _ { i = 1 } ^ { n } \alpha _ { i } y _ { i } = x .
$$

Analogously, the AddCL, MultCl, and SmCL are reformulated as

$$
\begin{array} { r c l } { { y _ { i } ^ { \mathrm { A d d C L } } } } & { { = } } & { { \displaystyle \frac { 1 } { \alpha _ { i } } ( \tilde { y } _ { i } + x - \frac { 1 } { n } \sum _ { i = k } ^ { n } \tilde { y } _ { k } ) . } } \\ { { \mathrm { } } } & { { } } & { { } } \\ { { y _ { i } ^ { \mathrm { M u l t C L } } } } & { { = } } & { { \displaystyle \tilde { y } _ { i } \cdot \frac { x } { \alpha _ { i } \frac { 1 } { n } \sum _ { k = 1 } ^ { n } \tilde { y } _ { k } } } } \\ { { \mathrm { } } } & { { } } & { { \mathrm { } } } \\ { { y _ { i } ^ { \mathrm { S m C L } } } } & { { = } } & { { \displaystyle \exp \left( \tilde { y } _ { i } \right) \cdot \frac { x } { \alpha _ { i } \frac { 1 } { n } \sum _ { k = 1 } ^ { n } \exp \left( \tilde { y } _ { k } \right) } } } \end{array}
$$

We note that in our case we do not use a weighted formulation, since the ERA5 LR data is created by average pooling without weighting and the WRF data covers a small area, so there the lat-lon cells have about the same area.

# 3.3.3 Relaxing constraints and global constraining

The constraint layers can be relaxed by increasing the constraint window size; this can then impose soft constraints. In the extreme case, this would reduce the number of constraints to one and gives the possibility of adding global constraint. The constraints would be the same as in Eq. (1), but with $n$ being the number of total pixels.

# 3.3.4 Application in emulation

Our constraining methodology is not limited to downscaling and can enforce mass conservation e.g. in emulation tasks. An example could be aerosol microphysics emulation (Harder et al.,

2022), where different aerosol masses need to be conserved within each time step. The predicted aerosol masses among different size bins $y _ { i } , i \in I _ { \mathrm { d u s t } }$ for a specific aerosol type, eg. dust, have to add up to the sum of the input aerosol masses $X _ { i } , i \in I _ { d u s t }$ of the same species:

$$
\sum _ { i \in I _ { \mathrm { d u s t } } } y _ { i } = \sum _ { i \in I _ { \mathrm { d u s t } } } X _ { i }
$$

This conservation of mass can be enforced with the AddCL, MultCl, or SmCl:

$$
\begin{array} { r c l } { { y _ { i } ^ { \mathrm { A d d C L } } } } & { { = } } & { { \displaystyle \tilde { y } _ { i } + \sum _ { k \in I _ { \mathrm { d u s t } } } X _ { k } - \sum _ { k \in I _ { \mathrm { d u s t } } } \tilde { y } _ { k } \smallskip } } \\ { {  } } & { { } } & { { } } \\ { { y _ { i } ^ { \mathrm { M u l t C L } } } } & { { = } } & { { \displaystyle \tilde { y } _ { i } \cdot \frac { \sum _ { k \in I _ { \mathrm { d u s t } } } X _ { k } } { \sum _ { k \in I _ { \mathrm { d u s t } } } \tilde { y } _ { k } \smallskip } } } \\ { {  } } & { { } } & { {  \times \mathrm { s m C L } } } \\ { { y _ { i } ^ { \mathrm { S m C L } } } } & { { = } } & { { \exp \left( \tilde { y } _ { i } \right) \cdot \frac { \sum _ { k \in I _ { \mathrm { d u s t } } } X _ { k } \ } { \sum _ { k \in I _ { \mathrm { d u s t } } } \exp \left( \tilde { y } _ { k } \right) } } } \end{array}
$$

Here, SmCL again would additionally guarantee positive masses.

# 4. Data

To test and evaluate our proposed method, we create a variety of data sets as well as use existing and established ones. We generate multiple data sets based on the ERA5 data using average pooling to create the LR inputs, which has been the standard methodology in climate downscaling studies (see e.g. Serifi et al. (2021); Leinonen et al. (2021)). We also use data sets based on the outputs of models such as the Weather and Research Forecasting (WRF) Model and the Norwegian Earth System Model (NorESM) that contain real low-resolution simulation data matched to high-resolution data. Finally, we test our methods on non-climate data sets: lunar satellite imagery and natural images. An overview of all the different data sets used can be found in Table 1.

# 4.1 ERA5 data set

The ERA5 data set (Hersbach et al., 2020) is a so-called reanalysis product from the ECMWF that combines model data with worldwide observations. The optimal physical model state that best fits the observations is found through the process of data assimilation. ERA5 is available as global, hourly data with a $0 . 2 5 ^ { \circ } \times 0 . 2 5 ^ { \circ }$ resolution, which is roughly 25 km per pixel in the mid-latitudes. It covers all years starting from 1950.

Total water content data set For this work, the quantity we focus on is the total column water (tcw) that is given in $\mathrm { { k g / m ^ { 2 } } }$ and describes the vertical integral of the total amount of atmospheric water content, including water vapour, cloud water, and cloud ice but not precipitation.

Spatial SR data To obtain our high-resolution data points we extract a random $1 2 8 \times 1 2 8$ pixel image from each available time step (each time step is $7 2 1 \times 1 4 4 0$ and there are roughly 60,000 time steps available). We randomly sample 40,000 data points for training and 10,000 for each validation and testing. The low-resolution counterparts are created by taking the

Harder et al.

Table 1: The different data sets we use to test our constraint layers. The names are given to identify the data sets throughout the paper. Most data sets are based on ERA5 atmospheric water content data and LR is generated synthetically, we include different upsampling factors, an ood case, and temporal data sets. Additional data sets include the moist static energy (MEn) data set as well as WRF and NorESM model data. Lunar and natural images give non-climate application data sets. The results for data sets in bold can be found in the main paper the rest is given in the appendix for improved focus and clarity.

<table><tr><td>Name</td><td>SOurce</td><td>Type</td><td>DIM. LR/HR</td><td>SIZE TRAIN /VAL/TEST</td></tr><tr><td>TCW2</td><td>ERA5</td><td>WATER CONT.</td><td>(1,64,64)/(1,128,128)</td><td>40K/10K/10K</td></tr><tr><td>TCW4</td><td>ERA5</td><td>WATER CONT.</td><td>(1,32,32)/(1,128,128)</td><td>40K/10k/10K</td></tr><tr><td>TCW8</td><td>ERA5</td><td>WATER CONT.</td><td>(1,16,16)/(1,128,128)</td><td>40k/10k/10K</td></tr><tr><td>TCW16</td><td>ERA5</td><td>WATER CONT.</td><td>(1,8,8)/(1,128,128)</td><td>40K/10k/10K</td></tr><tr><td>TCW OOD</td><td>ERA5</td><td>WATER CONT.</td><td>(1,32,32)/(1,128,128)</td><td>40K/10k/10K</td></tr><tr><td>TCW T1</td><td>ERA5</td><td>WATER CONT.</td><td>(3,32,32)/(3,128,128)</td><td>40K/10k/10K</td></tr><tr><td>TCW T2</td><td>ERA5</td><td>WATER CONT.</td><td>(2,32,32)/(3,128,128)</td><td>40K/10k/10K</td></tr><tr><td>MEN</td><td>ERA5</td><td>WATER VAPOR LIQ. WATER</td><td>(3,32,32)/(3,128,128)</td><td>40k/10k/10K</td></tr><tr><td></td><td></td><td>TEMP.</td><td></td><td></td></tr><tr><td>WRF</td><td>WRF</td><td>TEMP.</td><td>(1,45,45)/(1,135,135)</td><td>20K/4K/4K</td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr><tr><td>NorEsm</td><td>NorEsm</td><td></td><td></td><td>24K/12k/12K</td></tr><tr><td></td><td></td><td>TEMP.</td><td>(1,32,32)/(1,64,64)</td><td></td></tr><tr><td>LUNaR</td><td>SATELL.</td><td>PHOTONS</td><td>(1,32,32)/(1,128,128)</td><td>132K/16K/16K</td></tr><tr><td>Nat</td><td>Nat. IMAGES</td><td>RGB</td><td>(3,128,128)/(3,512,512)</td><td>VAR.</td></tr></table>

mean over $N \times N$ patches, where $N$ is our upsampling factor. A sample pair is shown in Figure 3 a). This operation is physically sound, considering that conservation of water content means that the water content (density per squared meter) described in an LR pixel should be equal to the average of the corresponding HR pixels. We can also observe in LR-modeled data such as WRF data (see below) that the modeled quantities in a low-resolution run are approximately the mean of a high-resolution run, which further justifies our coarsening strategy.

Spatio-Temporal data sets Including the temporal evolution of our data, we create two additional data sets. For the first data set, one sample consists of 3 successive time steps, the same time steps for both input and target, but at different resolutions. This is done to perform spatial SR for multiple time steps simultaneously, see Figure 3 b). We select three random $1 2 8 \times 1 2 8$ pixel areas per global image, resulting in the same number of examples as the procedure described above. We split the data randomly as before, and each time step is downsampled by taking the spatial mean. We then create a second data set, that is built for the learning task of increasing both spatial and temporal dimensions. We again crop three images out of a series of three successive time steps to obtain our high-resolution target. To create the low-resolution input, we decrease both temporal and spatial dimensions. To decrease the temporal resolution, we remove the intermediate (the second) time step in each sample, i.e. perform sub-sampling. To decrease the spatial resolution we apply the same operation as before, i.e. compute the mean spatially. These results result in two LR inputs, see Figure 3 c). Temporally coarse-graining by subsampling not by averaging is done to avoid leakage of future information into previous time steps

![](images/587bb1e908b62acf5fb7f83aa76044f2af57d5686f99f73c4590fe69e6d670c8.jpg)  
Figure 3: Samples of the three different data set types used in this work. a) A data pair we use for our standard spatial super-resolution task. The input is an LR image and the target is the HR version of that. b) A data pair for performing SR for multiple time steps simultaneously. The input is a time series of LR images and the output is the same time series in HR. c) A data pair where SR is performed both temporally and spatially, with two LR time steps as input and 3 HR time steps as a target.

OOD data set For the data sets described above, the train-val-test split is done randomly. To understand how our constraining influences out-of-distribution generalization, we create a data set with a split in time. Here, we expect patterns to appear in the later time steps that are out-of-distribution of what was previously observed. We train on older data and then test on more recent years: for training, we use the years 1950-2000, for validation 2001-2010, and for final testing 2011-2020.

Energy data set Also originating from the ERA5 data, we create a second data set including different physical variables coming with different constraints as well. This data set is constructed to preserve moist static energy and water masses while predicting water vapor, liquid water content, and air temperature. The variables are taken from the pressure level at 850hPa.

# 4.2 WRF data

In Watson et al. (2020), a data set using the Advanced Research version of the WRF Model is introduced. It comprises hourly operational weather forecast data for Lake George in New York, USA from 2017-01-01 to 2020-03-20. More details about the model and its configuration can be found in Watson et al. (2020). The variable we consider for this work is the temperature at 2m above the ground. Unlike the previous data sets, this one does not involve synthetic downsampling but includes two forecasts run at different resolutions with

Harder et al.

different physics-based parameterizations: one at 9 km horizontal resolution and one at 3 km. Our goal is to predict the 3 km resolution temperature field given the 9 km one and builds on work by Auger et al. (2021), which used the same data set.

# 4.3 Constraints in our data sets

In predicting distinct physical quantities, there are different constraints we need to consider. Most of our data sets include the downscaling constraints given by (1), which are satisfied by the LR-HR pairs either approximately (for simulations that are run at LR and HR with quantities respecting physical conservation laws) or exactly (in the case of average pooling for creating the LR version). We detail the constraints in the following subsections.

Water content conservation For predicting the total column-integrated water content, we are given the low-resolution water content $Q ^ { ( L R ) }$ and must obtain the super-resolved version ${ Q } ^ { ( S R ) }$ . The downscaling constraint or mass conservation constraint (1) for each LR pixel $q ^ { ( L R ) }$ and the corresponding super-pixel $( q _ { i } ^ { ( S R ) } ) _ { i = 1 , \dots , n }$ is then given by

$$
{ \frac { 1 } { n } } \sum _ { i = 1 } ^ { n } q _ { i } ^ { ( S R ) } = q ^ { ( L R ) } .
$$

Moist static energy conservation One of our tasks includes predicting column-integrated water vapor, liquid water, and temperature while conserving both water mass and moist static energy. As described above, water mass conservation is straightforward, directly applying our constraining methodology. On the other hand, the (column-integrated) moist static energy $S$ is approximated by:

$$
S \approx ( ( 1 - Q _ { v } ) \cdot c _ { p d } + Q _ { L } \cdot c _ { l } ) \cdot T + L _ { v } \cdot Q _ { v } ,
$$

where

$$
L _ { v } \approx 2 . 5 0 0 8 \cdot 1 0 ^ { 6 } + ( c _ { p w } - c _ { L } ) \cdot ( T - 2 7 3 . 1 6 )
$$

is the latent heat of vaporization in $( J k g ^ { - 1 } )$ . The water vapor $Q _ { v } [ k g \cdot k g ^ { - 1 } ]$ , the liquid water $Q _ { L } [ k g \cdot k g ^ { - 1 } ]$ , and the temperature $T [ K ]$ are being predicted, whereas $c _ { p d } , c _ { p v }$ and $c _ { L } [ J \cdot K ^ { - 1 } \cdot k g ^ { - 1 } ]$ are heat capacity constants.

We use the following procedure to predict these quantities while conserving moist static energy:

1. Given LR $T ^ { L R } , Q _ { V } ^ { L R } , Q _ { L } ^ { L R }$

2. Calculate LR $S ^ { L R }$ with (11)

3. Predict SR $S ^ { S R } , Q _ { v } ^ { S R } , Q _ { L } ^ { S R }$ while enforcing (1) using one of our constraint layers

4. Calculate SR $T ^ { S R }$ using (11) and SR $S ^ { S R } , Q _ { v } ^ { S R } , Q _ { L } ^ { S R }$ .

This means we predict $T ^ { S R }$ not directly, but by predicting $S ^ { S R }$ . We are then able to predict the temperature $T$ while ensuring (approximate) energy conservation by applying our constraint layer to the prediction of SSR.

Different simulations If the LR-HR pairs are not created by taking the local mean of the HR but by using two simulations run at different resolutions, the downscaling constraint is not automatically satisfied in the data. This is the case for our WRF and NorESM data sets (NorESM data is discussed in the appendix; here, we focus on WRF). Even though the downscaling constraint is not exactly obeyed (see Figure 4), it is approximately, and we can still apply our constraining in the same way as before. If the real low-resolution data and the downsampled high-resolution data are not significantly dissimilar, constraining can still benefit the predictive ability.

![](images/afc0eb36885dce305a46b008ff16a53cb357a5c61c578c2dd178309a71eb9832.jpg)

Figure 4: A LR-HR pair from the WRF temperature data. HR and LR come from different runs using the same model at different resolutions. Here we compare the real LR with the low-resolution data created by average pooling of the HR, written as DS(HR). It shows that there is not an exact match between LR and downsampled HR, which makes the success of a constraint layer more difficult. The violation of the downscaling constraint in the WRF data set is 0.684 on average.

# 5. Experimental setup

We conduct two sets of experiments:

1. Show the applicability of our constraining method to different neural network architectures.   
2. Show the applicability of our constraining method to different data sets and different constraint types.

In most of our experiments, we use synthetic low-resolution data created by applying average pooling to the original high-res samples, as is usually done to test perfect prognosis downscaling setups. Additionally, we consider cases with pairs of real low-res and high-res simulations to show that our methods work in the intended final application.

# 5.1 Architectures

We test our constraint methods throughout a variety of standard deep learning SR architectures including an SR CNN, conditional GAN, a combination of an RNN and CNN for spatio-temporal SR, and a new architecture combining optical flow with CNNs/RNNs to

Harder et al.

increase the resolution of the temporal dimension. The original, unconstrained versions of these architectures then also serves as a comparison for our constraining methodologies.

SR-CNNs Our SR CNN network, similar to Lim et al. (2017), consists of convolutional layers using $3 \times 3$ kernels and ReLU activations. The upsampling is performed by a transpose convolution followed by residual blocks (convolution, ReLU, convolution, adding the input, ReLU). The architecture for 2 $\times$ downscaling is shown in Figure 2.

SR-GAN A conditional GAN architecture (Mirza and Osindero, 2014) is a common choice for super-resolution (Ledig et al., 2016). Our version uses the above-introduced CNN architecture as the generator network. The discriminator is used from (Ledig et al., 2016), it consists of convolutional layers with a stride of 2 to decrease the dimensionality in each step, with ReLU activation. It is trained as a classifier to distinguish SR images from real HR images using a binary cross-entropy loss. The generator takes as input both Gaussian noise as well as the LR data and then generates an SR output. It is trained with a combination of an MSE loss, helping reconstruction, and the adversarial loss given by the discriminator, like a standard SR GAN, e.g. Ledig et al. (2017).

SR-ConvGRU We apply an SR architecture based on the GAN presented by Leinonen et al. (2021), which uses ConvGRU layers to address the spatio-temporal nature of superresolving a time series of climate data. Here, we use the generator on its own, both during inference and training time without the discriminator, providing a deterministic approach.

![](images/f26b0b07c75f71ec3d67a314770c909528b8af0cc0868f1031b040746b9a3bce.jpg)  
Figure 5: Our novel spatio-temporal architecture, combining Deep Voxel Flow and a ConvGRU. The inputs are two LR images at two times, the first part predicts the in-between time step using the Deep Voxel Flow model, the second part increases the spatial resolution of the three time steps using a Convolutional GRU net.

SR-FlowConvGRU To increase the temporal resolution of our data we employ the Deep Flow method (Liu et al., 2017), a deep learning architecture for video frame interpolation combining optical flow methods with neural networks. We introduce a new architecture combining the Deep Flow model and the ConvGRU network (FlowConvGRU): First, we increase the temporal resolution resulting in a higher-frequency time-series of LR images on which we then apply the ConvGRU architecture to increase the spatial resolution. The combined neural networks are then trained end-to-end. The architecture is shown in Figure 5.

# 5.2 Training

Our models were trained with the Adam optimizer, a learning rate of 0.001, and a batch size of 256. We trained for 200 epochs, which took about 3—6 hours on a single NVIDIA A100 Tensor Core GPU, depending on the architecture. All models use the MSE as their criterion, the GAN additionally uses its discriminator loss term. All the data are normalized between 0 and 1 for training, except for the cases where the ScAddCL is applied. In the case of this constraint layer we scale the data between -1 and 1 as proposed in Geiss and Hardin (2023). For our time-dependent models though, ConvGRU and FlowConvGRU, we are scaling between 0 and 1, because the original scaling led to NaN-values during training.

# 5.3 Baselines

Pixel enlargement This baseline consists of scaling the LR input to the same size as the HR by duplicating the pixels. We include this to have reference metrics that reflect how close the LR is to the HR data. This baseline conserves mass by construction.

Bicubic upsampling As a simple non-ML baseline, we use bicubic interpolation for spatial SR and take the mean of two frames for temporal SR.

Soft constraining Soft-constraining has been successfully applied before to a variety of physics-informed deep-learning tasks. Here we use it to see how it compares to hard constraints. Soft-constraining is done by adding a regularization term to the loss function. Our MSE loss is then changed to the following:

$$
\operatorname { L o s s } = ( 1 - \alpha ) \cdot \operatorname { M S E } + \alpha \cdot \operatorname { C o n s t r a i n t } { \mathrm { ~ v i o l a t i o n } } ,
$$

where the constraint violation is the mean overall constraint violations between an input pixel $x$ and the corresponding super-pixel $y _ { i } , i = 1 , \ldots , n$ :

$$
{ \mathrm { C o n s t r a i n t ~ v i o l a t i o n } } = \mathrm { M S E } \left( { \frac { 1 } { n } } \sum _ { i = 1 } ^ { n } y _ { i } , \ x \right) .
$$

We conducted an experiment to investigate the impact of $\alpha$ values on final model performance;   
the results are reported in the appendix. For our main paper we choose $\alpha = 0 . 9 9$ .

Unconstrained counterparts Furthermore, we always compare against an unconstrained version of the above-introduced standard SR NN architectures (SR-CNN, SR-GAN, SR-ConvGRU, SR-FlowConvGRU).

Clipping We also run the standard CNN, but with clipping applied at inference. This is a common practice to remove negative values. Results can be found in the appendix, see Table 4. This method does not guarantee mass conservation nor significantly improves performance.

# 6. Results and discussion

For evaluating our results, we use typical metrics for weather and climate super-resolution: root-mean-square error (RMSE), mean absolute error (MAE) and mean bias as well as typical metrics for super-resolution: peak signal-to-noise ratio (PSNR), structural similarity index measure (SSIM), multi-scale SSIM (MS-SSIM), Pearson correlation and Fractional Skill Score (FSS). We show RMSE and MS-SSIM in the main paper, while the others can be found in the appendix. Most metrics are highly correlated in our case. For the GAN giving a probabilistic prediction, we also use continuous ranked probability score (CRPS). Because we are interested in the violation of conservation laws and predicting non-physical values, we also look at the average constraint violation, the number of (unwanted) negative pixels, and the average magnitude of negative values. We additionally look at the variance among the pixels within a predicted super-pixel and investigate the difference for constraining methods. The key results are aggregated in Figure 6.

![](images/930ae51509ecbf03bd99cdbc9c281acdfaf24a98c3cb6887cbc55664b70a400d.jpg)  
Figure 6: Metrics for different constraining methods and architectures applied to the water content data sets (TCW4, TCW T1 and TCW T2), calculated over 10,000 test samples. The mean and confidence interval from 3 runs are shown, for RMSE and MS-SSIM relative to the Enlarge baseline for number of negative pixels (per mil.) and mass conservation violation the absolute values are shown. The framed box indicates that the method achieves zero violation of the physics, no negative pixels or mass conservation up to numerical precision. Tables with more metrics can be found in the appendix

# 6.1 Different constraining methods

Whereas hard-constraining shows exact conservation and appears to enhance performance, the application of soft-constraining on the other hand does decrease constraint violation, but still maintains a significant magnitude of it, which can be seen in Figure 6 for example. Also, soft-constraining seems to suffer from an accuracy-constraints trade-off, where depending on the regularization factor $\alpha$ , either the constraint violation is reduced, or the accuracy increases, but it struggles to do both simultaneously. A table for different $\alpha$ is shown in the appendix. Among the hard-constraining methodologies, the multiplicative renormalization layer, MultCL, performs the weakest in terms of predictive skills (see Figure 6), which could be due to instability when inputs get close to zero. The three other methods, ScAddCL, AddCL, and SmCL, often have very similar measurements. SmCL shows the advantage of also enforcing positivity when necessary (see Figure 6). ScAddCL divides the number of violation by more than 2 compare to the AddCL and MulCL gets close to zero violation in many cases.

# 6.2 Different architectures

As shown in Figure 6 for all architectures (CNN, GAN, ConvGRU, FlowConvGRU), adding the constraint layers enforces the constraint and improves the evaluation metrics compared to the CNN case. Constraining the GAN leads to less of a performance boost, but AddCL and SmCL still enhance the predictions compared to the unconstrained GAN. Including the temporal dimensions, the constraining improves the prediction quality much more significantly than in the case with just a single time step (see Figure 6).

# 6.3 Different data sets and constraints

The success of our constraining methodology does not depend on the upsampling factor: in Table 5, we can see that the constraining methods work well and improve all metrics for upsampling factors of 2, 4, 8, and 16. When applied to our out-of-distribution data set, the improvement achieved by adding constraints is even more pronounced than for the randomly split data (see results in the appendix). The constraints can help architectures with their generalization ability.

Not only mass can be conserved, but other quantities such as moist static energy. We show that moving on to different quantities of the ERA5 data set, temperature, water vapor, and liquid water. Looking at Table 10 (see appendix), one can observe similar results for liquid water $Q _ { L }$ and water vapor $Q _ { v }$ as for the total water content: ScAddCL, AddCL, and SmCL significantly improve results in all measures over the unconstrained CNN, while enforcing energy and mass conservation. For temperature, on the other hand, MultCL performs the strongest, followed by SmCL, whereas AddCL and ScAddCL achieve smaller improvements in the scores.

Our WRF temperature data set includes low-resolution data points drawn from a separate simulation, rather than downsampling, and therefore it results in much harder tasks. Table 2 shows that the scores are improved slightly with our constraint layer, this might be counterintuitive given there is a violation in the training data, but this violation is relatively small, it appears like random noise, so no bias is introduced. This way the constraints again

Harder et al.

lead to a simpler learning problem and are able to improve performance. The fact, that the constraints are slightly violated in the original data set could motivate soft-constraining, but nevertheless, we can observe that soft-constraining harms the predictive performance, while hard-constraining is surprisingly beneficial. The constraint violation in the original data has an RMSE of 0.6838 on average.

Table 2: We show four metrics for different constraining methods applied to the SR CNN applied on the WRF temperature data, calculated over 10,000 test samples. We choose the most common (RMSE, MAE, SSIM) and relevant (constr. viol) for our cases. The mean is taken over 3 runs. The best scores are highlighted in bold blue.

<table><tr><td>Data</td><td>MODEL</td><td>COnstraint</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>COnstr. VIOL.</td></tr><tr><td>WRF</td><td>EnLarge</td><td>NONE</td><td>1.015</td><td>0.648</td><td>94.51</td><td>0.000</td></tr><tr><td>WRF</td><td>CNN</td><td>NONE</td><td>0.952</td><td>0.618</td><td>94.92</td><td>0.181</td></tr><tr><td>WRF</td><td>CNN</td><td>SOFT</td><td>1.020</td><td>0.660</td><td>94.57</td><td>0.032</td></tr><tr><td>WRF</td><td>CNN</td><td>SmCL</td><td>0.950</td><td>0.592</td><td>95.25</td><td>0.000</td></tr></table>

![](images/2114e9a6cafb68f32c95f6cc8beb0ed23fe0e45f82e3b84bdbd042947e78b80a.jpg)  
Figure 7: A random prediction for the WRF temperature test data set. We compare unconstrained and softmax-constrained predictions. It can be seen that in this case, the constraining improves the visual quality significantly including more fine-grain details.

Finally, we also show that applying our constraint methodology can improve results in other domains, even in cases where there is no physics involved. We see that both for the lunar satellite imagery and the natural images benchmark data sets, the application of our SmCL improves the traditional metrics, as shown in Tables 15 and 16.

# 6.4 Perceptual quality of predictions

Additionally to an enhancement quantitatively, we can see an improved visual quality for some examples, as shown in Figure 8 and 9 for the water content data. For the WRF temperature forecast data, we see a very significant improvement in the perceptual quality of the prediction. Looking at an example, such as shown in Figure 7, we can see how much more detail is added to the prediction when adding our constraining. For the lunar satellite imagery, Figure 19 shows that applying constraints can make the image slightly less blurry.

![](images/21cfe5644380ef063cd5914dab2eaeaba68eb5123b0f1b8988bfa8d019d25ac4.jpg)  
Figure 8: One example image from the test set. Shown here are the LR input, different constrained and unconstrained predictions, and the HR image as a reference. This example is from the TCW4 test data set. For the unconstrained CNN prediction, we can observe some artifacts in the lower left part, which get amplified by applying soft-constraining but decreased using hard-constraining like AddCL, ScAddCL, or SmCl.

# 6.5 Development of error during training

Observing how the MSE develops during training (see Figure 10), we can see that the curve of the constrained network is generally lower than the unconstrained one. Additionally, it can be seen that constraining helps smooth both the training and validation curves.

# 6.6 Spatial distribution of errors

A known issue in downscaling methods is the so-called coastal effect, where errors of predictions tend to be more pronounced in coastal regions. Besides coastal region areas, mountain ridges can also be critical. In Figure 11, we show the error of the unconstrained prediction for water content and the softmax-constrained prediction. We can see that both predictions show more errors in coastal and mountainous regions. However, if we analyze the difference in errors between the unconstrained and constrained versions, we can see in Figure 12 that constraining leads to lower errors in those areas.

![](images/f8adcce5ef20621762b5b49fb948090d099b9ae991dd5ea610597a6dffe71210.jpg)  
Figure 9: One example image is chosen randomly from the test set. Each model was trained for the same target resolution but with a different upsampling factor. The first row shows the LR inputs for each resolution and the last row the corresponding HR ground truth. The second and third rows show the prediction of an unconstrained CNN and with the SmCL, respectively.

# 6.7 Limitations

In the case of our WRF data set, we have seen that the constraining methodology can improve predictive performance even if the underlying constraints are slightly violated by the original data. In cases where low-resolution and its high-resolution counterpart are too far apart, our model is not always able to increase the predictive skill. We built a data set from two different resolutions of the Norwegian Earth System Model (NorESM) (Seland et al., 2020), and applying our constraining methods improved the visual similarity of the predictions, but decreased the predictive ability. We provide scores and plots in the appendix. In the case of other sampling strategies such as subsampling spatially, our methods are not applicable in their current form and they depend on having constraints that can be formulated with Eq. (8).

![](images/fa62254e9fcccc634fdd8d3e4bd79d5625b076031f94b917e170fcc56dbb78a6.jpg)  
Figure 10: The development of training and validation errors with increasing iterations during training. Shown for an unconstrained CNN and CNN $^ +$ SmCL applied to the water content data. We can observe how hard constraining accelerates convergence and smooths the learning curve, both measured in training and validation error.

![](images/6460ba5318a694031e89dbac6def4aa0bcd0d6e53b30b2e11924728576f5f9ba.jpg)  
Figure 11: The errors of the global predictions for unconstrained and constrained (SmCL) CNNs, when compared to the ground truth. The CNN is applied per $3 2 \times 3 2$ patch and then put together for a global predictions at a random time step. Used here is the TCW4 data set. We can observe how the stronger errors in coastal and mountainous regions for the unconstrained predictions are dampened by soft-max constraining.

# 7. Conclusion and future work

This work presents a novel methodology to incorporate physics-inspired downscaling hard constraints into neural network architectures for climate super-resolution. We show that this method performs well across different deep learning architectures, upsampling factors, predicted quantities, and data sets. We demonstrate its effectiveness both on standard downscaling data sets and on data created by independent simulations. Our constrained models are not only guaranteed to satisfy consistency such as mass conservation between LR and HR, but also increase predictive performance across metrics and use cases. Compared to soft-constraining through the loss function, our methodology does not suffer from the common accuracy-constraints enforcement trade-off. Our hard-constraining performance enhancement is not only limited to climate super-resolution but also noticeable in satellite imagery of the lunar surface as well as standard benchmark data sets of natural images. Within the climate context, our constraint layer can help with common issues connected to deep learning applied to downscaling: it dampens the coastal effect, errors get lower in critical regions, out-of-distribution generalization is improved and training can be more stable. Hard-constraining can weaken performance if the enforced relationships are strongly violated in the true data (see NorESM data). If a bias exists in the LR (or other input) it can be propagated to the HR prediction by constraining on the LR.

Future work could extend the application of our constraint layer to other climate-related tasks beyond downscaling. Climate model emulation (e.g. Beucler et al. (2021) and Harder et al. (2021)) for example could strongly benefit from a reliable and performance-enhancing method to enforce physical laws. For post-processing purposes, the offline application of our method, our code is readily available. To deploy these constrained super-resolution methods online, the next step is to use Fortran-Python bridges (e.g. (Ott et al., 2020)) to include them in global climate model runs.

# Acknowledgement and Disclosure of Funding

PH acknowledges the funding received by the Fraunhofer Institute for Industrial Mathematics. DR was funded in part by the Canada CIFAR AI Chairs Program. The authors also are grateful for support from the NSERC Discovery Grants program, material support from NVIDIA in the form of computational resources, and technical support from the Mila IDT team in maintaining the Mila Compute Cluster.

# Appendix A: Tuning soft-constraining

Here we investigate the influence of the factor $\alpha$ on the soft-constraining method in more detail. Table 3 shows how the increase of $\alpha$ improves the mass conservation but only up to a value between 0.014 and 0.017. At the same time, it shows that the predictive skill decreases with the increase of $\alpha$ significantly.

Table 3: Metrics calculated over 10,000 validation samples. The best scores are highlighted in bold blue, second best in bold black.

<table><tr><td>DatA</td><td>ALPHA</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>MASS VIOL.</td><td>#NEG PER MIL.</td></tr><tr><td>TCW4</td><td>0.0001</td><td>0.241</td><td>0.102</td><td>99.95</td><td>0.021</td><td>1.21</td></tr><tr><td>TCW4</td><td>0.001</td><td>0.237</td><td>0.100</td><td>99.96</td><td>0.022</td><td>0.12</td></tr><tr><td>TCW4</td><td>0.01</td><td>0.247</td><td>0.103</td><td>99.96</td><td>0.022</td><td>1.39</td></tr><tr><td>TCW4</td><td>0.1</td><td>0.252</td><td>0.104</td><td>99.95</td><td>0.023</td><td>0.41</td></tr><tr><td>TCW4</td><td>0.9</td><td>0.268</td><td>0.110</td><td>99.95</td><td>0.020</td><td>16.83</td></tr><tr><td>TCW4</td><td>0.99</td><td>0.297</td><td>0.133</td><td>99.94</td><td>0.014</td><td>31.01</td></tr><tr><td>TCW4</td><td>0.999</td><td>0.477</td><td>0.261</td><td>99.84</td><td>0.016</td><td>600.96</td></tr><tr><td>TCW4</td><td>0.9999</td><td>0.706</td><td>0.433</td><td>99.71</td><td>0.017</td><td>3867.90</td></tr><tr><td>TCW4</td><td>1</td><td>2.618</td><td>1.814</td><td>94.22</td><td>0.017</td><td>960.42</td></tr></table>

# Appendix B: Clipping for nonnegativity

As natural RGB images have a well-defined range, it is common in CNN and GAN implementations to clip the pixels at inference time to the desired range, removing negative values, for example. Here, in Table 4 we show that doing that gives a very small increase in performance, but still performs significantly worse than SmCL, which achieves also zero negative values. We want to point out that a combination of a constraint layer such as MultCL and clipping would lead to the clipping layer to destroy the enforced consistency given by the contraint layer if applied afterwards.

Table 4: Metrics for different constraining methods applied to the SR CNN $^ +$ clipping applied on the water content data set, calculated over 10,000 test samples. The mean is taken over 3 runs. The best scores are highlighted in bold blue.

<table><tr><td>Data</td><td>MODEL</td><td>ConstraInT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>Mass vIoL. PER MIL.</td><td>#NEG</td></tr><tr><td>TCW4</td><td>CNN</td><td>NONE</td><td>0.661</td><td>0.327</td><td>99.39</td><td>0.059</td><td>2.41</td></tr><tr><td>TCW4</td><td>CNN</td><td>CLIP</td><td>0.657</td><td>0.326</td><td>99.440</td><td>0.058</td><td>0</td></tr><tr><td>TCW4</td><td>CNN</td><td>SmCL</td><td>0.582</td><td>0.291</td><td>99.49</td><td>0.000</td><td>0</td></tr></table>

![](images/b3a10470e0e8820f2cea9a0988af0e3aaea85893c9970e9ff649b6fe5798743c.jpg)  
Figure 12: The difference in the errors of constrained and unconstrained predictions from Figure 11. Positive values (red) mean a higher error in the unconstrained version. We trim values at 3, so everything that has a difference greater than 3 is shown as full red for better visibility.

# Appendix C: Score tables

We show the tables with the mean scores that are displayed as Figures in the main paper and additionally include the MAE.

One observation from TFigure 13 is that the RMSE improvement is better for lower upsampling factors but the other way around for MS SSIM. A potential explanation: For higher upsampling factors it gets increasingly difficult to achieve good visual (read high SSIM) quality, whereas the RMSE is still relatively easy to minimize. Here, adding the constraint layers have more leverage to improve.

# Appendix D: Additional scores

We look at additional scores for our water content data set. We investigate the mean bias (mean over the difference for each pixel value of prediction and truth), the peak signal-tonoise ratio (PSNR), the structural similarity index measure, the Pearson correlation (Corr), and the negative mean (the average magnitude of predicted negative values, the average is calculated over all predicted values, including positive, that are set to zero to calculate the negative mean). These metrics show a similar trend then the metrics shown in the

Table 5: Metrics for different constraining methods applied to an SR CNN, calculated over 10,000 test samples of the water content data. The mean is taken over 3 runs. The best scores are highlighted in bold blue, second best in bold.

<table><tr><td>Data</td><td>FACT.</td><td>MOdEL</td><td>COnstraINT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM PER MIL.</td><td>MasS VIOL.</td><td>#NeG</td></tr><tr><td>TCW2</td><td>2x</td><td>EnLarge</td><td>NONE</td><td>0.422</td><td>0.361</td><td>99.61</td><td>0.000</td><td>0</td></tr><tr><td>TCW2</td><td>2x</td><td>BICUBIC</td><td>NONE</td><td>0.322</td><td>0.137</td><td>99.90</td><td>0.066</td><td>0.25</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>NONE</td><td>0.251</td><td>0.105</td><td>99.95</td><td>0.026</td><td>1.40</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>SOFT</td><td>0.301</td><td>0.137</td><td>99.23</td><td>0.016</td><td>104.65</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>AddCL</td><td>0.216</td><td>0.092</td><td>99.96</td><td>0.000</td><td>1.31</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>ScAddCL</td><td>0.199</td><td>0.0876</td><td>99.96</td><td>0.000</td><td>0.02</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>MULtCL</td><td>0.223</td><td>0.094</td><td>99.96</td><td>0.000</td><td>0</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>SmCL</td><td>0.215</td><td>0.094</td><td>99.96</td><td>0.000</td><td>0</td></tr><tr><td>TCW4</td><td>4x</td><td>Enlarge</td><td>NONE</td><td>1.286</td><td>0.717</td><td>97.60</td><td>0.000</td><td>0</td></tr><tr><td>TCW4</td><td>4x</td><td>BICUBIC</td><td>NONE</td><td>0.800</td><td>0.401</td><td>99.12</td><td>0.169</td><td>0.53</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>NONE</td><td>0.657</td><td>0.326</td><td>99.40</td><td>0.058</td><td>2.41</td></tr><tr><td>TCW4</td><td>4X</td><td>CNN</td><td>SOFT</td><td>0.801</td><td>0.410</td><td>99.15</td><td>0.023</td><td>581.54</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>AddCL</td><td>0.580</td><td>0.290</td><td>99.50</td><td>0.000</td><td>1.42</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>ScAddCL</td><td>0.575</td><td>0.289</td><td>99.50</td><td>0.000</td><td>0.07</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>MultCL</td><td>0.606</td><td>0.300</td><td>99.47</td><td>0.000</td><td>0</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>SmCL</td><td>0.582</td><td>0.291</td><td>99.49</td><td>0.000</td><td>0</td></tr><tr><td>TCW8</td><td>8X</td><td>Enlarge</td><td>NONE</td><td>2.181</td><td>1.294</td><td>92.39</td><td>0.000</td><td>0</td></tr><tr><td>TCW8</td><td>8X</td><td>BICUBIC</td><td>NONE</td><td>1.557</td><td>0.900</td><td>96.49</td><td>0.318</td><td>6.56</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>NONE</td><td>1.358</td><td>0.782</td><td>97.15</td><td>0.109</td><td>15.48</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>SOFT</td><td>1.640</td><td>0.965</td><td>96.06</td><td>0.029</td><td>103,702</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>AddCL</td><td>1.267</td><td>0.733</td><td>97.41</td><td>0.000</td><td>632.32</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>ScAddCL</td><td>1.264</td><td>0.734</td><td>97.41</td><td>0.000</td><td>0.15</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>MuLtCL</td><td>1.331</td><td>0.733</td><td>97.22</td><td>0.000</td><td>0.10</td></tr><tr><td>TCW8</td><td>8x</td><td>CNN</td><td>SmCL</td><td>1.268</td><td>0.734</td><td>97.40</td><td>0.000</td><td>0</td></tr><tr><td>TCW16</td><td>16X</td><td>EnLarge</td><td>NONE</td><td>3.425</td><td>2.159</td><td>85.55</td><td>0.000</td><td>0</td></tr><tr><td>TCW16</td><td>16x</td><td>BICUBIC</td><td>NONE</td><td>2.723</td><td>1.730</td><td>91.72</td><td>0.510</td><td>53.67</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>NONE</td><td>2.450</td><td>1.545</td><td>92.68</td><td>0.203</td><td>4.15</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>SOFT</td><td>2.794</td><td>1.776</td><td>90.74</td><td>0.036</td><td>2250.77</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>AddCL</td><td>2.364</td><td>1.491</td><td>92.96</td><td>0.000</td><td>457.34</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>ScAddCL</td><td>2.368</td><td>1.495</td><td>92.94</td><td>0.000</td><td>2.12</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>MuLtCL</td><td>2.409</td><td>1.518</td><td>92.77</td><td>0.000</td><td>0.17</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>SmCL</td><td>2.368</td><td>1.492</td><td>92.95</td><td>0.000</td><td>0</td></tr></table>

main paper: all of them are improved by adding constraints in our architecture. Without or with soft constraining there are small biases appearing in the predictions, but hard constraining removes those biases. PSNR is a function of the MSE and therefore shows the same trend as it. SSIM and correlation give very similar results, with ScAddCL, AddCL,

Harder et al.

Table 6: Metrics for different constraining methods applied to an SR GAN, calculated over 10,000 test samples of the 4x upsampling water content data. The mean is taken over 3 runs. The best scores are highlighted in bold blue, and the second best in bold.

<table><tr><td>Data</td><td>MoDEL</td><td>ConstraInT</td><td>RMSE</td><td>MAE</td><td>CRPS</td><td>MS-SSIM PER MIL.</td><td>Mass vioL.</td><td>#NEG</td></tr><tr><td>TCW4</td><td>GAN</td><td>NONE</td><td>0.628</td><td>0.313</td><td>0.1522</td><td>99.44</td><td>0.0453</td><td>3.46</td></tr><tr><td>TCW4</td><td>GAN</td><td>AddCL</td><td>0.602</td><td>0.306</td><td>0.1519</td><td>99.46</td><td>0.000</td><td>7.38</td></tr><tr><td>TCW4</td><td>GAN</td><td>ScAddCL</td><td>0.604</td><td>0.305</td><td>0.1508</td><td>99.46</td><td>0.000</td><td>0.05</td></tr><tr><td>TCW4</td><td>GAN</td><td>MuLtCL</td><td>0.732</td><td>0.406</td><td>0.1978</td><td>99.13</td><td>0.000</td><td>0</td></tr><tr><td>TCW4</td><td>GAN</td><td>SmCL</td><td>0.603</td><td>0.310</td><td>0.1520</td><td>99.46</td><td>0.000</td><td>0</td></tr></table>

Table 7: Metrics for different constraining methods applied to an SR ConvGRU, calculated over 10,000 test samples of the water content data. The best scores are highlighted in bold blue, second best in bold.

<table><tr><td>Data</td><td>MODEL</td><td>ConstrainT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>MasS VIOL. PER MIL.</td><td>#NEG</td></tr><tr><td>TCW T1</td><td>Enlarge</td><td>NONE</td><td>1.292</td><td>0.718</td><td>97.72</td><td>0.000</td><td>0</td></tr><tr><td>TCW T1</td><td>BICUBIC</td><td>NONE</td><td>0.807</td><td>0.402</td><td>99.16</td><td>0.169</td><td>2.16</td></tr><tr><td>TCW T1</td><td>ConvGRU</td><td>NONE</td><td>0.672</td><td>0.340</td><td>99.42</td><td>0.102</td><td>55.45</td></tr><tr><td>TCW T1</td><td>ConvGRU</td><td>AddCL</td><td>0.499</td><td>0.260</td><td>99.64</td><td>0.000</td><td>1358.49</td></tr><tr><td>TCW T1</td><td>ConvGRU</td><td>ScAddCL</td><td>0.499</td><td>0.260</td><td>99.64</td><td>0.000</td><td>10.58</td></tr><tr><td>TCW T1</td><td>ConvGRU</td><td>MultCL</td><td>0.903</td><td>0.472</td><td>98.98</td><td>0.000</td><td>0.25</td></tr><tr><td>TCW T1</td><td>ConvGRU</td><td>SmCL</td><td>0.500</td><td>0.260</td><td>99.64</td><td>0.000</td><td>0</td></tr></table>

and SmCL showing the best scores. Overall we can see that soft-constraining leads to the most significantly negative predictions, which would cause issues in the context of climate models and predictions.

# Appendix E: Additional Visualizations

Here we present some visualizations, a prediction by the GAN (Figure 14), the FlowConvGRU (Figure 15), unconstrained and constrained example prediction from BSD100 and Urban100 (Figure 20), and a global prediction for water content (Figure 16).

Table 8: Metrics for different constraining methods applied to our FlowConvGRU, calculated over 10,000 test samples of the water content data set. The best scores are highlighted in bold blue, second best in bold.

<table><tr><td>Data</td><td>MODEL</td><td>ConstrainT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>MasS vIoL. PER MIL.</td><td>#NEG</td></tr><tr><td>TCW T2</td><td>InterPoLation</td><td>NONE</td><td>0.834</td><td>0.428</td><td>99.10</td><td>0.169</td><td>2.14</td></tr><tr><td>TCW T2</td><td>FlowConvGRu</td><td>NONE</td><td>0.673</td><td>0.352</td><td>99.40</td><td>0.072</td><td>18.27</td></tr><tr><td>TCW T2</td><td>FlowConvGRU</td><td>AddCL</td><td>0.509</td><td>0.275</td><td>99.63</td><td>0.000</td><td>37.10</td></tr><tr><td>TCW T2</td><td>FlowConvGRU</td><td>ScAddCL</td><td>0.509</td><td>0.274</td><td>99.63</td><td>0.000</td><td>13.40</td></tr><tr><td>TCW T2</td><td>FLowConvGRU</td><td>MultCL</td><td>0.719</td><td>0.383</td><td>99.27</td><td>0.000</td><td>0</td></tr><tr><td>TCW T2</td><td>FlowConvGRU</td><td>SmCL</td><td>0.514</td><td>0.276</td><td>99.62</td><td>0.000</td><td>0</td></tr></table>

Table 9: Metrics for different constraining methods applied to the SR CNN applied on the OOD water content data set, calculated over 10,000 test samples. The mean is taken over 3 runs. The best scores are highlighted in bold blue.

<table><tr><td>Data</td><td>ModEL</td><td>Constraint</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>Mass vIoL. PER MIL.</td><td># NEG</td></tr><tr><td>TCW OOD</td><td>Enlarge</td><td>NONE</td><td>1.274</td><td>0.711</td><td>97.60</td><td>0.000</td><td>0</td></tr><tr><td>TCW OOD</td><td>BICUBIC</td><td>NONE</td><td>0.792</td><td>0.397</td><td>98.63</td><td>0.167</td><td>0.55</td></tr><tr><td>TCW OOD</td><td>CNN</td><td>NONE</td><td>0.661</td><td>0.327</td><td>99.39</td><td>0.059</td><td>4.93</td></tr><tr><td>TCW OOD</td><td>CNN</td><td>AddCL</td><td>0.575</td><td>0.287</td><td>99.50</td><td>0.000</td><td>1.65</td></tr><tr><td>TCW OOD</td><td>CNN</td><td>ScAddCL</td><td>0.573</td><td>0.288</td><td>99.50</td><td>0.000</td><td>0.21</td></tr><tr><td>TCW OOD</td><td>CNN</td><td>MULtCL</td><td>0.591</td><td>0.294</td><td>99.47</td><td>0.000</td><td>0</td></tr><tr><td>TCW OOD</td><td>CNN</td><td>SmCL</td><td>0.579</td><td>0.289</td><td>99.49</td><td>0.000</td><td>0</td></tr></table>

# Appendix F: NorESM data

Our NorESM data set is based on the second version of the Norwegian Earth System Model (NorESM2), which is a coupled Earth System Model developed by the NorESM Climate modeling Consortium (NCC), based on the Community Earth System Model, CESM2. We build our data set on two different runs: NorESM-MM which has a 1-degree resolution for model components and NorESM2-LM which has a 2-degree resolution for atmosphere and land components. We use the temperature at the surface (tas) and a time period from 2015 to 2100. The scenarios ssp126 and ssp585 are used for training ssp370 for validation and ssp245 for testing. By cropping into $6 4 \times 6 4$ and $3 2 \times 3 2$ pixels, each scenario contains 12k data points. The results for the NorESM data are shown in Table 14: the best scores are in all cases achieved by the unconstrained CNN. This is probably due to the stronger violation

Harder et al.

Table 10: Metrics for different constraining methods applied to the SR CNN, calculated over the test set for water vapor, liquid water, and temperature. The mean is taken over 3 runs. For $Q _ { L }$ , RMSE, MAE, and Constr. violation are scaled by a factor of $1 0 ^ { 3 }$ for readability. The best scores are highlighted in bold blue, second best in bold.

<table><tr><td>DatA</td><td>VAR.</td><td>MoDEL</td><td>COnstraINT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>CONsTR. VIOL.</td></tr><tr><td>MEN</td><td>Qv</td><td>ENLarge</td><td>NONE</td><td>0.474</td><td>0.262</td><td>94.74</td><td>0.000</td></tr><tr><td>MEN</td><td>Qv</td><td>BICUBIC</td><td>NONE</td><td>0.326</td><td>0.182</td><td>97.12</td><td>0.07</td></tr><tr><td>MEN</td><td>Qv</td><td>CNN</td><td>NONE</td><td>0.260</td><td>0.141</td><td>98.14</td><td>0.02</td></tr><tr><td>MEN</td><td>Qv</td><td>CNN</td><td>AddCL</td><td>0.250</td><td>0.133</td><td>98.28</td><td>0.00</td></tr><tr><td>MEN</td><td>Qv</td><td>CNN</td><td>ScAddCL</td><td>0.250</td><td>0.133</td><td>98.28</td><td>0.00</td></tr><tr><td>MEN</td><td>Qv</td><td>CNN</td><td>MuLtCL</td><td>0.250</td><td>0.133</td><td>98.28</td><td>0.00</td></tr><tr><td>MEN</td><td>Qv</td><td>CNN</td><td>SmCL</td><td>0.248</td><td>0.132</td><td>98.30</td><td>0.00</td></tr><tr><td>MEN</td><td>QL</td><td>Enlarge</td><td>NONE</td><td>0.0217</td><td>0.00862</td><td>98.34</td><td>0.00000</td></tr><tr><td>MEN</td><td>QL</td><td>BICUBIC</td><td>NONE</td><td>0.0186</td><td>0.00765</td><td>98.96</td><td>0.00236</td></tr><tr><td>MEN</td><td>QL</td><td>CNN</td><td>NONE</td><td>0.0157</td><td>0.00617</td><td>99.15</td><td>0.00067</td></tr><tr><td>MEN</td><td>QL</td><td>CNN</td><td>AddCL</td><td>0.0155</td><td>0.00588</td><td>99.18</td><td>0.00000</td></tr><tr><td>MEN</td><td>QL</td><td>CNN</td><td>ScAddCL</td><td>0.0155</td><td>0.00588</td><td>99.17</td><td>0.00000</td></tr><tr><td>MEN</td><td>QL</td><td>CNN</td><td>MuLtCL</td><td>0.0166</td><td>0.00647</td><td>99.06</td><td>0.00000</td></tr><tr><td>MEN</td><td>QL</td><td>CNN</td><td>SmCL</td><td>0.0155</td><td>0.00585</td><td>99.17</td><td>0.00000</td></tr><tr><td>MEN</td><td>T</td><td>ENLarge</td><td>NONE</td><td>0.470</td><td>0.288</td><td>99.03</td><td>0.0</td></tr><tr><td>MEN</td><td>T</td><td>BICUBIC</td><td>NONE</td><td>0.281</td><td>0.156</td><td>99.67</td><td>159.1</td></tr><tr><td>MEN</td><td>T</td><td>CNN</td><td>NONE</td><td>0.459</td><td>0.287</td><td>99.03</td><td>139.7</td></tr><tr><td>MEN</td><td>T</td><td>CNN</td><td>AddCL</td><td>0.276</td><td>0.160</td><td>99.67</td><td>0.0</td></tr><tr><td>MEN</td><td>T</td><td>CNN</td><td>ScAddCL</td><td>0.280</td><td>0.163</td><td>99.67</td><td>0.0</td></tr><tr><td>MEN</td><td>T</td><td>CNN</td><td>MULtCL</td><td>0.270</td><td>0.155</td><td>99.69</td><td>0.0</td></tr><tr><td>MEN</td><td>T</td><td>CNN</td><td>SmCL</td><td>0.272</td><td>0.155</td><td>99.68</td><td>0.0</td></tr></table>

of the downscaling constraints between low-resolution and high-resolution samples. We can see a significant difference between the real LR and the HR downsampled, as shown in Figure 18. The violation of the constraints here is 2.48 (RMSE), which is much higher than for the WRF case (0.68). The visual quality of the prediction, on the other hand, seems to be improved by constraining, an example is shown in Figure 17. One potential approach for improvements here could be lat-lon weighted constraining.

# Appendix G: Non-climate data

# Lunar data

Recent work (Delgano-Centeno et al., 2021) on super-resolution for lunar satellite imagery has shown how deep learning can be used to enhance the captured data to help future missions to the moon. To increase the resolution of images from regions like the south pole, where there is no high-resolution data available, a machine learning-ready data set has been created.

![](images/be2953e98fdf01efb9bef302aadc26376d5a41dc44c31371af610bb2770050bf.jpg)  
Figure 13: Metrics for different constraining methods applied to an SR CNN, calculated over 10,000 test samples of the water content data. The mean and confidence interval from 3 runs is shown relative to the Enlarge baseline. The framed box indicates a method that achieves zero violation of the physics, no negative pixels or mass conservation up to numerical precision. A table with more metrics can be found in the appendix

It consists of 220,000 images cropped out of the Narrow-Angle Camera (NAC) imagery from NASA’s Lunar Reconnaissance Orbiter (LRO); for more details see Delgano-Centeno et al. (2021). Here we use a 4x upsampling version of the data set to verify if our constraining methodologies can increase the performance of super-resolution outside of climate science. The average sampling is justified in this case, because the real LR images would be created with summing photon counts in low-light regions.

# Natural images

The standard benchmark data sets for super-resolution deep learning architectures applied to natural images include the OutdoorScenceTRaining (OST), DIV2K, and Flickr2k data sets for training and Set5, Set14, Urban100, and BSD100 for testing, as for example in Wang et al. (2018b). Here, we use a version resized to $5 1 2 \times 5 1 2$ pixels for HR and apply average pooling to downsample them. Our constraints depend on the downsample technique used and can not directly be applied to other downsample techniques such as sub-sampling or bicubic interpolation.

Harder et al.

Table 11: More metrics for different constraining methods applied to an SR CNN, calculated over 10,000 test samples. The best scores are highlighted in bold blue, second best in bold.

<table><tr><td>Data</td><td>FACT.</td><td>MODEL</td><td>COnstraInT</td><td>MEAN BIAS</td><td>PSNR</td><td>SSIM</td><td>CORR</td><td>Neg Mean</td></tr><tr><td>TCW2</td><td>2X</td><td>Enlarge</td><td>NONE</td><td>0.000</td><td>45.36</td><td>98.65</td><td>99.75</td><td>0.000</td></tr><tr><td>TCW2</td><td>2X</td><td>BICUBIC</td><td>NONE</td><td>0.000</td><td>51.46</td><td>99.71</td><td>99.95</td><td>0.000</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>NONE</td><td>-0.003</td><td>53.62</td><td>99.82</td><td>99.97</td><td>0.002</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>SOFT</td><td>-0.002</td><td>52.07</td><td>99.74</td><td>99.94</td><td>0.192</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>AddCL</td><td>0.000</td><td>54.91</td><td>99.85</td><td>99.98</td><td>0.002</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>ScAddCL</td><td>0.000</td><td>55.66</td><td>99.87</td><td>99.98</td><td>0.000</td></tr><tr><td>TCW2</td><td>2X</td><td>CNN</td><td>MULTCL</td><td>0.000</td><td>54.65</td><td>99.84</td><td>99.97</td><td>0.000</td></tr><tr><td>TCW2</td><td>2x</td><td>CNN</td><td>SmCL</td><td>0.000</td><td>54.95</td><td>99.85</td><td>99.98</td><td>0.000</td></tr><tr><td>TCW4</td><td>4x</td><td>Enlarge</td><td>NONE</td><td>0.000</td><td>39.43</td><td>94.91</td><td>98.98</td><td>0.000</td></tr><tr><td>TCW4</td><td>4x</td><td>BICUBIC</td><td>NONE</td><td>0.000</td><td>43.55</td><td>98.29</td><td>99.63</td><td>0.000</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>NONE</td><td>-0.015</td><td>45.26</td><td>98.70</td><td>99.74</td><td>0.001</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>SOFT</td><td>-0.001</td><td>43.55</td><td>98.15</td><td>99.59</td><td>0.546</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>AddCL</td><td>0.000</td><td>46.35</td><td>98.89</td><td>99.80</td><td>0.001</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>ScAddCL</td><td>0.000</td><td>46.42</td><td>98.90</td><td>99.79</td><td>0.000</td></tr><tr><td>TCW4</td><td>4X</td><td>CNN</td><td>MuLtCL</td><td>0.000</td><td>45.98</td><td>98.83</td><td>99.78</td><td>0.000</td></tr><tr><td>TCW4</td><td>4x</td><td>CNN</td><td>SmCL</td><td>0.000</td><td>46.31</td><td>98.88</td><td>99.79</td><td>0.000</td></tr><tr><td>TCW8</td><td>8X</td><td>Enlarge</td><td>NONE</td><td>0.000</td><td>34.84</td><td>89.08</td><td>96.95</td><td>0.000</td></tr><tr><td>TCW8</td><td>8x</td><td>BICUBIC</td><td>NONE</td><td>+0.0001</td><td>37.77</td><td>95.40</td><td>98.50</td><td>0.006</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>NONE</td><td>−0.0148</td><td>38.96</td><td>95.93</td><td>98.82</td><td>0.012</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>SOFT</td><td>-0.0071</td><td>37.32</td><td>94.37</td><td>98.22</td><td>0.656</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>AddCL</td><td>0.000</td><td>39.56</td><td>96.23</td><td>98.96</td><td>0.011</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>ScAddCL</td><td>0.000</td><td>39.58</td><td>96.24</td><td>98.97</td><td>0.000</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>MuLtCL</td><td>0.000</td><td>39.13</td><td>95.99</td><td>98.87</td><td>0.000</td></tr><tr><td>TCW8</td><td>8X</td><td>CNN</td><td>SmCL</td><td>0.000</td><td>39.55</td><td>96.21</td><td>98.96</td><td>0.000</td></tr><tr><td>TCW16</td><td>16x</td><td>Enlarge</td><td>NONE</td><td>0.000</td><td>30.92</td><td>85.20</td><td>92.19</td><td>0.000</td></tr><tr><td>TCW16</td><td>16x</td><td>BICUBIC</td><td>NONE</td><td>+0.0090</td><td>32.91</td><td>91.99</td><td>95.15</td><td>0.063</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>NONE</td><td>-0.0091</td><td>33.83</td><td>92.48</td><td>95.94</td><td>0.006</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>SOFT</td><td>+0.0115</td><td>32.70</td><td>90.45</td><td>94.63</td><td>4.233</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>AddCL</td><td>0.000</td><td>34.14</td><td>92.67</td><td>96.20</td><td>0.581</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>ScAddCL</td><td>0.000</td><td>34.13</td><td>92.67</td><td>96.18</td><td>0.007</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>MuLtCL</td><td>0.000</td><td>33.98</td><td>92.54</td><td>96.07</td><td>0.000</td></tr><tr><td>TCW16</td><td>16x</td><td>CNN</td><td>SmCL</td><td>0.000</td><td>34.13</td><td>92.68</td><td>96.19</td><td>0.000</td></tr></table>

Table 12: Fractional Skill Score (FSS) for different constraining methods and SR CNN applied on the ERA4 water content data, calculated over 10,000 test samples. We look at window sizes 2,4 and 8 and the 95th and 99th percentiles. The best scores are highlighted in bold blue.   

<table><tr><td>Data</td><td>MODEL</td><td>ConstrainT</td><td colspan="3">95PERC.</td><td colspan="3">99PERC.</td></tr><tr><td></td><td></td><td></td><td>2</td><td>4</td><td>8</td><td>2</td><td>4</td><td>8</td></tr><tr><td>TCW4</td><td>Enlarge</td><td>NONE</td><td>0.970</td><td>0.989</td><td>0.997</td><td>0.935</td><td>0.974</td><td>0.991</td></tr><tr><td>TCW4</td><td>BICUBIC</td><td>NONE</td><td>0.971</td><td>0.987</td><td>0.994</td><td>0.935</td><td>0.969</td><td>0.986</td></tr><tr><td>TCW4</td><td>CNN</td><td>NONE</td><td>0.978</td><td>0.992</td><td>0.997</td><td>0.950</td><td>0.979</td><td>0.993</td></tr><tr><td>TCW4</td><td>CNN</td><td>SOFT</td><td>0.971</td><td>0.989</td><td>0.997</td><td>0.935</td><td>0.974</td><td>0.991</td></tr><tr><td>TCW4</td><td>CNN</td><td>ScAddCL</td><td>0.981</td><td>0.993</td><td>0.998</td><td>0.956</td><td>0.983</td><td>0.994</td></tr><tr><td>TCW4</td><td>CNN</td><td>AddCL</td><td>0.981</td><td>0.993</td><td>0.998</td><td>0.956</td><td>0.983</td><td>0.994</td></tr><tr><td>TCW4</td><td>CNN</td><td>MULTCL</td><td>0.979</td><td>0.992</td><td>0.998</td><td>0.951</td><td>0.980</td><td>0.993</td></tr><tr><td>TCW4</td><td>CNN</td><td>SmCL</td><td>0.981</td><td>0.993</td><td>0.998</td><td>0.955</td><td>0.983</td><td>0.994</td></tr></table>

Table 13: The variance among super-pixels for different constraining methods and SR CNN applied on the ERA4 water content data, calculated over 10,000 test samples.   

<table><tr><td>Data</td><td>MODEL</td><td>COnstrAINT</td><td>VAriancE</td></tr><tr><td>TCW4</td><td>Enlarge</td><td>NONE</td><td>0.00</td></tr><tr><td>TCW4</td><td>BICUBIC</td><td>NONE</td><td>0.85</td></tr><tr><td>TCW4</td><td>CNN</td><td>NONE</td><td>1.22</td></tr><tr><td>TCW4</td><td>CNN</td><td>SOFT</td><td>0.96</td></tr><tr><td>TCW4</td><td>CNN</td><td>ScAddCL</td><td>1.33</td></tr><tr><td>TCW4</td><td>CNN</td><td>AddCL</td><td>1.32</td></tr><tr><td>TCW4</td><td>CNN</td><td>MULTCL</td><td>1.24</td></tr><tr><td>TCW4</td><td>CNN</td><td>SmCL</td><td>1.34</td></tr><tr><td>TCW4</td><td>HR</td><td>NONE</td><td>1.65</td></tr></table>

![](images/aace40a2bf85c93a1a3895f40352fb93fe182652f1ec8eb944360ab0e72d7b03.jpg)  
Figure 14: A random sample for the GAN predictions, showing 3 different outputs from the ensemble, constrained and unconstrained.

Table 14: Metrics for different constraining methods applied to the SR CNN, calculated over the test samples of the NorESM data set. The mean is taken over 3 runs. Best scores are highlighted in bold.

<table><tr><td>Data</td><td>MODEL</td><td>ConstraInT</td><td>RMSE</td><td>MAE</td><td>MS-SSIM</td><td>ConsTR. VIOL.</td></tr><tr><td>TAS NorEsM</td><td>Enlarge</td><td>NONE</td><td>2.987</td><td>1.915</td><td>95.96</td><td>0.000</td></tr><tr><td>TAS NorEsM</td><td>BICUBIC</td><td>NONE</td><td>2.910</td><td>1.864</td><td>96.36</td><td>0.073</td></tr><tr><td>TAS NorEsM</td><td>CNN</td><td>NONE</td><td>2.348</td><td>1.559</td><td>96.93</td><td>1.034</td></tr><tr><td>TAS NorEsm</td><td>CNN</td><td>SOFT</td><td>2.928</td><td>1.874</td><td>96.28</td><td>0.041</td></tr><tr><td>TAS NorEsM</td><td>CNN</td><td>AddCL</td><td>2.885</td><td>1.847</td><td>96.45</td><td>0.000</td></tr><tr><td>TAS NorEsM</td><td>CNN</td><td>ScAddCL</td><td>2.884</td><td>1.846</td><td>96.46</td><td>0.000</td></tr><tr><td>TAS NorEsM</td><td>CNN</td><td>MULtCL</td><td>2.888</td><td>1.859</td><td>96.43</td><td>0.000</td></tr><tr><td>TAS NorEsm</td><td>CNN</td><td>SmCL</td><td>2.885</td><td>1.847</td><td>96.45</td><td>0.000</td></tr></table>

![](images/125f1b993e40e7278a3148a87bd94499690c913c7bf9b576bd34374183d453e3.jpg)  
Figure 15: One random test sample and its prediction. Shown here are the two LR input time steps, predictions by both a constrained and unconstrained version of the FlowConvGRU, and the HR sequence as a reference.

Table 15: Metrics for different constraining methods applied to the SR-CNN, calculated over the test samples of the lunar data set. The mean is taken over 3 runs. The best scores are highlighted in bold blue.

<table><tr><td>Data</td><td>MODEL</td><td>ConstrainT</td><td>RMSE</td><td>MAE</td><td>SSIM</td><td>PSNR</td></tr><tr><td>LUnaR</td><td>CNN</td><td>NONE</td><td>0.00217</td><td>0.00146</td><td>90.08</td><td>37.57</td></tr><tr><td>LUNaR</td><td>CNN</td><td>SmCL</td><td>0.00213</td><td>0.00144</td><td>90.40</td><td>37.74</td></tr></table>

![](images/e1d569bd2dac4800ae82675981fabb0ae4911c4796ec4dd88ab0038e19dfeea2.jpg)  
Figure 16: Global water content data (from data set TCW4): We show LR, unconstrained prediction, softmax-constrained prediction, and HR. The models are applied to one random time step of the test data set, seperately to each $3 2 \mathrm { x 3 2 }$ patch and than combined together to create a global visualization.

![](images/1104dd8e5fd02b722afea9633ddf1c30228ddc76779d4837be11fed09eaad6ef.jpg)  
Figure 17: A random sample prediction for the NorESM temperature test data set, we compare an unconstrained CNN and a softmax-constrained CNN here. The constrained prediction looks more similar to the HR ground truth, including more high-frequency features.

![](images/ecb2be304a24c9ca8e78839a8579802eaf4880b8f721c60815430b2cb2db6f5f.jpg)  
Figure 18: A sample from the NorESM temperature training data set. We compare the low-resolution simulation to the downsampled high-resolution counterpart. It can be observed that the LR and the downsampled HR are significantly different.

![](images/1539bd51d503f21794512f36dd989f9c63cc186caf6fba0e131956c1999649ab.jpg)  
Figure 19: A random sample prediction from the lunar data set is shown. We compare the unconstrained with the constrained prediction.

Table 16: Metrics of the SR-GAN with and without SmCL calculated over the test data sets Set5, Set14, Urban100, BSD100. The better scores are highlighted in bold blue.   

<table><tr><td>Data</td><td>MODEL</td><td>COnstraInT</td><td>RMSE</td><td>MAE</td><td>SSIM</td><td>PSNR</td></tr><tr><td>SET5</td><td>SR-GAN</td><td>NONE</td><td>8.57</td><td>4.80</td><td>92.48</td><td>29.47</td></tr><tr><td>SeT5</td><td>SR-GAN</td><td>SmCL</td><td>6.61</td><td>4.01</td><td>93.95</td><td>31.73</td></tr><tr><td>SET14</td><td>SR-GAN</td><td>NONE</td><td>15.75</td><td>8.82</td><td>86.06</td><td>24.28</td></tr><tr><td>SET14</td><td>SR-GAN</td><td>SmCL</td><td>14.07</td><td>8.12</td><td>87.37</td><td>25.16</td></tr><tr><td>UrBan100</td><td>SR-GAN</td><td>NONE</td><td>25.00</td><td>14.57</td><td>81.40</td><td>20.17</td></tr><tr><td>UrBan100</td><td>SR-GAN</td><td>SmCL</td><td>23.25</td><td>13.60</td><td>83.19</td><td>20.80</td></tr><tr><td>BSD100</td><td>SR-GAN</td><td>NONE</td><td>14.38</td><td>8.28</td><td>85.95</td><td>24.97</td></tr><tr><td>BSD100</td><td>SR-GAN</td><td>SmCL</td><td>13.52</td><td>7.82</td><td>87.09</td><td>25.50</td></tr></table>

![](images/32c1279e5e3627cbd21d22c4efe462c7085a9c71e493665d57acc5593f420cd7.jpg)  
Figure 20: Two random images from both the BSD100 and the Urban100 data sets. The first row shows the unconstrained prediction, the second row the constrained prediction using softmax constraining.

# References

G. A. R. Auger, C. D. Watson, and H. R. Kolar. The influence of weather forecast resolution on the circulation of lake george, ny. Water Resources Research, 57(10):e2020WR029552, 2021. doi: https://doi.org/10.1029/2020WR029552. URL https://agupubs.onlinelibrary. wiley.com/doi/abs/10.1029/2020WR029552. e2020WR029552 2020WR029552.   
J. Baño Medina, R. Manzanas, and J. M. Gutiérrez. Configuration and intercomparison of deep learning neural models for statistical downscaling. Geoscientific Model Development, 13(4):2109–2124, 2020. doi: 10.5194/gmd-13-2109-2020. URL https://gmd.copernicus. org/articles/13/2109/2020/.   
T. Beucler, S. Rasp, M. Pritchard, and P. Gentine. Achieving conservation of energy in neural network emulators for climate modeling, 2019. URL https://arxiv.org/abs/ 1906.06622.   
T. Beucler, M. Pritchard, S. Rasp, J. Ott, P. Baldi, and P. Gentine. Enforcing analytic constraints in neural networks emulating physical systems. Phys. Rev. Lett., 126:098302, Mar 2021. doi: 10.1103/PhysRevLett.126.098302. URL https://link.aps.org/doi/10. 1103/PhysRevLett.126.098302.   
C. Chaudhuri and C. Robertson. Cligan: A structurally sensitive convolutional neural network model for statistical downscaling of precipitation from multi-model ensembles. Water, 2020.   
J. Delgano-Centeno, P. Harder, B. Moseley, V. Bickel, S. Ganju, F. Kalaitzis, and M. Olivares-Mendez. Single image super-resolution with uncertainty estimation for lunar satellite images. NeruIPS Workshop ML for Physical Sciences, 2021.   
C. Dong, C. C. Loy, K. He, and X. Tang. Image super-resolution using deep convolutional networks. IEEE Transactions on Pattern Analysis and Machine Intelligence, 38(2):295–307, 2016. doi: 10.1109/TPAMI.2015.2439281.   
P. Donti, D. Rolnick, and J. Z. Kolter. Dc3: A learning method for optimization with hard constraints. In International Conference on Learning Representations, 2021.   
A. Geiss and J. C. Hardin. Strictly enforcing invertibility and conservation in cnn-based super resolution for scientific datasets. Artificial Intelligence for the Earth Systems, 2(1): e210012, 2023. doi: https://doi.org/10.1175/AIES-D-21-0012.1. URL https://journals. ametsoc.org/view/journals/aies/2/1/AIES-D-21-0012.1.xml.   
A. Geiss, S. Silva, and J. Hardin. Downscaling atmospheric chemistry simulations with physically consistent deep learning. Geoscientific Model Development Discussions, 2022: 1–26, 2022. doi: 10.5194/gmd-2022-76. URL https://gmd.copernicus.org/preprints/ gmd-2022-76/.   
B. Groenke, L. Madaus, and C. Monteleoni. Climalign: Unsupervised statistical downscaling of climate variables via normalizing flows. In Proceedings of the 10th International Conference on Climate Informatics, CI2020, page 60–66, New York, NY, USA, 2020. Association for Computing Machinery. ISBN 9781450388481. doi: 10.1145/3429309.3429318. URL https://doi.org/10.1145/3429309.3429318.   
W. J. Gutowski, P. A. Ullrich, A. Hall, L. R. Leung, T. A. O’Brien, C. M. Patricola, R. W. Arritt, M. S. Bukovsky, K. V. Calvin, Z. Feng, A. D. Jones, G. J. Kooperman, E. Monier, M. S. Pritchard, S. C. Pryor, Y. Qian, A. M. Rhoades, A. F. Roberts, K. Sakaguchi, N. Urban, and C. Zarzycki. The ongoing need for high-resolution regional climate models: Process understanding and stakeholder information. Bulletin of the American Meteorological Society, 101(5):E664 – E683, 2020. doi: 10.1175/BAMS-D-19-0113.1. URL https: //journals.ametsoc.org/view/journals/bams/101/5/bams-d-19-0113.1.xml.   
P. Harder, D. Watson-Parris, D. Strassel, N. Gauger, P. Stier, and J. Keuper. Physics-informed learning of aerosol microphysics. arXiv preprint arXiv:2109.10593, 2021.   
P. Harder, D. Watson-Parris, P. Stier, D. Strassel, N. R. Gauger, and J. Keuper. Physicsinformed learning of aerosol microphysics, 2022. URL https://arxiv.org/abs/2207. 11786.   
N. Harilal, M. Singh, and U. Bhatia. Augmented convolutional lstms for generation of high-resolution climate change projections. IEEE Access, 9:25208–25218, 2021. doi: 10.1109/ACCESS.2021.3057500.   
H. Hersbach, B. Bell, P. Berrisford, S. Hirahara, A. Horányi, J. Muñoz-Sabater, J. Nicolas, C. Peubey, R. Radu, D. Schepers, A. Simmons, C. Soci, S. Abdalla, X. Abellan, G. Balsamo, P. Bechtold, G. Biavati, J. Bidlot, M. Bonavita, G. De Chiara, P. Dahlgren, D. Dee, M. Diamantakis, R. Dragani, J. Flemming, R. Forbes, M. Fuentes, A. Geer, L. Haimberger, S. Healy, R. J. Hogan, E. Hólm, M. Janisková, S. Keeley, P. Laloyaux, P. Lopez, C. Lupu, G. Radnoti, P. de Rosnay, I. Rozum, F. Vamborg, S. Villaume, and J.-N. Thépaut. The era5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730):1999– 2049, 2020. doi: https://doi.org/10.1002/qj.3803. URL https://rmets.onlinelibrary. wiley.com/doi/abs/10.1002/qj.3803.   
P. Hess, M. Drüke, S. Petri, F. M. Strnad, and N. Boers. Physically constrained generative adversarial networks for improving precipitation fields from earth system models. Nature Machine Intelligence, 4, 2022.   
C. M. Jiang, S. Esmaeilzadeh, K. Azizzadenesheli, K. Kashinath, M. Mustafa, H. A. Tchelepi, P. Marcus, Prabhat, and A. Anandkumar. Meshfreeflownet: A physics-constrained deep continuous space-time super-resolution framework. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC ’20. IEEE Press, 2020. ISBN 9781728199986.   
R. Kurinchi-Vendhan, B. Lütjens, R. Gupta, L. Werner, and D. Newman. Wisosuper: Benchmarking super-resolution methods on wind and solar data, 2021. URL https: //arxiv.org/abs/2109.08770.   
C. Ledig, L. Theis, F. Huszar, J. Caballero, A. Cunningham, A. Acosta, A. Aitken, A. Tejani, J. Totz, Z. Wang, and W. Shi. Photo-realistic single image super-resolution using a generative adversarial network, 2016. URL https://arxiv.org/abs/1609.04802.   
C. Ledig, L. Theis, F. Huszár, J. Caballero, A. Cunningham, A. Acosta, A. Aitken, A. Tejani, J. Totz, Z. Wang, et al. Photo-realistic single image super-resolution using a generative adversarial network. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 4681–4690, 2017.   
J. Leinonen, D. Nerini, and A. Berne. Stochastic super-resolution for downscaling timeevolving atmospheric fields with a generative adversarial network. IEEE Transactions on Geoscience and Remote Sensing, 59(9):7211–7223, 2021. doi: 10.1109/TGRS.2020.3032790.   
B. Lim, S. Son, H. Kim, S. Nah, and K. M. Lee. Enhanced deep residual networks for single image super-resolution. In 2017 IEEE Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), pages 1132–1140, 2017. doi: 10.1109/CVPRW.2017.151.   
Z. Liu, R. A. Yeh, X. Tang, Y. Liu, and A. Agarwala. Video frame synthesis using deep voxel flow. In 2017 IEEE International Conference on Computer Vision (ICCV), pages 4473–4481, 2017. doi: 10.1109/ICCV.2017.478.   
A. Lugmayr, M. Danelljan, L. Van Gool, and R. Timofte. Srflow: Learning the superresolution space with normalizing flow. In ECCV, 2020.   
D. Maraun and M. Widmann. Statistical Downscaling and Bias Correction for Climate Research. Cambridge University Press, 2018. doi: 10.1017/9781107588783.   
M. Mirza and S. Osindero. Conditional generative adversarial nets, 2014. URL https: //arxiv.org/abs/1411.1784.   
J. Ott, M. Pritchard, N. Best, E. Linstead, M. Curcic, and P. Baldi. A fortran-keras deep learning bridge for scientific computing. arXiv preprint arXiv:2004.10652, 2020.   
A. Quiquet, D. M. Roche, C. Dumas, and D. Paillard. Online dynamical downscaling of temperature and precipitation within the iloveclim model (version 1.1). Geoscientific Model Development, 11(1):453–466, 2018. doi: 10.5194/gmd-11-453-2018. URL https: //gmd.copernicus.org/articles/11/453/2018/.   
M. Reichstein, G. Camps-Valls, B. Stevens, M. Jung, J. Denzler, N. Carvalhais, and Prabhat. Deep learning and process understanding for data-driven earth system science. Nature, 2 (1), 2019. doi: https://doi.org/10.1038/s41586-019-0912-1.   
Ø. Seland, M. Bentsen, D. Olivié, T. Toniazzo, A. Gjermundsen, L. S. Graff, J. B. Debernard, A. K. Gupta, Y.-C. He, A. Kirkevåg, J. Schwinger, J. Tjiputra, K. S. Aas, I. Bethke, Y. Fan, J. Griesfeller, A. Grini, C. Guo, M. Ilicak, I. H. H. Karset, O. Landgren, J. Liakka, K. O. Moseid, A. Nummelin, C. Spensberger, H. Tang, Z. Zhang, C. Heinze, T. Iversen, and M. Schulz. Overview of the norwegian earth system model (noresm2) and key climate response of cmip6 deck, historical, and scenario simulations. Geoscientific Model Development, 13(12):6165–6200, 2020. doi: 10.5194/gmd-13-6165-2020. URL https: //gmd.copernicus.org/articles/13/6165/2020/.

Harder et al.

A. Serifi, T. Günther, and N. Ban. Spatio-temporal downscaling of climate data using convolutional and error-predicting neural networks. Frontiers in Climate, 3, 2021. ISSN 2624- 9553. doi: 10.3389/fclim.2021.656479. URL https://www.frontiersin.org/articles/ 10.3389/fclim.2021.656479.   
K. Stengel, A. Glaws, D. Hettinger, and R. N. King. Adversarial super-resolution of climatological wind and solar data. Proceedings of the National Academy of Sciences, 117 (29):16805–16815, 2020. doi: 10.1073/pnas.1918964117. URL https://www.pnas.org/ doi/abs/10.1073/pnas.1918964117.   
T. Vandal, E. Kodra, S. Ganguly, A. Michaelis, R. Nemani, and A. R. Ganguly. Deepsd: Generating high resolution climate change projections through single image superresolution. KDD ’17, page 1663–1672, New York, NY, USA, 2017. Association for Computing Machinery. ISBN 9781450348874. doi: 10.1145/3097983.3098004. URL https://doi.org/10.1145/3097983.3098004.   
J. Wang, Z. Liu, I. Foster, W. Chang, R. Kettimuthu, and V. R. Kotamarthi. Fast and accurate learned multiresolution dynamical downscaling for precipitation. Geoscientific Model Development, 14(10):6355–6372, 2021. doi: 10.5194/gmd-14-6355-2021. URL https://gmd.copernicus.org/articles/14/6355/2021/.   
X. Wang, K. Yu, S. Wu, J. Gu, Y. Liu, C. Dong, C. C. Loy, Y. Qiao, and X. Tang. Esrgan: Enhanced super-resolution generative adversarial networks, 2018a. URL https: //arxiv.org/abs/1809.00219.   
X. Wang, K. Yu, S. Wu, J. Gu, Y. Liu, C. Dong, Y. Qiao, and C. C. Loy. Esrgan: Enhanced super-resolution generative adversarial networks. In The European Conference on Computer Vision Workshops (ECCVW), September 2018b.   
C. D. Watson, C. Wang, T. Lynar, and K. Weldemariam. Investigating two super-resolution methods for downscaling precipitation: ESRGAN and CAR, 2020. URL https://arxiv. org/abs/2012.01233.   
F. Yang, H. Yang, J. Fu, H. Lu, and B. Guo. Learning texture transformer network for image super-resolution. In 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 5790–5799, 2020. doi: 10.1109/CVPR42600.2020.00583.   
L. Zanna and T. Bolton. Data-driven equation discovery of ocean mesoscale closures. Geophysical Research Letters, 47(17):e2020GL088376, 2020. doi: https://doi.org/10.1029/ 2020GL088376. URL https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/ 2020GL088376. e2020GL088376 10.1029/2020GL088376.   
L. Zanna and T. Bolton. Deep Learning of Unresolved Turbulent Ocean Processes in Climate Models, chapter 20, pages 298–306. John Wiley & Sons, Ltd, 2021. ISBN 9781119646181. doi: https://doi.org/10.1002/9781119646181.ch20. URL https://onlinelibrary.wiley. com/doi/abs/10.1002/9781119646181.ch20.