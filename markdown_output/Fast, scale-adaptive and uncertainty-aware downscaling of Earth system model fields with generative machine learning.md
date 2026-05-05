# Fast, scale-adaptive and uncertainty-aware downscaling of Earth system model fields with generative machine learning

# Check for updates

Philipp Hess  1,2 , Michael Aich1,2, Baoxiang Pan3,5 & Niklas Boers  1,2,4

Accurate and high-resolution Earth system model (ESM) simulations are essential to assess the ecological and socioeconomic impacts of anthropogenic climate change, but are computationally too expensive to be run at sufciently high spatial resolution. Recent machine learning approaches have shown promising results in downscaling ESM simulations, outperforming state-of-the-art statistical approaches. However, existing methods require computationally costly retraining for each ESM and extrapolate poorly to climates unseen during training. We address these shortcomings by learning a consistency model that efciently and accurately downscales arbitrary ESM simulations without retraining in a zero-shot manner. Our approach yields probabilistic downscaled felds at a resolution only limited by the observational reference data. We show that the consistency model outperforms state-of-the-art difusion models at a fraction of the computational cost and maintains high controllability on the downscaling task. Further, our method generalizes to climate states unseen during training without explicitly formulated physical constraints.

Accurate and high-resolution climate simulations are of crucial importance in projecting the climatic, hydrological, ecological and socioeconomic impacts of anthropogenic climate change. Precipitation is one of the most important climate variables, with particularly large impacts, for example, on vegetation and crop yields, infrastructure or the economy1 . However, it is also the variable that is arguably the most difficult to model and predict, especially extreme precipitation events, resulting from a complex interaction of processes over a large range of spatial and temporal scales that cannot be fully resolved.

Numerical Earth system models (ESMs) are our main tool to project the future evolution of precipitation and its extremes. However, they exhibit biases and have much coarser spatial resolution, on the order of 10–100 km, than that needed for the reliable assessments of impacts of climate change2 . Therefore, ESM projections have to be downscaled to higher resolution, for which several machine-learning-based approaches have recently been proposed. Due to the chaotic nature of geophysical fluid dynamics, the trajectory of climate simulations will not match historical observations, requiring approaches suitable for unpaired samples to learn such tasks. Recently, methods from generative deep learning have shown promising results in downscaling or correcting spatial patterns of ESM simulations. Normalizing flows (NFs)3 and generative adversarial networks (GANs)4 can perform these tasks efficiently in a single step5–10. However, NFs often exhibit lower quality, for example, less sharp and less detailed generated images, whereas GANs can suffer from training instabilities and problems such as mode collapse11. Moreover, these approaches require computationally expensive retraining of the neural networks for each specific ESM simulation to be processed. This makes downscaling large ESM ensembles, as needed in impact assessments, prohibitively costly and time-consuming.

![](images/a5b96e27fc48a7122314ef6308b91267eab6beb39886459889b178a5cedca703.jpg)  
(i) Unconditional training on target dataset   
Fig. 1 | Sketch of CM for downscaling ESM fields. Unconditional training of score-based diffusion and CMs that learn to reverse a forward diffusion process (i). Although the SDE of the diffusion model requires an iterative integration over many steps, the CM only takes a single step to generate a global precipitation field from noise. The unconditionally trained CM is used to downscale (upsample)   
a low-resolution ESM precipitation field to a four times higher resolution (ii). By adding noise of a chosen variance to the ESM field, the spatial scale to be preserved in the ESM can be controlled: a small noise variance implies a close pairing to the original ESM field with only small changes; a larger variance will result in changes at larger spatial scales and in weaker pairing to the ESM field.

Diffusion-based generative models have demonstrated superior performance over NFs and GANs on classical image generation tasks12,13. Crucially, iteratively solving the reversed diffusion equation allows for strong control over the image sampling process.

This enables foundation models for computer vision and image processing, which are only trained to generate target dataset samples from noise and which can later be repurposed for different downstream tasks, for example, inpainting, classification, colourization or generating realistic images based on a given ‘stroke sketch’ guide as with SDEdit14–16.

So far, such diffusion-model-based approaches have only been applied to downscale idealized fluid dynamics17,18 in Earth system science-related tasks. Both studies use stochastic differential equation (SDE)-based diffusion models and achieve remarkable performance. The iterative integration of the SDE, however, implies that the generative network needs to be evaluated up to 1,000 times to downscale a single simulated field. This makes such methods unsuitable for processing large simulation datasets, for example, at high temporal resolution or over long periods, as would be needed in the context of climate change projections and impact assessments.

Much effort has been taken to improve the sampling speed of diffusion models. Using ordinary differential equations instead of SDEs can reduce the number of integration steps to around 10–50 (refs. 19,20). Distillation techniques can also be applied to improve the sampling speed to a single step21,22. However, they require additional training costs and hyperparameter choices. In general, a trade-off between the number of generative steps and the resulting image quality scores has been found13,20. Recently, consistency models (CMs) have been proposed that can be directly trained as single-step generative models without sacrifices in the controllability of sampling23. CMs have been shown to outperform distilled single-step diffusion models on common image benchmarks23.

In this work, we tackle the shortcomings of standard diffusion models by using CMs23 to downscale global precipitation simulations from three different ESMs in a single step (Fig. 1). In summary, we aim to establish a generative model for downscaling ESM fields that fulfils the following conditions:

• The CM model is trained on the target dataset only, without conditioning on the ESM. This makes the method applicable to any ESM without requiring computationally expensive retraining. The training minimizes a regression loss that is more stable than the adversarial training in previous methods6,7,9,10. The generative downscaling is controllable at the inference stage after training, allowing the choice of a characteristic spatial scale up to which unbiased spatial patterns are preserved in the ESM. The model only requires a single network evaluation instead of the many iterative evaluations in difusion-model-based downscaling approaches17,18. The model allows to generate a large number of downscaled realizations for a single ESM feld (that is, a one-to-many mapping), enabling probabilistic downscaling and a quantifcation of the sampling spread.   
The method does not require specifcally formulated physical constraints24 to preserve trends9 .

Table 1 | Summary statistics comparing our CM approach and the SDE bridge as a benchmark   

<table><tr><td>Model</td><td>Correlation (pooled)</td><td>Correlation (low pass)</td><td>Mean error</td><td>%</td><td>95th percentile error</td><td>%</td><td>Sample time (s)</td></tr><tr><td>SDE</td><td>0.918</td><td>0.916</td><td>0.214</td><td>72.51</td><td>1.106</td><td>68.15</td><td>39.4</td></tr><tr><td>CM</td><td>0.954</td><td>0.941</td><td>0.217</td><td>72.08</td><td>1.080</td><td>68.92</td><td>0.1</td></tr></table>

Correlations are computed on the native POEM grid $( r { = } 3 ^ { \circ } \times 3 . 7 5 ^ { \circ }$ ; second column) by applying a $4 \times 4$ average pooling to the downscaled fields and on the downscaled grid (third column) by applying a low-pass filter to the high-resolution downscaled fields with a cut-off frequency that is consistent with the chosen spatial scale in POEM to be preserved. The global long-term mean absolute error with respect to ERA5 (fourth column) and the respective error reduction compared with the POEM ESM bias (fifth column). The global absolute error in the 95th precipitation percentile (sixth column) and the error reduction with respect to the POEM ESM bias (seventh column). An estimation of the mean sampling time is also reported (eighth column). The best performance is given in bold font.

# Results

We evaluate our CM-based downscaling method against an SDE bridge17 over the test-set data. We investigate the performance of downscaling, the ability to correct distributional biases in the ESM, the sample spread given a chosen spatial scale and the preservation of trends in future climate scenarios.

# Downscaling spatial fields

For a qualitative comparison, we show single precipitation fields in Fig. 2. Both generative downscaling methods, based on the SDE bridge (Fig. 2e) and CM (Fig. 2g), can produce high-resolution precipitation fields that are visually indistinguishable from the unpaired ERA5 field (Fig. 2a). A similar performance can be seen when downscaling simulations from the state-of-the-art GFDL-ESM4 and the more lightweight SpeedyWeather.jl general circulation model, as well as when applying our method to initially upscaled ERA5 data as a proof of concept (Supplementary Figs. 3 and 6).

When upscaled back to the native ESM resolution using a $4 \times 4$ -kernel average pooling, an accurate representation of the low-resolution ESM simulation field is apparent. As indicated in Fig. 2f,h, for the case of the Potsdam Earth Model (POEM) model, a high Pearson correlation of 0.89 and 0.95 for the SDE and CM methods, respectively, is maintained between upscaled corrected and native fields. We provide correlation statistics for the entire test set in Table 1. Besides the average pooled fields, we also compare the downscaled and linearly interpolated POEM simulation on the high-resolution grid by applying a low-pass filter with a cut-off frequency set to $k ^ { * } = 0 . 0 6 6 7$ on the downscaled fields before computing the correlation. In this way, we test the preservation of the large-scale patterns in the ESM. More specifically, we measure how similar the downscaled fields are to the original coarse fields when upscaling them back to the same resolution. The SDE bridge achieves a mean correlation of 0.918 and 0.916 for the average pooled and low-pass-filtered fields, respectively. Our CM-based method achieves even higher correlation values of 0.954 and 0.941 for the corresponding measures. The CM-based downscaling also shows higher correlations when downscaling ERA5 (Supplementary Table 2).

We estimate the average time it takes to produce a single sample with the SDE and CM methods on an NVIDIA V100 32 GB graphics processing unit. The average is taken over 100 samples. We set the number of SDE integration steps to 500 (ref. 17), which is lower than the typical 1,000–2,000 steps1 ,13. The SDE takes an average of 39.4 s, whereas the CM samples are much more efficient, taking only 0.1 s, scaling linearly with the number of samples.

We analyse the downscaling performance of the CM and SDE bridge approaches quantitatively using power spectral densities (PSDs)10,25. The interpolated ESM fields under-represent variability at small spatial scales, because these are not present in the low-resolution simulation. This implies an underestimation of spatial intermittency, that is, overly smooth precipitation patterns, which is highly problematic for impact assessment. The generative downscaling methods based on SDEs and CM perform very well in increasing spatial resolution and greatly improve the spatial intermittency at smaller spatial scales (Fig. 3a). The PSD improvements are found to be consistent when

applying the CM downscaling to the GFDL-ESM4 and SpeedyWeather.   
jl simulations (Supplementary Fig. 4).

We also investigate the change in PSDs as a function of the noise variance schedule time t (Fig. 3b), which is directly related to the spatial scale up to which patterns are corrected (Methods). For minimal noise, that is, $t ^ { * } = t _ { \operatorname* { m i n } } ,$ , the CM model reproduces the PSD of the ESM, as expected from equation (5) because there are no changes made to the ESM field. For maximal variance with $t ^ { * } = t _ { \operatorname* { m a x } } ,$ the PSD closely matches the ERA5 reanalysis ground truth. For any $t _ { \mathrm { m i n } } < t ^ { * } < t _ { \mathrm { m a x } } ,$ we find a trade-off between the two extreme cases that match the PSD above and below the intersection (Fig. 3a, dotted grey line) to a certain degree, depending on the spatial scale preserved in the ESM.

To test the temporal consistency of the downscaled fields, we report temporal autocorrelation values computed for each grid cell as global averages (Supplementary Fig. 8). We find that the generative and stochastic SDE and CM methods result in a more accurate temporal correlation than the deterministic approach of quantile mapping and bilinear interpolation.

# Bias correction

We compare the ability to correct biases in the ESM with histograms of relative frequency and latitude profiles of mean precipitation to investigate the reduction in known biases such as double-Intertropical Convergence Zone $( \mathrm { I T C Z } ) ^ { 2 6 }$ , following the evaluation methodology discussed elsewhere9,10.

When applied to the ESM simulations without preprocessing via quantile delta mapping $( \mathrm { Q D M } ) ^ { 2 7 }$ , the ability of the CM to correct biases naturally depends on the chosen spatial consistency scale (Supplementary Fig. 9). Selecting the smallest scale reproduces the ESM without any changes, thereby inheriting its biases. Choosing the largest possible scales generates samples with statistics very close to the target dataset. However, the fields become increasingly unpaired to the ESM at such high noise levels (Fig. 1). A scale between these two extremes will correct for biases to a varying degree, depending on the chosen correction scale.

In terms of relative frequency histograms, the ESM simulations (without QDM preprocessing) exhibit a very strong under-representation of the right tail of the distribution, that is, of the extremes (Fig. 4a,b). This misrepresentation of extremes is a key problem with existing state-of-the-art ESMs and makes future projections of extreme events and their impacts, as well as related detection and attribution of extremes, highly uncertain.

Applying QDM to POEM strongly improves the frequency distributions as expected. Downscaling the ESM with the SDE further improves the global histograms by an order magnitude, particularly for the extremes. Our CM-based method shows the overall largest bias reduction in the global histograms (Fig. 4b). When applied to the different ESMs and the upscaled ERA5 data, our method shows a consistent bias correction skill (Supplementary Fig. 5).

We further compute the error in the 95th percentile of the local precipitation histogram for each grid cell and aggregate the absolute value globally (Table 1). The SDE method shows an error of $1 . 1 0 6 \mathsf { m m } \mathsf { d a y } ^ { - 1 }$ , reducing the error of the POEM ESM by $6 8 . 1 5 \%$ . The CM method performs slightly better with an error of $1 . 0 8 \mathrm { m m } \mathrm { d a y ^ { - 1 } }$ and a respective

![](images/6d853710e90c5c3dacae9e14fca31655ffc0d069c9f71e3f2ffe33ad8a3fcdbf.jpg)  
Fig. 2 | Qualitative comparison of single-day precipitation fields. a, Daily precipitation from the ERA5 target dataset was used for training the generative models. b, Same data as a, but at four times lower resolution for comparisons. c,d, Precipitation field from a historical run of the POEM ESM interpolated to the target resolution (c) and on its native resolution of $3 ^ { \circ } \times 3 . 7 5 ^ { \circ }$ (d). The POEM fields are unpaired with the ERA5 field from the same date or any other ERA5 field. e,

The downscaled field from POEM (d) using the SDE bridge method $( \pmb { \mathrm { d } } \div \pmb { \mathrm { e } } )$ . f, An upscaled (average pooled) representation of e for comparison with the original POEM field is shown in d and the Pearson correlation between the two. g,h, Downscaling POEM with the CM-based method $( \mathbf { d } \div \mathbf { g } )$ , and the respective pooled field (h). Note that the CM downscaling yields a higher correlation and, hence, better consistency of the large-scale features than the SDE method.

error reduction of $6 8 . 9 2 \%$ of the ESM. When downscaling the initially upsampled ERA5 data, the CM again shows better performance, with an error of $0 . 7 2 5 \mathrm { m m }$ day–1 compared with the SDE with an error of $0 . 8 6 8 \mathrm { m m } \mathrm { d a y } ^ { - 1 }$ (Supplementary Table 2).

POEM exhibits a strong double-ITCZ bias that is common among state-of-the-art $\mathsf { E S M s } ^ { 2 6 }$ (Fig. 4c). As expected, QDM can remove most of the biases, though slightly underestimating the peak north of the equator in the ITCZ. The downscaling methods based on the SDE bridge and CM show a similar absolute error for these latitude profiles as when only applying QDM alone (Fig. 4d).

![](images/ea0bb6a185f22bf1d28cc00ade5c3c615ee506c284e005fd50a85b25d326470a.jpg)  
Fig. 3 | Mean spatial PSDs of global precipitation fields. a, Comparison of the PSDs for the target ERA5 reanalysis data (black), the POEM simulations interpolated to the same high-resolution grid (orange), the SDE bridge (cyan) and the CM downscaling (magenta). The vertical dashed lines mark the spatial scale at which the PSDs of POEM and ERA5 intersect and are, thus, a natural choice for the wavenumber $k ^ { * }$ up to which to correct, which, in turn, determines t\*—the noising strength in the diffusion models (equation (11)). b, CM downscaling (dashed lines) applied to be consistent with different spatial scales as a function of noising strength t over the entire range $[ t _ { \operatorname* { m i n } } , t _ { \operatorname* { m a x } } ]$ . Noising small scales implies nearly reproducing the POEM simulations, whereas noising larger scales corresponds to a weaker pairing to the ESM (Fig. 1).

We report the absolute value of the grid-cell-wise error in the long-term mean, again averaged globally, for both downscaling methods (Table 1). The SDE downscaling results in an error of $\mathbf { 0 . 2 1 4 m m d a y ^ { - 1 } }$ , reducing the error in POEM by $7 2 . 5 1 \%$ , and performing slightly better than our CM method, which exhibits an error of $0 . 2 1 7 \mathrm { m m }$ day–1 and a respective error reduction of $7 2 . 0 8 \%$ when applied to POEM. Evaluated on the ERA5 data, we find that the CM method performs slightly better than the SDE in terms of mean absolute error and RMSE (Supplementary Table 2).

# Quantifying the sampling spread

Our generative CM-based downscaling is stochastic, with a one-to-many mapping of a single ESM field to many possible downscaled realizations. It, thus, naturally yields a probabilistic downscaling, suitable to estimate the associated uncertainties. By selecting a given spatial scale in the ESM to be preserved by the downscaling method, one automatically chooses a related degree of freedom to generate patterns on smaller scales. Given that our CM method is very efficient at inference, we can generate a large ensemble of high-resolution fields that are consistent with the low-resolution ESM input, and compute statistics such as the sampling spread, which can be interpreted as a measure of the inherent uncertainty of the downscaling task.

We compute an ensemble of $1 0 ^ { 3 }$ downscaled fields from a single ESM precipitation field (Fig. 5a) and evaluate the mean and standard deviation (Fig. 5d,e). The ensemble mean shows close similarity to the ESM simulation interpolated to the same high-resolution grid. The sample spread shows patterns similar to the mean, although with a smaller magnitude.

We evaluate an ensemble of 100 downscaled realizations of coarse ERA5 fields using the continuous ranked probability score (CRPS)28, for three different noise scales, corresponding to $t = t _ { \operatorname* { m i n } } , t = t ^ { * }$ and $t = t _ { \operatorname* { m a x } }$ (Supplementary Fig. 7). Further, the CRPS is evaluated as a skill score (continuous ranked probability skill score) relative to the baseline ensemble of 100 random high-resolution ERA5 fields. We find that the noise strength enables the calibration of ensemble spread, which is sharp for small noise scales and increasingly broad for larger noise scales. The intermediate noise scale $\left( t = t ^ { \ast } \right)$ shows the lowest CRPS, and maximum noise leads to a similar continuous ranked probability skill score to the baseline climatology of drawing random fields. For definitions of the CRPS and continuous ranked probability skill score, see Supplementary Section 8.

# Future projections

The efficient nature of our CM approach enables the downscaling of long climate simulations over a century, such as that prescribed with the SPP5-8.5 high-emission scenario from the Coupled Model Intercomparison Project Phase 6. We find that the downscaling accurately preserves the global precipitation content of the ESM and preserves the nonlinear trends, as expected from the Clausius– Clapeyron relation29 (Fig. 5f). The network, thus, generalizes to the out-of-sample predictions of increasing global mean precipitation without the need for hard-coding auxiliary physical constraints in the network, as done in other work9,24,30. However, our method can, in principle, be extended to such constraints to exactly preserve trends. We note that the ability to preserve trends is expected to be related to the noise variance used for conditioning the downscaling, as maximum noise corresponds to sampling from the learned historical ERA5 distribution, and the absence of noise does not alter the ESM simulation in any way.

# Discussion

We introduced a generative machine learning approach for the efficient, scale-adaptive and probabilistic downscaling of ESM precipitation fields. Our approach is based on CMs, a recently developed method that learns a self-consistent approximation of a reversed diffusion process. The CM can generate highly realistic global precipitation fields learned from the ERA5 reanalysis, which is used as the ground truth, in a single step. Our framework corrects the representation of extreme events as well as spatial ESM patterns especially at small spatial scales, which are both crucial for impact assessments. Moreover, spatial biases are also corrected efficiently.

For the specific task considered here, the CM method is up to three orders of magnitude faster than current diffusion models based on SDEs12,13,17, which need to iteratively solve a differential equation. Crucially, the CM maintains a high degree of controllability to guide the sampling in such a way that unbiased spatial patterns larger than a chosen spatial scale in ESMs are preserved.

Similar to the SDE-based method17 that apply to idealized fluid dynamics, our CM-based model only needs to be trained once on a given high-resolution observational target dataset. Because we do not condition on the ESM input during training, our method can be applied to any ESM without the need for retraining. Combined with the efficient sampling of CMs, our approach is computationally fast, particularly when processing large ensembles of ESMs, without noticeable trade-offs in accuracy.

![](images/f1ce411a10fe64bffab186a45666241436d144448811f9441b8410272b56e1ca.jpg)  
Fig. 4 | Comparison of global histograms and longitudinal mean precipitation. a, Global histograms of relative precipitation frequency for the ERA5 reanalysis data (black), POEM simulations without applying QDM preprocessing (grey), POEM simulations with QDM (orange), the SDE bridge (cyan) and the CM (magenta). b, Absolute errors of the histograms in a with respect to the ERA5   
ground truth. c, Precipitation averaged over time and longitudes for the same data as in a. d, Absolute errors of the latitude profile in c. Both SDE and CM downscaling methods are able to further improve on the QDM preprocessing in terms of bias correction, most particularly for extreme precipitation.

Our CM-based approach can create highly realistic fields that maintain high correlation levels with the ESMs at the spatial scales chosen to be preserved. We find slightly better and at least competitive results when compared with the much more computationally expensive SDE-based method. The efficient single-step generation of ESM fields will be particularly relevant for processing large datasets, for example, large ensembles as needed for uncertainty quantification, for simulations with a high temporal resolution, or long-term studies such as those in paleoclimate simulations. The ability to calibrate the ensemble sharpness and spread using different noise scales could be useful for weather prediction tasks, too. When applying our method to weather predictions, changes in the training data and splits might be of advantage to avoid distributional shifts due to the availability of satellite data. Improving the efficiency of current deep learning models is also important from an energy consumption perspective; in this regard, our method provides a valuable contribution towards greener artificial intelligence31.

When evaluated on a future very high-emission scenario, we find that our generative CM method accurately preserves the trend of the ESM, even for an extreme scenario of greenhouse gas emissions and associated global warming. This is remarkable as many machine-learning-based applications to climate dynamics struggle with the out-of-sample problem imposed by our highly non-stationary climate system, when trained on historical data alone. In contrast to previous studies9,30, to achieve this, it is not necessary to add specifically formulated physical constraints to our model. Our unconstrained CM method, hence, allows for a more natural generalization to unseen climate states, inherently translating non-stationary dynamics from the ESM to the downscaled high-resolution fields. However, as the global mean of the ESM is only approximately conserved with our method, adding a hard architecture constrained as that in ref. 24 (which fulfils a constraint up to machine precision) could further improve our results.

Grid-cell-wise autocorrelation estimates between subsequent fields suggest that a CM-based stochastic downscaling method captures the temporal variability of the high-resolution target data, although not explicitly, using temporal information. Extending the approach to temporal conditioning or predicting several time steps32 or using correlated noise33 might further improve the temporal dynamics.

Our downscaling method increases the resolution of the ESM simulations by a factor of four in this study. Given a higher-resolution training target and more computational resources, it should, in principle, also allow for larger downscaling ratios.

![](images/0e29e91ea0e3313471572934cfbc46632983eda50b803284e5ccf6d92c02d5e5.jpg)  
Fig. 5 | Sampling spread and generalization to unseen climates of the generative probabilistic downscaling process. a, ESM field interpolated to the target resolution. b,c, Two different example samples generated by CM downscaling, preserving large-scale patterns and generating new patterns on smaller scales. d,e, Ensemble mean of $\mathbf { 1 0 ^ { 3 } }$ samples (d) and the standard deviation (e). f, Three-year rolling global mean normalized to the reference year   
2020 of the very high-emission scenario SSP5-8.5. The ESM (orange) shows an increase in global mean precipitation over the emission scenario, in line with the thermodynamic Clausius–Clapeyron relation29. The CM downscaling (magenta) can preserve the trend with a high degree of accuracy, particularly without the addition of any physical constraints in the CM network.

We showcase our method on univariate precipitation simulations because precipitation is arguably the most difficult climate variable to model. An extension to multivariate downscaling is a natural extension of our study in future research. In principle, the convolutional CM network can be extended to include further variables as additional channels in a straightforward manner. The consistency scale will then depend on the variable (channel) and might require separate treatment. Similarly, we believe that our method can be applied on other timescales (for example, hourly as well as monthly) using suitably adjusted noise scales. Choosing the optimal noise scale using the intersection of PSDs as done here and elsewhere17 assumes that the spectral densities are monotonically decreasing with the wavenumber. Although we believe that this should hold for most climate impact variables, there might be exceptions that would require a different approach. We leave these explorations for future research.

# Methods

# Training data

As a target and ground-truth dataset, we use observational precipitation data from the ERA5 reanalysis34 provided by the European Center for Medium-Range Weather Forecasting. It covers the period from 1940 to the present, and we split the data into a training set from 1940 to 1990, a validation set from 1991 to 2003 and a test set from 2004 to 2018. We bilinearly interpolate the reanalysis data to a resolution of $0 . 7 5 ^ { \circ }$ and $0 . 9 3 7 5 ^ { \circ }$ in the latitudinal and longitudinal directions, respectively (that is $2 4 0 \times 3 8 4$ grid points), which corresponds to a four times higher resolution compared with the raw ESM simulations with $3 ^ { \circ } \times 3 . 7 5 ^ { \circ }$ resolution (that is, $6 0 \times 9 6$ grid points).

For the ESM precipitation fields, we use global simulations from three different ESMs with varying complexities and resolutions. The fully coupled POEM35, which includes model components for the atmosphere, ocean, ice sheets and dynamic vegetation, is used as the primary model for comparison of the two generative downscaling methods for past and future climates. To demonstrate the ability of our CM-based method to correct any ESM with a coarser native resolution than the training ground truth, we further include daily precipitation simulations from the much more comprehensive and complex GFDL-ESM4 (ref. 36), with a native resolution of $1 ^ { \circ } \times 1 ^ { \circ }$ . We initially upscale the GFDL-ESM4 resolution to the same grid as the POEM ESM to allow direct comparisons. We further include SpeedyWeather.jl37, with a native resolution of $3 . 7 5 ^ { \circ } \times 3 . 7 5 ^ { \circ }$ , which only has a dynamic atmosphere and is, hence, less comprehensive than the fully coupled POEM ESM. Finally, we also use ERA5 data upscaled to the native POEM resolution as the test data for which a paired ground truth is available. Applying our method to the latter can, hence, be seen as a proof of concept.

For evaluation, we use 14 years of available historical data from each of the simulations, with periods 2004–2018 for POEM, 2000–2014 for GFDL-ESM4, 1956–1970 for SpeedyWeather.jl and 2007–2021 for ERA5.

We apply several preprocessing steps to the simulated input data. We first interpolate the input simulations onto the same high-resolution grid as the ground-truth ERA5 data for downscaling purposes and model evaluation. A low-pass filter is then applied to remove small-scale artefacts created by the interpolation. $\mathrm { Q D M } ^ { 2 7 }$ with 500 quantiles is then applied in a standard way to remove distributional biases in the ESM simulation for each grid cell individually. As discussed in the ‘Bias correction’ section, the generative downscaling only corrects biases related to a specified spatial scale. Hence, the QDM step ensures a strong reduction in single-cell biases, whereas generative downscaling corrects spatial patterns that are physically consistent. Finally, the ESMs and ERA5 data are log-transformed, $\tilde { x } = \log ( x + \epsilon ) - \log [ \epsilon$ ], where $\epsilon = 0 . 0 0 0 1$ (ref. 9), followed by a normalization approximately in the range [–1, 1].

# Score-based diffusion models

The underlying idea of diffusion-based generative models is to learn a reverse diffusion process from a known prior distribution $\mathbf { x } ( t = T ) \approx p _ { T } ,$ such as a Gaussian distribution, to a target data distribution $\mathbf { x } ( t = 0 ) \approx p _ { 0 } ,$ , where $\pmb { x } \in \mathbb { R } ^ { d }$ and $^ d$ is the data dimension, for example, the number of pixels in an image. Score-based generative diffusion models13,38,39 generalize probabilistic denoising diffusion models12,40 to continuous-time SDEs.

In this framework, the forward diffusion process that incrementally perturbs the data can be described as the solution of the SDE:

$$
\mathrm { d } \mathbf { x } = \mu ( \mathbf { x } , t ) \mathrm { d } t + g ( t ) \mathrm { d } \mathbf { w } ,
$$

where $\mu ( \mathbf { x } , t ) : \mathbb { R } ^ { d }  \mathbb { R } ^ { d }$ is the drift term, w denotes a Wiener process and $\begin{array} { r } { g ( t ) : \mathbb { R }  \mathbb { R } } \end{array}$ is the diffusion coefficient. The reverse SDE used to generate images from noise is given by13

$$
\mathbf { d } \mathbf { x } = { [ \mu ( \mathbf { x } , t ) - g ( t ) } ^ { 2 } \nabla _ { \mathbf { x } } \log p _ { t } ( \mathbf { x } ) ] \mathbf { d } \bar { t } + g ( t ) \mathbf { d } \bar { \mathbf { w } } ,
$$

where t̄ denotes a time reversal and $\nabla _ { \mathbf { x } } | \mathrm { o g } p _ { t } ( \mathbf { x } )$ is the score function of the target distribution. The score function is not analytically tractable, but one can train a score network, $s ( \mathbf { x } , t ; \phi ) : \mathbb { R } ^ { d } \to \mathbb { R } ^ { d }$ , to approximate the score function $s ( \mathbf { x } , t ; \phi ) \approx \nabla _ { \mathbf { x } } \mathrm { l o g } p _ { t } ( \mathbf { x } )$ , for example, using denoising score matching39 (Supplementary Information). For sampling, we use the Euler–Maruyama solver to integrate the reverse SDE from $t = T$ to $\scriptstyle t = 0$ in equation (2) with 500 steps.

# Consistency models

One major drawback of current diffusion models is that the numerical integration of the differential equation requires around 10–2,000 network evaluations, depending on the solver. This makes the generation process computationally inefficient and costly compared with other generative models such as GANs4 or $\mathsf { N F S } ^ { 3 , 4 1 }$ , which can generate images in a single network evaluation. Distillation techniques can reduce the number of integration steps of diffusion models, which often represent a computational bottleneck21,22.

CMs can be trained from scratch without distillation and only require a single step to generate a new sample. They have been shown to outperform current distillation techniques23. CMs learn a consistency function, $f ( \mathbf { x } ( t ) , t ) = \mathbf { x } ( t _ { \operatorname* { m i n } } )$ , which is self-consistent, that is,

$$
f ( \mathbf { x } ( t ) , t ) = f ( \mathbf { x } ( t ^ { \prime } ) , t ^ { \prime } ) \forall t , t ^ { \prime } \in [ t _ { \operatorname* { m i n } } , t _ { \operatorname* { m a x } } ] ,
$$

where the time interval is set to $t _ { \mathrm { m i n } } = 0 . 0 0 2$ and $t _ { \mathrm { m a x } } = 8 0$ (ref. 23). Further, a boundary condition $f ( \mathbf { x } ( t _ { \mathrm { m i n } } ) , t _ { \mathrm { m i n } } ) = \mathbf { x } ( t _ { \mathrm { m i n } } )$ for $t = t _ { \mathrm { m i n } }$ is imposed. This can be implemented with the following parameterization:

$$
f ( \mathbf x , t ; \theta ) = c _ { \mathrm { s k i p } } ( t ) \mathbf x + c _ { \mathrm { o u t } } ( t ) F ( \mathbf x , t ; \theta ) ,
$$

where $F ( \cdot )$ is a U-Net with parameter $\theta$ . The time information is transformed using a sine–cosine positional embedding in the network. The coefficients $c _ { \mathrm { s k i p } } ( t )$ and $c _ { \mathrm { o u t } }$ are defined19,23 as

$$
c _ { \mathrm { s k i p } } = \frac { \sigma _ { \mathrm { d a t a } } ^ { 2 } } { \left( \left( t - t _ { \mathrm { m i n } } \right) ^ { 2 } + \sigma _ { \mathrm { d a t a } } ^ { 2 } \right) } , \qquad c _ { \mathrm { o u t } } ( t ) = \frac { \sigma _ { \mathrm { d a t a } } t } { \sqrt { t ^ { 2 } + \sigma _ { \mathrm { d a t a } ^ { 2 } } } } .
$$

The training objective is given by

$$
\mathcal { L } \left( \boldsymbol { \theta } , \bar { \boldsymbol { \theta } } \right) = \mathbb { E } _ { \mathbf { x } , n , t _ { n } } \left[ d \big ( f ( \mathbf { x } + t _ { n + 1 } \mathbf { z } , t _ { n + 1 } ; \boldsymbol { \theta } ) , f ( \mathbf { x } + t _ { n } \mathbf { z } , t _ { n } ; \bar { \boldsymbol { \theta } } ) \big ) \right] ,
$$

where ?x,n,x $\mathbb { E } _ { \mathbf { x } , n , \mathbf { x } _ { t _ { n } } } \equiv \mathbb { E } _ { \mathbf { x } \sim p _ { \mathrm { d a t a } } , n \sim \mathcal { U } ( 1 , N ( k ) - 1 ) , \mathbf { z } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { 1 } ) }$ The discrete time step is determined via

$$
t _ { n } = \Big ( t _ { \operatorname* { m i n } } ^ { 1 / \rho } + ( n - 1 ) / ( N - 1 ) \left( t _ { \operatorname* { m a x } } ^ { 1 / \rho } - t _ { \operatorname* { m i n } } ^ { 1 / \rho } \right) \Big ) ^ { \rho } ,
$$

where $\rho = 7$ and the discretization schedule is given by

$$
N ( k ) = \left( \sqrt { k / K \left( \left( s _ { 1 } + 1 \right) ^ { 2 } - s _ { 0 } ^ { 2 } \right) + s _ { 0 } ^ { 2 } } - 1 \right) + 1 ,
$$

where $k$ is the current training step and $K$ is the estimated total number of training steps obtained from the PyTorch Lightning library. The initial discretization steps are set to $s _ { 0 } = 2$ and the maximum number of steps to $s _ { 1 } = 1 5 0$ (ref. 23). With $\bar { \theta }$ , we denote an exponential moving average over the model parameters $\theta$ , updated with $\bar { \theta } =$ stopgrad $[ w ( k ) \bar { \theta } + ( 1 - w ( k ) \theta ) ]$ , with the decay schedule given by

$$
w ( k ) = \exp \bigg ( \frac { s _ { 0 } \log ( w _ { 0 } ) } { N ( k ) } \bigg ) ,
$$

where ${ w _ { 0 } } = 0 . 9$ is the initial decay rate23. For the distance measure $d ( \cdot , \cdot )$ , we follow another work23 and use a combination of the learned perceptual image patch similarity42 and $\boldsymbol { l } ^ { \mathrm { { } } }$ norm:

$$
d ( \mathbf { x } , \mathbf { y } ) = \mathbb { L } \mathbb { P } \mathbb { I } \mathbb { P } \mathbb { S } ( \mathbf { x } , \mathbf { y } ) + | | \mathbf { x } - \mathbf { y } | | _ { 1 } .
$$

Thus, the training of the CM is self-supervised and closely related to representation learning43, where a so-called online network $f ( \cdot ; \theta )$ is trained to predict the same image representation as a ‘target network’ $f ( \cdot : \bar { \theta } )$ (ref. 44). Importantly, the CM is, therefore, not trained explicitly for the downscaling tasks, which are purely performed at the inference stage.

# Network architectures and training

We use a two-dimensional U-Net13,45 from the Diffusers library to train both score and consistency networks from scratch, with four downand upsampling layers. For these four layers, we use convolutions with 128, 128, 256 and 256 channels, and $3 \times 3$ kernels, sigmoid linear unit activations, group normalization and an attention layer at the architecture bottleneck. The network has, in total, around 27M trainable parameters.

We train the score network with the Adam optimizer46 for 200 epochs, with a batch size of 1, a learning rate of $2 \times 1 0 ^ { - 4 }$ and an exponential moving average over the model weights with a decay rate of 0.999 (Supplementary Information).

The CM model is trained for 150 epochs23, with the RAdam optimizer47 and the same batch size, learning rate and exponential moving average schedule (with an initial decay rate of $\mu _ { 0 } = 0 . 9 )$ ) as the score network. We find that the loss decreases in a stable way throughout the training (Supplementary Fig. 1). The training of 150 epochs takes around six and a half days for the CM and four and a half days for the SDE on an NVIDIA V100 32 GB graphics processing unit. A summary of the training hyperparameters is given in Supplementary Table 1.

# Scale-consistent downscaling

As shown in other work17,48, adding Gaussian noise with a chosen variance to an image (or fluid dynamical snapshot) results in removing spatial patterns up to a specific spatial scale associated with the amount of added noise. The trained generative model can then replace the noise with spatial patterns learned from the training data up to the chosen spatial scale.

In principle, the spatial scale can be chosen depending on the given downscaling task, for example, related to the ESM resolution or variable. Hence, our method allows for much more flexibility after training in which the optimal spatial scale could be defined with respect to any given metric. In general, ESM fields are too smooth at small spatial scales, which presents a key problem for Earth system modelling in general and impact assessments in particular. More specifically, when comparing the frequency distribution of spatial precipitation fields in terms of spatial PSDs, it can be seen that ESMs lack the high-frequency spatial variability, or spatial intermittency, which is a key characteristic of precipitation9 . Hence, a natural choice for the spatial scale to be preserved in the ESM fields is the intersection of PSDs from the ESM and the ground-truth ERA5 (ref. 17) (Fig. 3), that is, the scale at which the ESM fields become too smooth.

For Gaussian noise, the variance as a function of time t can be related to the PSD of a given wavenumber $k$ and the grid size N by17

$$
\sigma ^ { 2 } ( t ) = N ^ { 2 } \mathsf { P S D } ( k ) .
$$

Using equation (11), we choose $k ^ { * } = 0 . 0 6 6 7$ (Supplementary Fig. 2), such that it represents the wavenumber or spatial scale at which the PSDs of the ESM and ERA5 precipitation fields intersect. This corresponds to $t ^ { * } = 0 . 4 6 8$ for the CM variance schedule and $t ^ { * } = 0 . 3 5 5$ for the SDE bridge.

The diffusion bridge17 starts with the forward SDE in equation (1), initialized with a precipitation field from the POEM ESM. The forward SDE is then integrated until $t = t ^ { * }$ . Then, the reverse SDE (equation $( 2 ) ) -$ initialized at $t = t ^ { \ast _ { - } }$ —denoises the field again, adding structure from the target ERA5 distribution.

For the CM approach, at inference, we apply the ‘stroke guidance’ technique16,23, where we first sample a noised ESM field $\tilde { \mathbf { x } } ^ { \mathrm { E S M } } \in \mathbb { R } ^ { d }$ with variance corresponding to $t ^ { * }$ :

$$
\begin{array} { r } { \tilde { \mathbf { x } } ^ { \mathrm { E S M } } \approx \mathcal { N } ( \mathbf { x } ^ { \mathrm { E S M } } ; \sigma ^ { 2 } ( t ^ { * } ) \mathbf { 1 } ) , } \end{array}
$$

which is then denoised in a single step with the CM:

$$
\hat { \mathbf { x } } = f \big ( \tilde { \mathbf { x } } ^ { \mathrm { E S M } } , t ^ { * } ; \theta \big ) ,
$$

thereby highly efficiently generating realistic samples $\hat { \mathbf { x } }$ that preserve unbiased spatial patterns of the ESM up to scale $k ^ { * }$ .

# Data availability

The ERA5 reanalysis data are available for download at the Copernicus Climate Change Service (C3S) (https://cds.climate.copernicus.eu/ datasets/reanalysis-era5-single-levels?tab=download). The simulation data from the POEM ESM are available via Zenodo (https://doi. org/10.5281/zenodo.4683086) 49.

# Code availability

The Python code for processing and analysing the data, together with the PyTorch50 code for training51, are available via GitHub (https:// github.com/p-hss/consistency-climate-downscaling.git) and Code Ocean (https://doi.org/10.24433/CO.2150269.v1) 52.

# References

1. Kotz, M., Levermann, A. & Wenz, L. The efect of rainfall changes on economic production. Nature 601, 223–227 (2022).   
2. Schneider, T. et al. Climate goals and computing the future of clouds. Nat. Clim. Change 7, 3–5 (2017).   
3. Dinh, L., Krueger, D. & Bengio, Y. NICE: Non-linear Independent Components Estimation. Preprint at http://arxiv.org/abs/1410.8516 (2015).   
4. Goodfellow, I. et al. Generative adversarial nets. In Advances in Neural Information Processing Systems (eds Ghahramani, Z. et al)   
2672–2680 (MIT, 2014).   
5. Groenke, B., Madaus, L. & Monteleoni, C. ClimAlign: unsupervised statistical downscaling of climate variables via normalizing flows. In Proc. 10th International Conference on Climate Informatics   
60–66 (Association for Computing Machinery, 2020).   
6. Pan, B. et al. Learning to correct climate projection biases. J. Adv. Model. Earth Syst. 13, e2021MS002509 (2021).   
7. François, B., Thao, S. & Vrac, M. Adjusting spatial dependence of climate model outputs with cycle-consistent adversarial networks. Clim. Dyn. 57, 3323–3353 (2021).   
8. Harris, L., McRae, A. T. T., Chantry, M., Dueben, P. D. & Palmer, T. N. A generative deep learning approach to stochastic downscaling of precipitation forecasts. J. Adv. Model. Earth Syst.   
14, e2022MS003120 (2022).   
9. Hess, P., Drüke, M., Petri, S., Strnad, F. M. & Boers, N. Physically constrained generative adversarial networks for improving precipitation fields from Earth system models. Nat. Mach. Intell. 4, 828–839 (2022).   
10. Hess, P., Lange, S., Schötz, C. & Boers, N. Deep learning for bias-correcting CMIP6-class Earth system models. Earth’s Future 11, e2023EF004002 (2023).   
11. M. Arjovsky. & L. Bottou. Towards principled methods for training generative adversarial networks. In 5th International Conference on Learning Representations (OpenReview.net, 2017).   
12. Dhariwal, P. & Nichol, A. Difusion models beat GANs on image synthesis. In Advances in Neural Information Processing Systems (eds Ranzato, M. et al.) 8780–8794 (Curran Associates, 2021).   
13. Song, Y. et al. Score-based generative modeling through stochastic diferential equations. In 9th International Conference on Learning Representations 8780–8794 (Curran Associates, 2021).   
14. Clark, K. & Jaini, P. Text-to-image difusion models are zero shot classifiers. In Advances in Neural Information Processing Systems (eds Oh, T. et al.) 58921–58937 (Curran Associates, 2023).   
15. Sauer, A., Lorenz, D., Blattmann, A. & Rombach, R. Adversarial difusion distillation. In Computer Vision—ECCV 2024 87–103 (Springer Nature, 2024).   
16. Meng, C. et al. SDEdit: guided image synthesis and editing with stochastic diferential equations. In 10th International Conference on Learning Representations (Curran Associates, 2022).   
17. Bischof, T. & Deck, K. Unpaired downscaling of fluid flows with difusion bridges. Artific. Intell. Earth Syst. 3, e230039 (2024).   
18. Wan, Z. Y. et al. Debias coarsely, sample conditionally: statistical downscaling through optimal transport and probabilistic difusion models. In Advances in Neural Information Processing Systems (eds Oh, A. et al.) 47749–47763 (NeurIPS, 2023).   
19. Karras, T., Aittala, M., Aila, T. & Laine, S. Elucidating the design space of difusion-based generative models. In Advances in Neural Information Processing Systems (eds Koyejo, S. et al.) 26565–26577 (NeurIPS, 2022).   
20. Esser, P. et al. Scaling rectified flow transformers for high-resolution image synthesis. In Proc. of the 41st International Conference on Machine Learning (eds Salakhutdinov, R. et al.) 12606–12633 (JMLR.org, 2024).   
21. Luhman, E. & Luhman, T. Knowledge distillation in iterative generative models for improved sampling speed. Preprint at http://arxiv.org/abs/2101.02388 (2021).   
22. Zheng, H., Nie, W., Vahdat, A. & Anandkumar, A. Fast Training of Difusion Models with Masked Transformers. In Transactions on Machine Learning Research (OpenReview.net, 2024).   
23. Song, Y., Dhariwal, P., Chen, M. & Sutskever, I. Consistency models. In Proc. 40th International Conference on Machine Learning (eds Krause, A. et al.) 32211–32252 (PMLR, 2023).   
24. Harder, P. et al. Hard-constrained deep learning for climate downscaling. J. Mach. Learn. Res. 24, 1–40 (2023).   
25. Ravuri, S. et al. Skilful precipitation nowcasting using deep generative models of radar. Nature 597, 672–677 (2021).   
26. Tian, B. & Dong, X. The double-ITCZ bias in CMIP3, CMIP5, and CMIP6 models based on annual mean precipitation. Geophys. Res. Lett. 47, e2020GL087232 (2020).   
27. Cannon, A. J., Sobie, S. R. & Murdock, T. Q. Bias correction of GCM precipitation by quantile mapping: how well do methods preserve changes in quantiles and extremes? J. Clim. 28, 6938–6959 (2015).   
28. Hersbach, H. Decomposition of the continuous ranked probability score for ensemble prediction systems. Weather Forecast. 15, 559–570 (2000).

29. Traxl, D., Boers, N., Rheinwalt, A. & Bookhagen, B. The role of cyclonic activity in tropical temperature-rainfall scaling. Nat. Commun. 12, 6732 (2021).

30. Beucler, T. et al. Enforcing analytic constraints in neural networks emulating physical systems. Phys. Rev. Lett. 126, 98302 (2021).   
31. Schwartz, R., Dodge, J., Smith, N. A. & Etzioni, O. Green AI. Commun. ACM 63, 54–63 (2020).   
32. Price, I. et al. Probabilistic weather forecasting with machine learning. Nature 637, 84–90 (2025).   
33. Huang, X. et al. Blue noise for difusion models. In ACM SIGGRAPH (eds Burbano, A. et al.) 1–11 (Association for Computing Machinery, 2024).   
34. Hersbach, H. et al. The ERA5 global reanalysis. Q. J. R. Meteorol. Soc. 146, 1999–2049 (2020).   
35. Drüke, M. et al. CM2Mc-LPJmL v1.0: biophysical coupling of a process-based dynamic vegetation model with managed land to a general circulation model. Geosci. Model Dev. 14, 4117–4141 (2021).   
36. Dunne, J. P. et al. The GFDL Earth System Model Version 4.1 (GFDL-ESM 4.1): overall coupled model description and simulation characteristics. J. Adv. Model. Earth Syst. 12, e2019MS002015 (2020).   
37. Klöwer, M. et al. SpeedyWeather.jl: reinventing atmospheric generalcirculation models towards interactivity and extensibility. J. Open Source Softw. 9, 6323 (2024).   
38. Song, Y. & Ermon, S. Generative modeling by estimating gradients of the data distribution. In Advances in Neural Information Processing Systems (eds Wallach, H. M. et al) 11918–11930 (Curran Associates, 2019).   
39. Song, J., Meng, C. & Ermon, S. Denoising Difusion Implicit Models. In International Conference on Learning Representations 6323 (The Open Journal, 2021).   
40. Ho, J., Jain, A. & Abbeel, P. Denoising difusion probabilistic models. In Advances in Neural Information Processing Systems (eds Larochelle, H. et al.) 6840–6851 (NeurIPS, 2020).   
41. Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S. & Lakshminarayanan, B. Normalizing flows for probabilistic modeling and inference. J. Mach. Learn. Res. 22, 2617–2680 (2021).   
42. Zhang, R., Isola, P., Efros, A. A., Shechtman, E. & Wang, O. The unreasonable efectiveness of deep features as a perceptual metric. In Proc. IEEE Conference on Computer Vision and Pattern Recognition 586–595 (IEEE, 2018).   
43. Lessig, C. et al. AtmoRep: a stochastic model of atmosphere dynamics using large scale representation learning. Preprint at http://arxiv.org/abs/2308.13280 (2023).   
44. Grill, J. B. et al. Bootstrap your own latent—a new approach to self-supervised learning. In Advances in Neural Information Processing Systems (eds Larochelle, M. e al.) 21271–21284 (Curran Associates, 2020).   
45. Ronneberger, O., Fischer, P. & Brox, T. U-Net: convolutional networks for biomedical image segmentation. In Medical Image Computing and Computer-Assisted Intervention—MICCAI 2015. Lecture Notes in Computer Science (eds Navab, N. et al.) 234–241 (Springer, 2015).   
46. Kingma, D. P. & Ba, J. L. Adam: a method for stochastic optimization. In 3rd International Conference on Learning Representations ICLR 2015—Conference Track Proc. 1–15 (ICLR, 2015).   
47. Liu, L. et al. On the variance of the adaptive learning rate and beyond. In 8th International Conference on Learning Representations (OpenReview.net, 2020).   
48. Rissanen, S., Heinonen, M. & Solin, A. Generative modelling with inverse heat dissipation. In 11th International Conference on Learning Representations (OpenReview.net, 2023).   
49. Drüke, M. Output data for the GMD publication gmd-2020-436. Zenodo https://doi.org/10.5281/zenodo.4683086 (2021).   
50. Paszke, A. et al. PyTorch: an imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems 32, 1–12 (2019).   
51. Hess, P. p-hss/consistency-climate-downscaling: pre-publication release. Zenodo https://doi.org/10.5281/zenodo.14203092 (2024).   
52. Hess, P. Fast, scale-adaptive, and uncertainty-aware downscaling of earth system model fields with generative machine learning. Code Ocean https://doi.org/10.24433/CO.2150269.v1 (2024).

# Acknowledgements

We thank K. Deck and M. Klöwer for their valuable input regarding the difusion bridges for downscaling and regarding the numerical simulations of precipitation, respectively. N.B. and P.H. acknowledge funding by the Volkswagen Foundation, as well as the European Regional Development Fund (ERDF), the German Federal Ministry of Education and Research and the Land Brandenburg for supporting this project by providing resources on the high-performance computer system at the Potsdam Institute for Climate Impact Research. M.A. acknowledges funding under the Excellence Strategy of the Federal Government and the Länder through the TUM Innovation Network EarthCare. This is ClimTip contribution #37; the ClimTip project has received funding from the European Union’s Horizon research and innovation programme under grant agreement no. 101137601. B.P. acknowledges funding by the National Key R&D Program of China (grant no. 2023YFC3007700).

# Author contributions

P.H. and N.B. conceived the research and designed the study with input from M.A. and B.P. P.H. performed the model training and numerical analysis. P.H., M.A., B.P. and N.B. interpreted and discussed the results. P.H. wrote the manuscript with input from M.A., B.P. and N.B.

# Funding

Open access funding provided by Technische Universität München.

# Competing interests

The authors declare no competing interests.

# Additional information

Supplementary information The online version contains supplementary material available at https://doi.org/10.1038/s42256-025-00980-5.

Correspondence and requests for materials should be addressed to Philipp Hess.

Peer review information Nature Machine Intelligence thanks Tom Beucler and the other, anonymous, reviewer(s) for their contribution to the peer review of this work.

Reprints and permissions information is available at www.nature.com/reprints.

Publisher’s note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional afiliations.

Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit http://creativecommons. org/licenses/by/4.0/.