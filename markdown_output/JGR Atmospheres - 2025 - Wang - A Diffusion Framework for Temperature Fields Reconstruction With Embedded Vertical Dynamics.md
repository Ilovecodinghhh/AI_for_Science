# JGR Atmospheres

RESEARCH ARTICLE 10.1029/2024JD042742

# Special Collection:

Advances in Machine Learning for Earth Science: Observation, Modeling, and Applications

# Key Points:

• A physics-informed framework improves downscaling accuracy by inte grating vertical dynamics into temperature field reconstruction The model uses physical priors and custom loss functions to ensure consistency and better capture multilayer atmospheric interactions Experiments show the framework further reduces temperature downscaling errors compared to traditional interpolation methods

# Supporting Information:

Supporting Information may be found in the online version of this article.

# Correspondence to:

Q. Li, public_liqian@163.com

# Citation:

Wang, L., Li, Q., Zhou, Z., & Peng, X. (2025). A diffusion framework for temperature fields reconstruction with embedded vertical dynamics. Journal of Geophysical Research: Atmospheres, 130, e2024JD042742. https://doi.org/10.1029/ 2024JD042742

Received 29 OCT 2024   
Accepted 19 MAY 2025

# Author Contributions:

Conceptualization: Qian Li, Xuan Peng   
Data curation: Zeming Zhou   
Formal analysis: Liwen Wang   
Funding acquisition: Qian Li, Xuan Peng   
Investigation: Liwen Wang   
Methodology: Liwen Wang,   
Zeming Zhou   
Project administration: Qian Li   
Resources: Qian Li, Xuan Peng   
Software: Zeming Zhou   
Supervision: Qian Li, Xuan Peng   
Visualization: Liwen Wang,   
Zeming Zhou   
Writing  original draft: Liwen Wang

# A Diffusion Framework for Temperature Fields Reconstruction With Embedded Vertical Dynamics

Liwen Wang1 , Qian Li1,2 , Zeming Zhou1, and Xuan Peng1,2

Colleg  Meteorology and Oceangraphy, National University Defense Tecnology, Changsha, China, HighIpac Weather Key Laboratory of CMA, Changsha, China

Abstract High-resolution meteorological data are crucial or accurate cimate research and weather forecasting. However, climate change and global warming are altering the patterns in meteorological data, leding to gradual shifts in the statisticalcharacteristic o cimate variablesExistin statisticaldownsl appraches primarily ocus n fittin historical data while neglecting the interation o essential physicl laws governing atmospheric dynamics. Although these models may perform well on past data, they risk losing accuracy when applid to future climate scenarios, particularly when fced with climate shif or chaing conditions. To address this challenge, we introduce a physics-informed framework to downscale continuous temperatureields.Ourframework is designed todecompose the temperature ields into  primary deterinsi component and stochastic residual component, each modeled by distinct parts of the architecture. The deterministic component reconstructs the primary temperature field, whereas the stochastic diffusion component captures small-scale details and uncertainties. Moreover, this framework integrates vertical dynamics by incorporating physical priors derived from the fundamental temperature variation equation, combined through zero convolution, and applied as physics priors in the downscaling process using a 3D U-Net ituhecTheode oscluha os o ato w stabilityloss, gradient loss,and coupling loss to ensure physical consistency and accuratevertical interaction representation. Comparative experiments demonstrate that our method outperforms traditional techniques, reducing the error between downscaled results and high-resolution observations to $0 . 6 2 7 \mathrm { ~ K ~ }$ compared to $1 . 3 9 4 \mathrm { K }$ with bicubic interpolation.

Plain Language Summary With significant climate changes such as global warming and rising sea levels, predicting regional climate conditions has become more challenging. Traditional downscaling methods, which enhance the resolution of climate data, rely on statistical techniques that often neglect atmospheric physic such ashermodynamics.This lmits theacuracy i forecastinfuture cimate conditions.To dres this issue, we have developed a new framework that combines the strengths of both physics and machine learning to improve the downscaling of atmospheric data. Our approach focuses on accurately reconstructing temperature fields at three critical layers of the atmosphere: 500, 700, and $8 5 0 \mathrm { h P a }$ , which correspond to different altitudes where important weather patterns form. We tested our framework using data from the ERA5 data set, which covers a region in East Asia stretching from $2 0 \mathrm { { } ^ { \circ } N }$ to $4 5 \mathrm { { ^ \circ N } }$ in latitude and from $1 0 0 ^ { \circ } \mathrm { E }$ to $1 2 5 ^ { \circ } \mathrm { E }$ in longitude. This region is known for its complex weather patterns, influenced by various factors such as mountains, coastlines, and monsoons. Our method goes beyond traditional downscaling techniques by embedding additional physical information, such as elevation, wind speed, and humidity, directly into the downscaling process.

# Introduction

As our planet faces the escalating impacts of global warming, the importance o high-resolution climate data becomes ever more critical (Adachi & Tomita, 2020; Baghanam et al., 2020; Gao et al., 2022; Tapiador e al 2020). The average global temperature is on an upward trend and extreme weather events are becoming more frequent and severe, profoundly affecting ecosystems, economies, and communities worldwide. These climaicchanges are not uiformly istributed; they vary sigificantl acrodifferentregions maknloz dat essental orectiveesponsean lanig Hig-resolutiospheata efinetrou downli teniques, revitl across umerous sectors hat drectl pacuman velood nd safety. In agriuue, preise climate data allow the daptation  farming practices to changing climate conditions,optimizinggation schedules and crop rotations to enhance yield and resource efficiency (Baghanam et al., 2024; Li

# Writing  review & editing:

Liwen Wang, Qian Li, Zeming Zhou, Xuan Peng

Sk Tvcy i usetay lh-eluetclitae i a  ne u l 0.re n, can be mitigated by strategically designing green spaces and reflective surfaces based on localized tempeature forests (Karim al Smilarly accratospheridatai thedevelopmentdrainagetms that are critical for flood management in cities, where rapid responses to storm predictions can prevent catastrophic urban flooding (Senanayake et al., 2024; Tapiador et al., 2020).

Global climate models (GCMs) and Regional Climate Models (RCMs) have been at the forefront of climate research, aiming to predict and simulate the dynamics of Earth's climate system at various scales (Zittis et al., 2022). GCMs, typically operating with grid spacings of about $1 0 0 \mathrm { k m }$ , are designed to capture large-scale climteinteactions and processes across the globe (Iqbal et al, 2021;Scafetta, 2022. Theemodels ncore complex representations of atmospheric, oceanic, and terrestrial processes. However, although they provide or regional climate impact assessments. To bridge this gap, downscaling techniques, particularly dynamic downscaling with RCMs, are employed. RCMs take the broad outputs from GCMs and increase their resolution to finer scales down to about $1 0 { - } 5 0 \mathrm { k m }$ This process allows for better representation of local geographical features such as mountain ranges, coastlines, and urban landscapes, which can significantly influence local climate conditions. Despite these advancements, severalnherent limitations andchallenges remain with current dynamic downscaling methods (Adachi & Tomita, 2020). One of the primary concerns is the computational cost (Tapiador e al, 2020). Dynamic downscaling requires substantial computational resources because it involves running hi-resolution modelsover significant tmescales to captureclimatevariability accurately Thi requrement l  l essental orobust cimate planingand policy-makigMoreover, dynamicdownscalininherit biase fromthe parent GCMs. I he GCMs have ystematicerrors in predicting arescale weather pates, theseaccuacis are often magnified in the downscaled results, affecting the reliability of the regional forecasts (Le Roy et al., 2021).

Considering the limitations inherent in dynamical downscaling, statistical downscaling has emerged as an alternativ and complementaryaproac that leverage statistical methods totranslatelarge-scal atmoshe varibentoocalits ray-sses alSasicalwalnis eeraly ivi two categories: regression-based methods and weather pattern-based approaches. Traditional statistical downscalingmodel oten use regression techniques t establish empirical relationships between arge-cale predcrs (from GCMs or RCMs) and local-scale climate variables (Baño-Medina et al., 2020). These models include linear regression, canonical coelation analysis, andmore complex setups such as generalizeadditivemodels (GAMs) and artificial neural networks (Bonsoms & Ninyerola, 2024). They are particularly effective for locations with long historical climate records, which allow or the robust caliration o the models. Recent advancements have included the application o machine learning techniques such as transfer learning and super-resolution reonstruction. These methods aim to enhance the detail of coarse-resolution climate data, drawing parallels with teniques use n mage processigand cmputer vision. Transe learn, or instance, nvolve transeri knowlede from ne domain (where ample data exists)t anotherdomain(where data are scarcer the conditions are changing), which is particularly useful in regions without extensive climate records (Vandal et al. 2017; Wan al 2024).Supe-resolutinreconstruction, on the otherhan, use advanmachi learnig moels, such as convolutional neural networks (CNNs) or generative adversarial networks (GANs), to generate highresolution climate data from low-resolution outputs of GCMs (Leinonen et al., 2020; Sdraka et al. 2022; Wan al 1.These models haveshown promisng results in ehancig spatial details nd capturi local climteau thatreo resolvehe aremodelsRece rekhrous nrativdiffi have further broadened the horizons o statistical downscaling. Specifically, Hess et al. (2024) proposed ascaleadaptive and uncertainty-aware diffusion-based framework to rapidly downscale Earth System Model fields, achieving competitive performance while preserving fine-scale variability. Likewise, Manshausen et al. (2024 demonstrateheeasibily eerativdatsiilatio  kier alsspartatnbserva, showcasing how diffusion-driven sampling can integrate partial meteorological measurements into physically ceret state.Furtherore, Mardan al. 2023) proposeresidal correctiveiffusion approac speciy designedforkm-scal atmospheri downscaling, effectively reining coarse meteorologicalinputs and preerving essential dynamical structures. These generative approaches highlight the growing potential of diffusion modeling to capture multiscale climatefeatures and assimilate heterogeneous data.However, like thei countear sleyheveul nai the pe n anpee ytheait n yhey oclimate relationships under global warmingscenarios. The major challenges for statistical downscalin n the need orextensive and high-quality historial dat, the assumptiono stationary relationships, and theficult interating hysica proceses into themodelsTherelanc historicaldata make these models les adaptable regons whecmatedat espars  por qualiy.urthermore,heonicusion  psial processes means hat these models cannot anticipate changes inclimate ynamics that have ot been histrically observed, limiting ther predictive capacityunder futureclimate scenarios characterized by novel conditions.

![](images/2ece7ee2c1c0ad3c67b721cdac1700cd52f92088ed8d25fc0916af0515cc0bda.jpg)  
$x$ -axis represents temperature differences in Kelvin ${ ( \bf K ) }$ $8 5 0 \mathrm { h P a }$ $y$ (right) shows the distribution of temperature anomalies represented by boxplots on the same $x$ -axis, which groups years into 2-year intervals.

The shortmig current models epecial in capturi vertl dyami, emporal pat shis,and he integration of thermodynamic and dynamic principles, highlight the need for advanced modeling techniques that can brige these gaps. In this work, we found that () data patterns and inherent statistical characteristics o is prularnveieacoaarvie aelerate meltingo glaciers.These global phenomen alter the thermal profiles  the ceans and atmosphere, subsequently affecting weather patterns across different regions (Armstrong McKay et al., 2022; Supran Ts ho multieheraye o2001  2Fostance  gobal tperature is hereas alters the rateof evaporation and condensation cycles, lading to changes i humidity levels and precipitation patterns (Barbarossa et al, 021. Similarly, the melting o glaciers, driven by higher global temperatures, (Mudyk et al. 201).Current machine learning approaches in downscaling typically employ statisticl meris such as mean squared error (MSE) and mean absolute error (MAE) for model training, focusing primarily on fitt the historical data (Hobeichi et al., 03; Le Roy et al., 2021. Although these metrics are useful for optimizing model performance on past observations, they often do not incorporate the physical laws governing atmospheric dynamics, such as conservation of energy and mass or fluid dynamics principles (Karniadakis e al 0. This ack  physical groundincan led tmdels that ae statisticallyaccurate but physicaly lhTev integrate both statistical accuracy and physical realism, addressing the evolving challenges posed by climate shifts.

![](images/f94594be9c75fba9a4af087c8d01844696155913a56e3f8fe060e83b08fd91fc.jpg)  
relationships between temperatures at 500, 700, and $8 5 0 \mathrm { h P a }$ Lower triangle (lower) displays kernel density estimates for each pressure level with vertical lines indicating the mean temperature.

( Vertical correlations between different atmospherlayers are strong and mutually nfluential, whiccan be uzoeenTe ceatis riuhe terpy hysi o u cnvection, advection, andradiation within the atmosphere (u et al., 020). For instance, temperatureadients between different atmospheric layers drive convection currents, which are critical for the formation o c n reiai Nar al20. miar, pesi rs yer wi pat, wic  tu weatete  obal salZhn l2The ro rtlcet thatchanges in ne layer, such as a sudden temperature ncrease in the lower troposphere, can have casdi efn djcent layers alterhuity evels wispee, and even thestability  theahe (Zha e al 20.Figure  urher phasizes the stron vertial corelations between different atospheriayers. The pair atte lo hepe cthegueevel helanshi bewe atue 700, and $8 5 0 \mathrm { h P a }$ , indicating that changes in one layer can significantly impact adjacent layers. However, current methodologies often focus on individual layers, overlooking these important interlayer dynamics. Therefore, reonizingand leveraging these correlations recrucial for  more comprehensiv understanding oatmospheic behavior.

() Atmospheri processes arecharacterized by theiinherent randomness, nonlinearity, and complex variabliy, which manifest through fluctuations in temperature, pressure, humidity, and wind patterns (Ghil & Lucari 2020. Thesevaritions are ifluenced bya multitude  tochasifactors, rangn rom smal-scleurbulence tolarge-scal weather ystems, leading to a dynamic and often chaoticbehaviorn theatmospher. For el oucint peatiseorheissatnmsuist pesue hange  hic hesheadualeturs stat eirimCraza al 2. This proce o distubanc nd subsequent stabilizatinhighlightshe natural tendeny  amspherystems to sek balancedespitecontinuous disruptions. Toaccurately model these intricate behaviors and predic uture states  isesental t eplmethos hat cptur both te sohastnatur dstane n the nonlinear pathways through which the atmosphere evolves toward equilibrium. Therefore, diffusion models are welsuite o spheri ienc (Lin al, 024), as the mmic theaturl proeses byduc nd subsequently removing noise (Croitoru et al., 2023; Kawar et al., 2022).

In light of the aforementioned considerations, we propose a novel physics-informed framework for downscaling atmospherictemperature elds that adresses thelimitations o current data-driven methods.Our approaintegrates both statistical and physical modeling to capture the complex dynamics of the atmosphere more accurately. Specifically, we focus on reconstructing high-resolution temperature fields at 500, 700, and $8 5 0 \ \mathrm { h P a }$ by incorporating vertical dynamics and physical priors directly into the downscaling process. This frameworkutilzU-Neiehentul layers. By bein hysicnstraint withihemode lonctio icludinCharoieosorbust dataft sastabylos oraitiheracation, adent s ttuel gradients, an coupling loss to ensure realisticverticalinteractions, our method ensures bot statistical ccuracy and physical plausibility. Additionally, we employ a diffusion model to handle the uncertainty and highfrequency variability inherent in atmospheric processes, which further refines the downscaled outputs.

# 2 Data and Study Area

This study leverages the ERA5 reanalysis data set provided by the European Center for Medium-Range Weather Forecasts (ECMWF) (Hersbach et al., 2020) focusing on the atmospheric layers at 500, 700, and $8 5 0 \ \mathrm { h P a }$ The $5 0 0 \mathrm { h P a }$ level captures the midtroposphere, influencing large-scale weather patterns and jet streams. The $7 0 0 \mathrm { { h P a } }$ level is crucial for monitoring moisture transport and cloud formation processes, whereas the $8 5 0 \ \mathrm { h P a }$ level closely reflects the lower tropospheric conditions pivotal for predicting near-surface weather phenomena and thermodynamic interactions. These pressure levels provide a comprehensive vertical profile essential for capturing atmospheric dynamics and phenomena impacting the study area in East Asia, a region spanning from $2 0 \mathrm { { } ^ { \circ } N }$ to $4 5 \mathrm { { ^ \circ N } }$ latitude and from $1 0 0 ^ { \circ } \mathrm { E }$ to $1 2 5 ^ { \circ } \mathrm { E }$ longitude. This area is characterized by diverse climatic conditions and complex meteorological patterns due to factors such as monsoonal winds and varied topography. For model training and testing, hourly data from 2011 to 2018 serve as the training set, whereas 2019 and 2020 are used for model validation and testing. The primary challenge addressed in this study is the downscaling of temperature fields from an initial resolution of $2 ^ { \circ } - 0 . 2 5 ^ { \circ }$ . Auxiliary variables integrated into the downscaling model include geopotential $( \mathrm { m } ^ { 2 } \mathrm { s } ^ { - 2 } )$ , relative humidity $( \% )$ , temperature (K), $u$ and $\nu$ components of wind $( \mathrm { m ~ s } ^ { - 1 } )$ , and vertical velocity $( \mathrm { P a ~ s } ^ { - 1 } )$ . Geopotential height helps delineate the vertical structure of the atmosphere, ici tperature diriution yhapiweatherpattes an j reasRelatiumidity nd v velcity redirectivolve heat ranser processes, fecti latent heat elease n there peatue varations. Wi coponents ae esntal s hey aciltatehe dvectio teperature crucal or atu spatial temperature gradients and improving the accuracy of downscaled outputs.

# 3. Methods

# 3.1. Problem Definition and Overview

Our goal is to reconstruct a fine-scale geophysical field variable $\mathbf { p } \in \mathbb { R } ^ { \alpha n _ { x } \times \beta n _ { y } }$ from a coarse-scale input $\mathbf { s } \in \mathbb { R } ^ { n _ { x } \times n _ { y } }$ , where $n _ { x }$ and $n _ { y }$ represent the number of grid points in the horizontal and vertical directions, and $\alpha , \beta$ are magnification factors (Wang et al., 2024).

In ligt o finding in Section , we propose adownscalinramework that everages nonlinr transormatns key fctors as physical priors. This faework ensures that the downscaled fields are both statisticallyaccra and physically plausible, guided by a physics-based loss $\mathcal { L } _ { p }$ , as shown in Figure 3. This loss is structured through constraints on atmospheric variables such as temperature and geopotential height, $\sum _ { i } \omega _ { i } J _ { i } ( { \bf t } , { \bf z } , \ldots )  0$ , here $\omega _ { i }$ weights the importance of each physics-based component $J _ { i }$ , thereby ensuring the model respects key atmospheric dynamics. Additionally, to capture small-scale details and manage downscaling uncertainty, we model the residuals between the downscaled results and the ground truth using a diffusion model.

![](images/482e0d9ef840c5a0f7d781ccbcb89e9071ecde7c5b89769bc21a971867dd9411.jpg)  
Fi the difference between predicted and true values.

# 3.2. Downscaling Framework

Our framework is designed to decompose the temperature fields into a primary deterministic component and a stochastic residual component (inspired by ResDiff (Shang et al., 2024) and tansformer denoiser (Zhao et al, 2024), each modeled by a specific part of the architecture. The deterministic component handles the primary temperaturefield reconstruction, whereas the stochastic diffusion component captures thefine-scale details and uncertainties. The overview of our framework is illustrated in Figure 3.

Th deterinisidownscaerenerates itialhgh-resolution predictionfromo-resoutioput datanis bas on the optimizedvideo super-resolution (OR) model (Yi et al., 2024). This model is designed to capture full temporal relationships across vido sequences. By utilizing a multirecurrent structure, it leverages lowresoon data niden aturesrom past, present and futureesteps eectiveycpturing they natupheaditaoiblocoratepuoal from local fields, reducing computational load and making it wel-suited for atmospheric field downscaling. Altoh the core architectureremas consistent with therigil des we dapt  application t downsle gophysical ield, specifically cusinon atosphertemperature dat across different pressure level (00, 700, and $8 5 0 ~ \mathrm { h P a }$ . Traditionally, video super-resolution models handle three-channel RGB data, but in our context, thesehannels reeplace byemperature l corepondingtkeyverticl layer ntheaoshre To efectively manage the multidimensional nature o these temperature fields, we incorporate a channel block attention module (CBAM) (Wang et al., 2020) as the feature extraction component in the downscaler. CBAM integrates both channel attention and spatial attention, which is particularly advantageous for procesing temperaul eTheaenluhan temperature field (500, 700, and $8 5 0 \mathrm { h P a }$ )based on its relevance to the overall downscaling task. This adjustment is mathematically represented as:

$$
f _ { c a } = \sigma ( w _ { c } \mathrm { A v g P o o l } ( \mathbf { f } ) + w _ { m } \mathrm { M a x P o o l } ( \mathbf { f } ) ) ,
$$

where f denotes the input feature map, $f _ { c a }$ represents the channel-attended features, $w _ { c }$ and $w _ { m }$ are learnable weights, and $\sigma$ is the sigmoid activation function.

Foliheplata atteio palatention apl pturespatal ist tepeatwith lyehnheeblt pavbily  y relationships across the temperature fields. The spatial attention is computed as:

$$
f _ { s a } = \sigma \big ( w _ { s } \left[ \operatorname { A v g P o o l } ( f _ { c a } ) , \operatorname { M a x P o o l } ( f _ { c a } ) \right] \big ) ,
$$

where $f _ { s a }$ is the spatially attended feature map, and $w _ { s }$ represents the learnable weights applied to the concatenated veranm-poatueTheetehemod ie yonc a to minimize discrepancies between the model's predictions and the ground truth while ensuring physical plausibility. The deterministic loss $L _ { d }$ consists of two main parts. The first part focuses on data fitting using the Charbonnier loss, which is effective in handling outliers:

$$
\mathcal { L } _ { d } = \sqrt { u ^ { * } ( s _ { t } , q _ { \phi } ) - p _ { t _ { 2 } } ^ { 2 } + \delta ^ { 2 } }  0 ,
$$

where $\delta$ is empirically set to $1 0 ^ { - 3 }$ and $J _ { i }$ represents the physical constraints, such as temperature and geopotential height, and $\omega _ { i }$ are the corresponding weights. After obtaining the initial high-resolution prediction $\overline { { \mathbf { p } } } _ { 0 : T }$ , we model the residuals between he prediction nd the roun truth usi diffsin modelThismodel srainedus denoising loss function $L _ { r }$ designed to iteratively predict and correct the residual errors. The final form of this denoising loss as derived from the existing literature (Croitoru et al., 2023; Ling et al., 2024), is:

$$
\begin{array} { r } { \mathcal { L } _ { \boldsymbol { r } } = \mathbb { E } _ { ( r _ { i } , r _ { i - 1 } ) \sim \boldsymbol { r } , t , \epsilon \sim \mathcal { N } ( 0 , I ) } ~ \| \epsilon - \epsilon _ { \theta _ { 2 } } \big ( r _ { i } ^ { t } , r _ { i - 1 } ^ { t } , t \big ) \| _ { 2 } ^ { 2 } \to 0 , } \end{array}
$$

where $\epsilon _ { \theta _ { 2 } }$ is the denoising function, $r _ { i } ^ { t }$ represents the $t \cdot$ -th state of the residual, and $r _ { i - 1 } ^ { t }$ is the previous frame's predicted residual. The deterministic path ensures physical consistency and vertical structure, whereas the iranptre alain eial ersThel etuctutu by $\hat { \boldsymbol { p } } _ { t } + \hat { \boldsymbol { r } } _ { t }$ (see Figure 3). The total loss function $\mathcal { L }$ used to train the model combines these components, balancing deterministic downscaling and residual refinement:

$$
\begin{array} { r } { \mathcal { L } = \mathcal { L } _ { d } + \mathcal { L } _ { r } + \mu \mathcal { L } _ { p } , } \end{array}
$$

where $\mathcal { L } _ { d }$ is the deterministic loss, $\scriptstyle { \mathcal { L } } _ { r }$ is the residual denoising loss, $\mathcal { L } _ { p }$ is the physics-based loss, and $\beta$ controls the relative mportance  the physic-informe component. The model is trained end-to-end, esuring that both the initial downscaling and the residual correction processes are optimized to produce the final high-resolution temperature field.

# 3.3. Integration of Physics Priors in 3D-UNet

Our framework integrates a 3D U-Net architecture with multiple physics-informed priors to enhance the downscaling accuracy of atmospheric temperature fields across different layers as shown in Figure 4. The 3D U-Net serves as the backbone of the model to capture spatial and temporal relationships in multidimensional meteorological data.

The 3D U-Net architecture used in our model consists of an encoding path and a decoding path, each with four resolution levels. In the encoding path, each layer includes two $3 \times 3 \times 3$ convolutional operations followed by a ReLU activation layer, and then a $2 \times 2 \times 2$ max-pooling layer with a stride of 2 in all directions. This couration reduces he spatial reoluion whilceasi he depth eatuemapsallown the etwrt cap ome palieareThedei ators hei pat but everaye art with a transposed convolution (deconvolution) layer with a stride of 2, followed by two $3 \times 3 \times 3$ convolutions, each paired with a ReLU activation layer. Batch normalization is applied before each ReLU activation to stabilize the training process and improve convergence. This setup allows the model to effectively reconstruct fine-scale details from coarse input data, leveraging hierarchical features extracted during encoding.

![](images/0e83c56d0f79b9cb519ca583cf049e9517800547d8d813dcc26e50579017d1c1.jpg)  
Figure 4. Schematic of the denoising 3D U-Net model integrating diffusion priors. Priors ${ \bf q } _ { \phi }$ include elevation and physics-informed feature combinations are integrated using zero convolution to enhance feature fusion with the temperature field for high-resolution inference.

To further enhance the robustness and accuracy of our downscaling model, we incorporate multiple physical priors directly derived from the fundamental temperature variation equation. These priors are critical for accurately modeling the complex, nonlinear interactions of atmospheric elements that influence temperature changes. The temperature variation equation is given by:

$$
\frac { { \partial { T } } } { { \partial t } } + { \bf { u } } \cdot \nabla { T } = - w \frac { { \partial p } } { { \partial z } } + L _ { v } \frac { { D q } } { { D t } } + \kappa \frac { { \nabla ^ { 2 } } { T } } { { \rho { c _ { p } } } } ,
$$

where $T$ is the temperature, $\mathbf { u }$ is the horizontal wind vector, $w$ is the vertical velocity, $p$ is the pressure, $L _ { \nu }$ is the latent heat of vapourization, $q$ is the specific humidity, $\kappa$ is the thermal conductivity, $\rho$ is the air density, and $c _ { p }$ is the specific heat at constant pressure. To capture the dynamics represented by this equation, our model incorporates four diffusion prior factors: (a) Advection Term $( { \bf u } \cdot \nabla T )$ : This term represents the horizontal spatial distribution of temperature changes driven by wind patterns. (b) Latent Heat Release $\mathbf { T e r m } ( L _ { \nu } \frac { D q } { D t } )$ This ter models the energy exchanedue phasechange  water, uc  condensation n evaporation Ilets the interactin between vertica velocity and relative humidity, whic significantl impacts temperature changes $\begin{array} { r } { \biggl ( \frac { T } { \gamma } ( \nabla \cdot \mathbf { u } ) \biggr ) ; } \end{array}$ Considering that c $- w \frac { \partial p } { \partial z }$ with $\begin{array} { r } { \frac { T } { \gamma } ( \nabla \cdot \mathbf { u } ) } \end{array}$ whic describes the temperature changes due to the compression or expansion of air parcels. (d) Vertical Motion and Pressure Gradient Term $\begin{array} { r } { \Big ( ( \zeta + f _ { 0 } ) \frac { \partial w } { \partial z } \Big ) ; } \end{array}$ $\kappa \frac { \nabla ^ { 2 } T } { \rho c _ { p } }$ as $\left( \zeta + f _ { 0 } \right) \frac { \partial w } { \partial z }$ which includes effects of vorticity $\zeta$ and the Coriolis parameter $f _ { 0 }$ and thus are essential for understanding the vertical distribution of temperature in the presence o rotating lows and atmospheric waves. These priors areintegrated into the 3D U-Ne architecture through a"zero convolution"technique, which blends them with the standard UNet features. This integration is formalized in the model as:

$$
\hat { \bf m } = { \bf m } + \mathcal { Z } \big ( { \bf q } _ { s } \big ) ,
$$

where m represents the standard U-Net feature map, and $\mathcal { Z } ( \mathbf { q } _ { s } )$ is the skipped feature map carrying the priors calclatefromatospheriynamics.Figureilustrates heatmospherivariables use s cmponent u factors for downscaling on 1 January 2020.

# 3.4. Physics-Informed Loss Functions in Deterministic Modeling

In atmospheridownscaling, accurately capturing the intricate physical interactions betweenatmosphericvariables is essential for producing reliable predictions. Traditional loss functions, such as MSE, often fail to encapsulate theunderlying physical principles that gover atmospher proceses, ladingtomodels that may atutcysilaliTes  hys hat atmospheric dynamics and thermodynamics directly into the model training process enhancing the physical consistency of the predictions.

There ceto hiha e close to the observed data defined as $\mathcal { L } _ { d } + \mathcal { L } _ { r }$ (mentioned in Section 3.2). This loss serves as the training foundation ensuring basi fidelity to observed atmospheric elds.To enforce physical realism, we introduce a static stability loss $\mathcal { L } _ { \mathrm { s t a t i c } }$ , which plays a crucial role in maintaining the vertical stability of the atmosphere. This loss compares the predicted and observed geopotential heights, $\mathbf { z } _ { \mathrm { p r e d } }$ and $\mathbf { z } _ { \mathrm { o b s } }$ , ensuring that the predicted vertica temperature profiles are consistent with stable atmospheric stratification:

![](images/1a2ee5a2ade6f6289f646ea28fee150382d3adab7535ab635c5b2fd684d2f49e.jpg)  
$5 0 0 \mathrm { h P a }$ , respectively (in Kelvin) (d) Presents wind speed at $8 5 0 \mathrm { h P a }$ (in $\mathrm { m } / \mathrm { s } ,$ . (e) Shows geopotential height at $8 5 0 \mathrm { h P a }$ (in meters). (f) Maps relative humidity at $8 5 0 \mathrm { h P a }$ (in percentage). (g) Depicts vertical velocity at $8 5 0 \ \mathrm { h P a }$ (in $\mathrm { P a } / \mathrm { s }$ . (h) Ilustrates the coupled temperature and humidity field at $8 5 0 \ \mathrm { h P a }$ (in Kelvin $\%$ ).

$$
\mathcal { L } _ { \mathrm { s t a t i c } } = \frac { 1 } { N } \sum _ { i = 1 } ^ { N } { ( \mathbf { z } _ { \mathrm { o b s } , i } - \mathbf { z } _ { \mathrm { p r e d } , i } ) ^ { 2 } } ,
$$

where $\begin{array} { r } { \mathbf { z } _ { \mathrm { p r e d } } = R \cdot T _ { \mathrm { a v g } } \cdot \log \Bigl ( \frac { \mathbf { p } _ { 0 } } { \mathbf { p } _ { 1 } } \Bigr ) , } \end{array}$ with $R$ being th sec s $T _ { \mathrm { a v g } }$ is the average temperature between two pressure levels, and ${ \bf p } _ { 0 }$ and $\mathbf { p } _ { 1 }$ are the respective pressures. This loss is vital for ensuring that the model ceh eatu poenialhe iil  eeenthey and stratification correctly. The gradient loss $c _ { \mathrm { g r a d } }$ is another essential component, designed to ensure that the spaal tmperature radientsn themode predictions alg wit those i the servations. The radient os is formulated as

$$
\mathcal { L } _ { \mathrm { g r a d } } = \frac { 1 } { N } { \sum _ { i = 1 } ^ { N } { ( \nabla T _ { \mathrm { o b s } , i } - \nabla T _ { \mathrm { p r e d } , i } ) ^ { 2 } } } ,
$$

where $\nabla T _ { \mathrm { o b s } , i }$ and $\boldsymbol { \nabla } T _ { \mathrm { p r e d } , i }$ represent the temperature gradients in the observed and predicted fields, respectively. By minimizing this loss, the model is encouraged to replicate the observed temperature distribution patterns, hiccilorcra weat restiFialyuc  pratuuiy oupo $\mathcal { L } _ { \mathrm { t e m p \_ h u m i d i t y } }$ , which captures the interaction between temperature and humidity gradients. This loss is crucial for modeigmoisture transport and latent heat release processes that reundamental t cloud ormation nd precipitation expressed as

$$
\mathcal { L } _ { \mathrm { c o u p l i n g } } = \frac { 1 } { N } { \sum _ { i = 1 } ^ { N } { \left( \nabla T _ { \mathrm { o b s } , i } \cdot \nabla r _ { \mathrm { o b s } , i } - \nabla T _ { \mathrm { p r e d } , i } \cdot \nabla r _ { \mathrm { p r e d } , i } \right) ^ { 2 } } } ,
$$

where $\nabla q$ represents the gradient of specific humidity. This coupling loss ensures that the model captures the thermodynamic interactions between temperature and moisture, which are essential for predicting atmospheric

![](images/b8a8e0a4145d07cdb8e5b75faa4333314058a73d6e78d81c53ceeb840b50a9f9.jpg)  
.

phenomena such as convection an precipitation. The total loss function used to train the modelntegrates the components, balancing data fidelity with physical consistency

$$
\begin{array} { r } { \mathcal { L } _ { \mathrm { t o t a l } } = \mathcal { L } _ { d } + \alpha \mathcal { L } _ { \mathrm { s t a t i c } } + \beta \mathcal { L } _ { \mathrm { g r a d } } + \gamma \mathcal { L } _ { \mathrm { t e m p \_ h u m i d i t y } } , } \end{array}
$$

where $\alpha , \beta$ , and $\gamma$ are hyperparameters that control the relative importance of each loss component. As illustrated in Figure , these hysiore onctins collectivel ide hemode tprou preicon that  o only close to the observed data but also adhere to the fundamental principles of atmospheric physics.

# Results Analysis

All experiments were conducted in a controlled environment using Ubuntu with four NVIDIA A100 GPUs to ensur computational efficiency and consistency. The input data consist of sequential temperaturefields at a $2 ^ { \circ } \times 2 ^ { \circ }$ resolution, spanning nine consecutive time steps, with the goal of downscaling to a finer $0 . 2 5 ^ { \circ } \times 0 . 2 5 ^ { \circ }$ resolution. For training, we used 7,792 samples from the years 20112018 with each sample representing 9 consecutive hours of temperature field data. For testing, we used 1,494 sets of 9-hr data from 2019 to 2020. Inially we corected the static stabily oss usi historial data t unt orbiass hat mayarirom simplified assumptions in the physics-informed loss functions. Comparative experiments were then performed to evaluate our framework against established methods, including the EDSR-GAN model (Lim et al., 2017), widely used in image super-resolution tasks and the traditional bicubcinterpolation methodAdditionally, ablation stui weecnducte tassess th fetivenes  difrent coonent ur mode, su as heclus vertical relatinships, physical priors, and the diffusion model architecture, in enhancing downscaling accuay.

# 4.1. Bias Correction in Physics-Informed Loss Function With Historical Data

Idealizsstnsherenphyi-ioeosncons antdubias partcuar wheei tunt or all-calaatins nd al proeesThisuebecme vident thestaabilyss, whic is crucial ormaintainingrealistivertical temperature proiles across different atmospheric layers. To adres these biases, we implemented a systematic correction process using historical data fields from aregion spanning $2 0 \mathrm { { } ^ { \circ } N }$ to $4 5 \mathrm { { ^ \circ N } }$ latitude and $1 0 0 ^ { \circ } \mathrm { E }$ to $1 2 5 ^ { \circ } \mathrm { E }$ longitude. This correction process begins by analyzing the residuals between observed and predicted geopotential heights at different pressure levels (500, 700, and $8 5 0 \mathrm { h P a }$ . Figure 7 presents the comparison of geopotential heights and biases at these levels on 1 January 2020. P  nol pn anse geopotential differences between $8 5 0 { - } 7 0 0 ~ \mathrm { h P a }$ , $7 0 0 { - } 5 0 0 \ \mathrm { h P a }$ ,and $8 5 0 { - } 5 0 0 ~ \mathrm { h P a }$ , respectively. The average geopotential height observed on this date across the three levels was approximately $5 , 6 1 0 . 9 \mathrm { ~ m ~ }$ at $5 0 0 \ \mathrm { h P a }$ $3 , 1 0 4 . 1 \mathrm { ~ m ~ }$ at $7 0 0 \mathrm { h P a }$ , and $1 , 5 4 9 . 1 \mathrm { ~ m ~ }$ at $8 5 0 \mathrm { h P a }$ .

![](images/206f0099fd5e0977af72a27f270bcaf70e16566e4020dc33b9815bb955765aac.jpg)  
geopotential heights (m) at 500, 700, and $8 5 0 \ \mathrm { h P a }$ respectively, whereas (b, d, f) display corresponding height biases.

The initial bias, calculated as the mean difference between the observed and predicted geopotential heights, was found to be $- 1 5 4 . 7 \mathrm { ~ m ~ }$ at the $7 0 0 { - } 5 0 0 ~ \mathrm { h P a }$ layer, $- 4 8 . 4 \mathrm { ~ m ~ }$ at the $8 5 0 { - } 7 0 0 ~ \mathrm { h P a }$ layer, and $- 3 4 2 . 1 \mathrm { ~ m ~ }$ at the $8 5 0 { - } 5 0 0 ~ \mathrm { h P a }$ layer. These biases suggest a systematic underestimation by the model, which could distort the verleTatla inohe stat stabiliy osnction.The corected loss no adjusts he predicte geopotential height by sutracting the mean bias rom thebserved values before computi theloss. This adustmen efectively reduces the average bia as evidenced by the iprovedalignment of the corrected geopotential heights with the observed dat (Figure panes b,  . The pac  this bas corecionon the teperatue downscaling result is illustated n Figure whic compares he teperature il before nd ter bas corction across the ree athericayers.The let colu (panels a, c,)shows the results with bias correction, whereas therht uTe accompanying bar charts show the cumulative absolute error.

Without bias correction, the average temperature deviation was 0.650, 0.553, and $0 . 4 4 9 \mathrm { K }$ for the 850, 700, and $5 0 0 \mathrm { h P a }$ layers, respectively. After bias correction, these deviations were reduced to 0.627, 0.539, and $0 . 4 4 1 \mathrm { ~ K ~ }$ representing an improvement of approximately $3 . 5 3 \%$ across the layers. Further analysis of the bias over time, as showFu vel alantl vtnshe a eo1 The imenalydicate hat ases encesduritonts keyumore temperature gradients and dynamic processes in the atmosphere during this period. On average, the anomaly fluctuated between $- 8 0 \mathrm { m }$ in summer and $+ 1 0 0 \mathrm { m }$ in winter at $5 0 0 { - } 7 0 0 \mathrm { h P a }$ with a gradual increase in bias during the colder months of each year. This pattern suggests that the model's performance may vary seasonally necessitating continuous bias correction to maintain accuracy.

![](images/8e6e4d7fa66f5c981c94ec98242cebd0dab251552310369c25951d271f3de550.jpg)  
three pressure levels (850, 700, and $5 0 0 \mathrm { h P a }$ ). Columns (b, d, f) show results with bias correction; (a, c, e) are without. Each heat map is paired with quantitative error histograms along the top and right.

![](images/670a5323d8c368650ba79548ad6a0793c869df90f1fc5d8d18d17624299dab3a.jpg)  
bars indicating periods of positive anomaly and blue for negative overlaid with a smoothed trend line.

# 4.2. Performance Evaluation and Comparative Analysis

Our physics-informed approach explicitly incorporates atmospheric dynamics and thermodynamics, distinguishing it from the purely data-driven methods. Figure 10 presents the downscaling results for the $8 5 0 \ \mathrm { h P a }$ temperature field. The ground truth at $0 . 2 5 ^ { \circ }$ resolution, the input at $2 ^ { \circ }$ , and the downscaled outputs at $0 . 2 5 ^ { \circ }$ are shown. Our method demonstrated a superior ability to capture spatial variability particularly in regions with sificant tmperaturegadients, such aslonrontal boundari. Theaverage temperaturedifference betwe our downscaled results and the ground truth was $0 . 6 2 7 \mathrm { ~ K ~ }$ compared to $1 . 3 9 4 \mathrm { ~ K ~ }$ for bicubic interpolation and $0 . 8 5 0 \mathrm { K }$ for EDSR. This improvement is particularly evident in areas with sharp temperature transitions where our met bet prerv he ucur ndintensi hemperatur adint, rduhe artifacts seen in the other methods.

![](images/ae9313d7ada2277e55f2c8c7d9aa6497e17a98d087caed212056b387dab4e0db.jpg)  
Figure 10. Downscaling results of temperature fields.

Funalys ltatigvalat e pecrhreheevel0700, and $5 0 0 \mathrm { h P a }$ The left column in each row shows scatter plots comparing our downscaled results to high-resolution observations with $R ^ { 2 }$ values of 0.976, 0.979, and 0.984 for the 850, 700, and $5 0 0 \mathrm { h P a }$ levels, respectively. These values indicate strong correlation andminimal bias inour predictions with slopes close to1.00,demonstrati that our method acuratey reproduces both the ean and varabilityo the temperaturels. In contrast, the middle column presents results for bicubic interpolation, which, while achieving $R ^ { 2 }$ values above 0.995, showed le precision  capturing finer details particularyn regions wih steep temperature radients.The slopein these cases were slightly closer to 1.00, but the method introduced more significant smoothing particularly evident in the scatter plots where data points cluster more tightly, indicating a loss of detailed structure

The right column in Figure 11 displays Gaussian kernel density estimate (KDE) contours, comparing the differences between our method and bicubicdownscalin. The contours reveal that although bicubiinterpolation pe deqaeleinsr wi inshvbily artiularhe upper troposphere (700 and $5 0 0 \ \mathrm { h P a }$ levels). The KDE analysis shows that our method maintained better aligment with the observed distributions with fewer outliers and a more accurate representation of extreme value.From an atmospheric physi perspective, the superiority  ourmethod lesinit ability to eore physical consistency across downscaling iterations. This capability is crucial for accurately representing dynamically sigificant fatures such as frontal systems, jet streams, and convection zones, which ar ital for weather forecasting and climate modeling. Fo instance, in regions with sigificant temperature anomalies, such as near $4 0 \% \mathrm { \Omega }$ where strong midlatitude cyclones often form, our method consistently outperformed the GANbas techniques by preserving the intensiy anstructure the temperature gradients, which ar critial r understanding and predicting storm development.

# 4.3. Ablation Studies to Validate Model Components

To comprehensively assess the contributions of each component in our framework, we conducted a series of ablation experiments by systematically removing or altering specific modules. The goal was to evaluate the invidalnollecvact ystrantvetcsneiaifuiode the overal performance. The results are summarized in Figure 12a, which presents a Taylor diagram comparing different model configurations based on theircorrelation coefficients and normalized standard deviations against high-resolution observations. The full model, which incorporates all proposed components-including vertical input fields, customized physics-informed loss terms, and residual denoising-achieved the best performance with ai en ndanar rat.dat refdelie oserv data In contrast, thevarint label "Fitngwhic excludes ll physi-base constraits ano employs the data fitting loss (Charbonnier) resulted in a noticeable performance drop $_ { r = 0 . 8 7 0 }$ , $s = 0 . 9 9 8$ . This demstrateshat physi-orme oss ters playcritialro maitainiertialcnsistencyaneu overfitting to historical spatial patterns especially in thermodynamically active layers like $7 0 0 \mathrm { { h P a } }$ Additionally, weevaluate baselie conditial diffusin model labele"Singe variabe" whic receives ny single-yr temperature field as input $\mathrm { 8 5 0 h P a } )$ without any physics-guided loss or cross-layer coupling. This configuration represents minimal setupaligned withtraditonal conditional score-base diffusion modelng. Theresul hows further degradation in accuracy $( r = 0 . 8 7 1$ , $s = 0 . 9 6 6$ ), suggesting that both multivariate input composition and vertical structure integration sigificantly contribute to improving downscaling fidelity. The ResNet variant, whic replacesourptimized video super-resolution (OR) structure with standardresidualarchitecture also showed inferior performance $\prime = 0 . 8 8 2$ , $s = 0 . 9 7 1$ ), underscoring the importance of temporal dynamics and global attention mechanims. Furthermore, the variant "Single Layer", which utilizes temperature fields from only one pressure level $\mathrm { 8 5 0 h P a ) }$ while retaining the full loss function, performed slightly better $_ { r } = 0 . 8 9 6 )$ than the physics-free configurations but still worse than the full model.

Further insights are provided by Figure 12b, which compares the temperature distribution outcomes from different model configurations. The figure includes histograms of the $0 . 2 5 ^ { \circ }$ high-resolution observations and the $2 ^ { \circ }$ input data alongside the KDE curve for our downscaled results. The mean temperatures for the high-resolution observations, the $2 ^ { \circ }$ input, and the downscaled outputs were 273.2, 273.9, and $2 7 3 . 3 \mathrm { ~ K ~ }$ , respectively. The histogram of the high-resolution observations shows a sharper peak around the mean, reflecting the ine-cale temperature variations captured at $0 . 2 5 ^ { \circ }$ resolution. In contrast, the $2 ^ { \circ }$ input data exhibit a broader distribution, indiatndetailtheialcareolutindataOurwncalnmoelucesfulyar distribution as evidenced by the KDE curve, which aligns more closely with the high-resolution data than the input. The mean temperature of the downscaled results $( 2 7 3 . 3 \mathrm { K } )$ is much closer to the observed mean $( 2 7 3 . 2 \mathrm { K } )$ than the input data $( 2 7 3 . 9 \mathrm { K } )$ , demonstrating the model's ability to accurately reproduce the temperature field.

![](images/13f1a6371da71e232bdc1a05fed556611a079bc947562b936fb0100e4e921a91.jpg)  
Figure Evaluation of downscaling performance. The let column shows results rom the current study with $R ^ { 2 }$ and slope indicated. Middle column compares to

![](images/22af2618c0b783c12769901c50e580bb18272b08cd7375565eb34a15ef9c4a5f.jpg)  
demonstrate the spread and peak alignment.

# 5. Conclusion

This studyresses the ctil challenge curatelydownscalinatmospheriild particularly focu the integration o vertical ynamics and complex physical processes. The significanceof this work lies  s potential proveregional climate assesments and weatheorecasting by enhancing the spatial and teral resolution of atmospheric models.

Weevelopedownscliprach that integratesmultilyemopherinputs, uch astemperatuels 500, 700, and $8 5 0 \mathrm { h P a }$ , and dynamic features including temperature advection, vertical velocity interactions with relativehumidity and the efect o air copression and expansio.Theeiputs are crucial or captur the complex interactions within the atmosphere. Our model utilizes a 3D U-Net architecture within a diffusion framework, which efectively processes these multidimensional inputs while maintaining physical consistency. Theinteratiut hysiorme os uncions ua atabiliy os ndtperatuy coupling los, ensures that the downscaled outputs adhere to fundamental atmospheric principles, enhancing the model's predictive accuracy. Experimental results demonstrate the superiority of our method over traditional techniques, for example, the mean temperature difference between our downscaled results and high-resolution observations was reduced to $0 . 6 2 7 \mathrm { ~ K ~ }$ compared to $1 . 3 9 4 \mathrm { ~ K ~ }$ for bicubic interpolation. Additionally, our model achieved high correlation coefficients across different atmospheric layers with $R ^ { 2 }$ values of 0.976 at $8 5 0 \ \mathrm { h P a }$ 0.979 at $7 0 0 \ \mathrm { h P a }$ , and 0.984 at $5 0 0 \ \mathrm { h P a }$ . The ablation studies confirmed that each component of our model contributes sniicanty itoveral erformance with theull modelexhibitingthe cosest match to served data.

Future work will focus  extending this aproach ticorporate ditinal atmospheriariables,such s wind speed and pressure gradients, and exploring the application o this model to larger spatial and temporalscales. Additionally we aim to refine the diffusion ramework and 3D U-Net architecture tofurther mprove the resolution and accuracy of downscaled outputs, ultimately enhancing their utilityin operational forecasting and climate research.

# Data Availability Statement

All data necessary to reproduce the results of this work can be downloaded at Hersbach et al. (2023). Sample codes for model training are available on GitHub (https://github.com/GeoSciLab/Diff).

# Acknowledgments

This research was funded by the National Natural Science Foundation of China (Grant 42075139, U2242201, 42105146, 41305138), the China Postdoctoral Science Foundation (Grant 2017M621700), and Hunan Province Natural Science Foundation (Grant 2021JC0009, 2021JJ30773).

# References

Journal of Geophysical Research: Atmospheres, 125(11), e2019JD032166. https://doi.org/10.1029/2019jd032166   
p   
culd rggermultipl cimatepi points.Science,377(6611, eabn7950htts:/doi.org10.1126/scnce.b950   
03271-8   
feei10/0.0   
e downscaling. Geoscientific Model Development, 13(4), 21092124. https://doi.org/10.5194/gmd-13-2109-2020 the world's freshwater fishes. NatureCommunications, 12(1), 1701.htps://doi.org/10.1038/s41467-021-21655-w interpolation. Theoretical andApplied Climatology, 155(3), 17771792. https://doi.org/10.1007/s00704-023-04725-5   
C   
Machine Intelligence, 45(9), 1085010869. https://doi.org/10.1109/tpami.2023.3261988 kilometer-scale. Science China Earth Sciences, 65(12), 22372247. https://doi.org/10.1007/s11430-022-9968-4   
10.1103/revmodphys.92.035002   
aCehaatto10.8.   
H of the Royal Meteorological Society, 146(730), 19992049. https://doi.org/10.1002/qj.3803   
H P..  . neraivacieleariNatuMachineIntelligenc,7(3), 3637.https://doi.g10.1038/42256-25-09805   
H downscaling. Earth's Future, 11(3), e2022EF003291. htps://doi.org/10.1029/2022ef003291   
I Southeast Asia. Atmospheric Research, 254, 105525. https://doi.org/10.1016/j.atmosres.2021.105525   
e https://doi.org/10.1007/s10668-022-02530-0   
Physics, 3(6), 422440. https://doi.org/10.1038/s42254-021-00314-5   
B, 35, 2359323606.   
e/   
EURO-CORDEX ensemble. Climate Dynamics, 56(7), 24872508. hps://doi.org/10.1007/s00382-020-05600-z   
L X  Y. Environment, 916, 170251. https://doi.org/10.1016/j.scitotenv.2024.170251 the IEEE conference on computer vision and pattern recognition workshops.   
L climate econstruction. pj Climate and Atospheri Science, 7(1), 131. https://doi.org/10.1038/s41612-024-00679-1   
station observations at kilometer scales. ArXiv, abs/2406.16947.   
ahewncalinations EarandEnvet, 61, 12.https:/doi.r/10.1038/3247-25-202-5 navigation theCanadiArctNatuClmateChange, 11(8), 679https:/doi.rg10.1038/s1558--1087- 125(3), e2019JE006192. https://doi.org/10.1029/2019je006192   
S. CIP C  A Letters, 49(6), e2022GL097716. https://doi.org/10.1029/2022gl097716 0. 3171836   
Y   
S    .N resolution. In Proceedings of the AAAI conference on artificial intelligence. org/10.5194/acp-20-3713-2020 isprsjprs.2023.12.011 org/10.1126/science.abk0063   
T scaling. Atmospheric Research, 235, 104785. https://doi.org/10.1016/j.atmosres.2019.104785   
and data mining.   
Research, 57(4), e2020WR029308. https://doi.org/10.1029/2020wr029308   
adaptation. Earth and Space Science, 11(7), e2023EA003197. https://doi.org/10.1029/2023ea003197   
Proceedings of the IEEE/CVF conference on computer vision and pattern recognition.   
Xu.   H 1007/s13351-021-0023-4   
Y P Transctionson MultieiaCoputing Comications, andApplications, 205), 13.https:/doi.org/10.11/360346 function. Geodesy and Geodynamics, 16(1), 6774. https://doi.org/10.1016/j.geog.2024.06.002 microwave radiometer. Atmospheric Research, 232, 104678. https://doi.org/10.1016/j.atmosres.2019.104678 dinsGn Ss  /oi10.19/.0255 Mediterranean and Middle East. Reviews of Geophysics, 60(3), e2021RG000762. https://doi.org10.1029/2021rg000762