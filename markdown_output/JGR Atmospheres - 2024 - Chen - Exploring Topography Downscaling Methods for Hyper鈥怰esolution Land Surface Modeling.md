# JGR Atmospheres

# RESEARCH ARTICLE

10.1029/2024JD041338

# Key Points:

• A downscaling framework for atmospheric forcing based on topography-adjusted methods and automated machine learning is developed The downscaled forcing offers better estimates of atmospheric conditions in terms of accuracy, magnitude, and spatial detailed features The CoLM driven by the downscaled forcing significantly improved the simulation of water and energy variables over complex terrain areas

# Supporting Information:

Supporting Information may be found in the online version of this article.

# Correspondence to:

L. Li, lilu83@mail.sysu.edu.cn

# Citation:

Chen, S., Li, L., Wei, Z., Wei, N., Zhang Y., Zhang, S., et al. (2024). Exploring topography downscaling methods for hyper-resolution land surface modeling. Journal of Geophysical Research: Atmospheres, 129, e2024JD041338. https://doi.org/10.1029/2024JD041338

Received 9 APR 2024   
Accepted 18 SEP 2024

# Author Contributions:

Conceptualization: Lu Li, Yongjiu Dai   
Investigation: Sisi Chen, Lu Li   
Methodology: Sisi Chen, Lu Li,   
Zhongwang Wei, Shupeng Zhang,   
Hua Yuan, Yongjiu Dai   
Software: Sisi Chen, Lu Li, Yongjiu Dai   
Supervision: Yongjiu Dai   
Validation: Sisi Chen, Lu Li,   
Zhongwang Wei   
Visualization: Sisi Chen   
Writing  original draft: Sisi Chen, Lu Li   
Writing  review & editing: Lu Li,   
Zhongwang Wei, Nan Wei,   
Yonggen Zhang, Wei Shangguan,   
Shulei Zhang, Qingliang Li, Yongjiu Dai

$\circledcirc$ 2024 The Author(s). This is an open access article under the terms of the Creative Commons Attribution-NonCommercial License, which permits use, distribution and reproduction in any medium, provided the original work is properly cited and is not used for commercial purposes.

# Exploring Topography Downscaling Methods for Hyper-Resolution Land Surface Modeling

Sisi Chen1,2, $\mathbf { L u L i } ^ { 1 , 2 } \left( \mathbb { D } \right)$ , Zhongwang Wei1, , Nan Wei1, , Yonggen Zhan3 $\textcircled{1}$ , Shupeng Zhang1,2, Hua $\mathbf { Y } \mathbf { u a n } ^ { 1 , 2 } \mathbf { \textcircled { 1 } }$ ,Wei Shangguan1,, Shulei Zhang1,  Qingliang $\mathbf { L i ^ { 4 } } \oplus$ , and Yongjiu Dai1,2

1ol Atmospheri Sciences, Sun at-sen Universiy, Guanzhou,China, Southe Marine Science nd Eng Guandong Laboratory Zhuhai), Guangdong rovinceKey Laboratory or Climate Changeand Natural DisasterStudies, Z or arT China, 4College of Computer Science and Technology, Changchun Normal University, Changchun, China

Abstract Hyper-resolution land surface modeling provides an unprecedented opportunity to simulate locally relevant water and energy cycles. However, the available meteorological forcing data is often insufficient to fulfillthe requirements of hyper-resolution modeling. Here, we developed a comprehensive downscaling framework based on topography-adjusted methods and automated machine learning (AutoML). With this framework, a $9 0 \mathrm { m }$ and hourly atmospheric forcing data set was developed from ERA5 data at a $0 . 2 5 ^ { \circ }$ resolution, and the Common Land Model (CoLM) was then forced with the developed forcing data over two complex terrain regions (the Heihe River Basin and Upper Colorado River Basin). We systematically evaluated the downscaled forcing and the CoLM outputs against both in situ observations and gridded data. The groundbased validation results suggested consistent improvements for all downscaled forcing variables with mean RMSE improved by $6 . 3 6 2 \% - 9 5 . 8 6 \%$ . The downscaled forcings, which incorporated detailed topographic featue eprovenittathiiparable peorncha ral reanalysis forcing data. The downscaled forcing driving the CoLM model showed comparable or better skills in smlat waterannerux,  veri by suvliations.Theyperesoluti smulatins pro a detailed and more reasonable description of land surface processes and attained similar spatial patterns and magnitudes with high-resolution land surface data, especially over highly elevated areas.Additionally, this study highlighted the benefits of using mountain radiation theory-based shortwave radiation downscaling models and AutoML-assisted precipitation downscaling models. These findings emphasized the significance of integrating topography-based downscaling methods for hillslope-scale simulations.

Plain Language Summary High-resolution atmospheric forcing data is required for accurate hyperrenHowevlo spatial resolution. In this study, we developed a downscaling framework that employs physical realism eqations and machine learning to account for the impact of topography on atmosphericconditions. We tested the framework using the Heihe River Basin and Upper Colorado River Basin as examples and found that the downscaled forcing provided more realistic representations than those from the coarse-resolution data. The downscaled forcing-based hyper-resolution simulation captured topographic heterogeneity and improved water and energy variable simulations. These findings emphasize the efficacy of the proposed topographic-based downscaling framework and offer a valuable way to enhance predictions over regions with complex terrain.

# .Introduction

Landsurface processes play animportant role in the climate system by influencing the exchange f watr, momentu, energy, andcarbon between land and atmosphere. However, the srong heterogeneity over land makes it difficult to accurately represent these processes in conventional large-scale land surface models (LSMs) (Clark e al, 2015To adress this challenge, the concept hyper-resolutin modeli whic aims to implement LSMs at $1 0 0 \mathrm { m }$ (for regions)— $. 1 \mathrm { k m }$ (for globe) resolution (E. F. Wood et al., 2011), has been proposed to incorporate more heterogeneous surface information (e., topography) and more sophisticated physical processes in LSMs. Hyperreoeul oaeaie heoula cat nd near  n sra . .Wo  al 01. The data e pecprvehe apa weather forecasting (Senatore et al., 2015), water management (Gibson et al., 2017), and hydrological process slas (Ko al., 019. As poteut by S  al. (015), hn the elu coul pri e aateepreentatio u-riproceses, andhus cilitatemoreealisproces-base mlations.ypereolutimodelis lsobeneicialreginalcmtmodels, feroretailrets nd preici for local management (E. F. Wood et al., 2011).

Despite these promising advancements, there are numerous challenges in developing a hyper-resolution modeling, such as the need for a more realistic representation of catchment scale water dynamics (Ji e al 2017, the develpment hig-resoluti land surface parameers (Singh e al., 2015), andaccomatn to the high-performance computing resources (E. F. Wood et al., 2011). Additionally, previous studies emphahae itsaccuray greaty determines the smulated spatiotemporal varations o land surfaceuxes and states, spe-Me lRou 0T l Hhe resolution of widely used meteorological forcing data typically ranges from approximately $0 . 1 ^ { \circ }$ to $0 . 5 ^ { \circ }$ , which is i ulfheq ype T, downscaling approaches have been developed over the past decades to refine the atmospheric variables with coarser resolution to the required fine resolution (Cosgrove et al., 2003; Fiddes & Gruber, 2014; Giorgi & Gutowski, 2015; Liston & Elder, 2006; Rouf et al., 2020; Tao & Barros, 2018). Broadly, downscaling methods could be categorized into dynamical and statistical downscaling (Gaur & Simonovic, 2018). Dynamic downscalng uses regional climate models to generatehigh-resolution cimateoutputs based on fundamental physical prses but i computatinally expensive at sub-kilomeer gris (Liston t al 9. On theother han atistical downscaling methods, which rely on empirical relationships between large-scale predictors and smallscale predictands, are relatively straightforward and computationally efficient compared to dynamical downscaling. These methods mainly utilized regression models, such as linear model (Huth, 2002), generalized additive model (Winstral et al., 2017), quantile mapping (QM) model (A. W. Wood et al., 2002) and recently widely usedmachine learning (ML) models including random forest (He et al., 2016), and feed-forward neural networks (Coulibaly et al., 2005). In recently years, with the development of Earth big data and deep learning models, various novel deep learning -based downscaling methods have been proposed, for example, convolutional neural network (C. Dong et al., 2015), deep residual networks (Lim et al., 2017), meta-transfer learning for zero-shot supe-resolution (Soh et al., 2020). The pros and cons of statistical downscaling methods were thoroughly discuss in previous classical review papers (Lanzante et al, 2018 Maraun, 2013; Y. Sun et al, 2024; Wilby & Dawson, 2013) However, this approach may lead to physically implausile results due to the lack of a physical bas, particular oru--sampl aplications Marau al 7 Furhermore, stablishi rbus itical relationships requires long-term and high-quality observational data, which is challenging to obtain for hillslope-scale downscaling.

Recently,topographidownscalinghas gainedpopularity for refiningatmosphericvariables (Karger et al., 2023; M l020Rou l020Te l020 Xue l 0The a l the smal-scaleeffects of topography-induced land surface heterogeneity on atmospheric variables, which primariusteran-baoa oespecualsletailntarealus through mechanistic equations. In contrast to conventional statistical downscaling methods, topographic downscaling methods demonstrate heightened physical realism without the need for observational data, while maintaining a comparable computational cost. Moreover, the significanceof accurately delineating the spatial variability of atmospheric variables becomes more pronounced with escalating topographic heterogeneity. This undercoresheperativeesityuntioradufe osphevariableresolution modeling. Several studies have explored the benefits of topography-based downscaling methods for hyper-resolution modeling. Rouf et al. (2020) developed a topography-based downscaling approach for atmospheric variables (including temperature, pressure, radiation, humidity) at $5 0 0 \mathrm { ~ m ~ }$ ,considering multiple topograhicr su  ll illati, sk stucin, castawi, nd oun s moratha native resolution data $( 1 2 . 5 \mathrm { k m } )$ as verified by the ground observations over Oklahoma. Rouf et al. (2021) applied this method to improve hyper-resolution simulations $( 5 0 0 ~ \mathrm { ~ m ~ } )$ of soil moisture using the Noah-Multiparameterization (Noah-MP) LSM, bringing modeled standard-normal deviates of both surface and root zone soil moisture closer to in situ observations. Xue et al. (2021) developed a hyper-resolution $( \sim 1 \ \mathrm { k m } )$ High Mountain Asia-Land Data Assimilation System, applying the above topography-based downscaling methods along with the Noah-MP LSM, evaluating the performance of the downscaled meteorological forcing and model os  sktpeature somosure dift calhasihe bene  usooapybased downscaling in complex terrain areas.

Topographic downscaling methods have demonstrated superior performance for certain atmospheric variables, u etue r eseaneaiHoweuhavhveota sucess rates in downscalingshortwave radiation and precipitation. Given that shortwave radiation and precipitation play dominant roles in land surface energy and water exchange, this study focuses on improving the downscaling methods of these crucial variables. Advanced topographic-based shortwave radiation downscaling models arebasnthe montai rdat theoryconsiderihe cobinefc  the el an sd terrais (Fiddes & Gruber, 2014; Karger e al. 023; Roufet al. 2020; Tao& Barros, 2018). In thesemodels, the shortwaveradiation is initially partitioneinto direc and diffuecomponents.The dire component i austed considering self- and cast-shadowing caused by the local slope and surrounding terrain, and the diffuse component is adjusted considering the visible sky portion caused by sky obstruction. The reflected component is generated base nthe duste drect n diffu components, albedo,and a tea coniuratnfact. The downscaled shortwave radiation is then obtained as the sum of these three components. These models have been proven to yield improved statistical metrics and offer more detailed topographic features compared to coarserelui data (Rou al 020; Xue al 021. It is note by previu sudie that he cast-shadow-typiclaehetalsoldian cearky di Hao al0 X.Zhanal 0. In some valley areas, the annual mean direct solar radiation flux can be reduced by more than $2 0 ~ \mathrm { W / m } ^ { 2 }$ after considering cast-shadowing effects (Huang et al, 2022; Y. L. Zhang et al., 2018). To account for this efect, p piy i hacout she (unshaded) or 0 (totally shaded) depending on whether the solarelevation angle (i.e, the angle between the a fromthejant pontwih themaxiuhainct the tar point). However, the hadowcorul beeden  o  e a ueaotoa ahe hag eu (nocast-hadow) without consideringthe spatil scale Moreover, the oversight becomes more pronounceas the spatial scal increases, potentialy leading tosignificant overestimation or underestimation biases o downscaled shortaveaiatonForale, previu sudsKargel 0Rou al 0utiiz inar haw factor to downscale shortwave radiation at a $5 0 0 \mathrm { ~ m ~ }$ (or coarser) spatial resolution, implying an unrealistic assumption that a mountain could completely cast shade over a region spanning $2 5 0 , 0 0 0 \mathrm { m } ^ { 2 }$ This oversight could poenalfe url cwnlhortavatherhouteatn surfacemodeling Therefore, there is a need to develop a downscaling model based on mountain radiation theory that integrates a resolution-dependent shadow factor to accurately account for cast-shadowing effects, thus reducing the bias caused by these effects.

Downscaling precipitation is challengingdue to it strong spatial and temporal variabilityVarius apprches have been developed to address this issue, including traditional methods such as bias correction and spatial downscaling (BCSD) methods (Xu & Wang, 2019), change factor of mean methods (Tabari et al., 2021), and MLbas appraches such as support vector machines (Tripathi et al, 200), rando fores (He et al, 2016; Leaa e al, 2022), and artifical neural networks (choof & Pryor, 2001. Recently, dee learnidownscaling metods have been proven superior to traditional ML methods due to their powerful abilities to learn spatiotemporal epreentatis (Harr  al0;Reihste al 1 Speciically cvolutia neural ner have been widely used and has achieved notable progress in downscaling precipitation (Damiani et al., 2024; Z. LLiu l .LiPal .LiShi  aTa l. Wan Wu, etal. 2021; Z. Wan, Zhan, e al. 021. However, most f these models are eterminisicmoels, and havenotablemitations suc s nderestimationextremevaluesand blury timations.Toaddress tee issues, advanced probabilisticdeep learning models have been introduced, including variational autoencoder (Har et al, 2022), enerative adversaral network Wan, Tain, e al 202;CWag, Wu, et al, 2021; Z. Wan, Zhan, et al., 2021), and diffusion models (Ling et al., 2024). While these studies have shown promising strengths and advantages, they still required sufficient observational data to be effective.

Another typeof statistical downscaling method is stochasticdownscaling, which uses information directly from the large-scale precipitation t eneratean ensembleo possiblestochasticrealizations  precipitatioels (Ferraris et al., 2003). An advantage of stochastic downscaling methods is that they do not require additional observations beyond the original precipitation (Terzago et al., 2018). This makes such methods directly applicable to areas whereobservational data is unavailable.A classical stochastic downscaling model is the Rainfall Filtered Autoregressive Model (RainFARM), which is based on the extrapolation of the coarse-scale Fourier power spectrum to small scales (Rebora et al., 2006). However, Terzago et al. (2018) indicated that the mmitatms tochaswcalthohabilnt raphi scales smaller than those resolved by theoriginal precipitation field. Therefore, while traditional stochastic downcaling methods can provide small-scale details, they are limited to producing the sametexture everywhere in the downscaled precipitation (Harris et al., 2022). To this end, Mei et al. (2020) developed a comprehensive precipitation downscaling model at $1 ~ \mathrm { k m }$ resolution across High Mountain Asia using random forest models. Their model incorporated orographic effects intosmal-scalefeatures through topographic-adjusted methods, demonstratin uperordownscalngability without requirditinalbservationaldata.Onenotableape is that M l. (020desea sbtey methodor elect predictor nd tuni e cucal hyperparaer (i.e., thenumber  trees) RF. This manually desigedownscal model rsulte i sgnifiantmprovents ovcoare-resolution reanalysis data, achievingcomparable perormance with high resolution satellitedata in precipitation accuracy and variability. However, such manually operations could lead to suboptimal choices due to idiosyncrasies or ad-hocness, resulting in low generalization and increased time costs (F. Wang, Tain, WWu .W Zha T  u an automated pipeline that reduces human intervention in complex ML workflows. Fortunately, the automated ML (AutoML)famework, whic timizes the tradeobetwetraigcost and errorvaluatn eable us to find the "best" model and coresponding hyperparameters more efficiently and accurately, with minimal human inervention (F. Wang, Tain, et al, 2021; C. Wang, Wu, et al, 2021; Z. Wang, Zhan, et al., 2021). Given its potential, the application of AutoML in the atmospheric science community holds great promise and utility. However, no studies have yet explored the benefits of this advanced tool for precipitation downscaling.

The main objective of this study is to develop a downscaling framework to improve the accuracy of hyperresolution land surface modeling over complex terrain regions. All atmospheric variables used to drive land surface model were topography-adjusted by the proposed framework. The downscaling framework builds upon these past studies and goes one step further by including several novelties focusing on two critical variables: shortwave radiation and precipitation. The downscaled shortwave radiation model was based on mountain radiation theory, incorporating key topographic fctors such as illumination angles, shadow factor, and sky view factor. In particular, weintroduced a resolution-dependent scheme tomitigate the pronounced bias observein mountain areas in previous downscaling studies. Moreover, we proposed an automated precipitation downscaling framework based on AutoML to enhance downscaling performance without the need for manual design and tuning processes. The proposed downscaling schemes were applied to downscale ERA5 data set (at $0 . 2 5 ^ { \circ } .$ ) to a hillslope-scale $( 9 0 ~ \mathrm { m } )$ across selected complex terrain regions. Subsequently, the downscaled forcing data were utilized to drive simulations of LSMs, aiming to achieve hyper-resolution land surface modeling ( $[ 1 0 0 \mathrm { ~ m ~ }$ for region) as outlined by E. F. Wood et al. (2011). It is noted that although achieving true hillslope-scale $\mathrm { 1 0 0 m }$ or finer silations is pivotalor expresin the fu ec o realisticopography onsal-scale land u processes (Singh et al., 2015), none of studies investigated the potential benefits of improving land surface modeling at such resolutions through downscaling atmospheric forcing data. We validated the downscaled metoological orci i surfacertemperature, srfe pressure, speciihumidity win speedownward shortwave radiation, downward longwave radiation, and precipitation) and the corresponding hyper-resolution LSMs simulations (i.e., soil moisture, soil temperature, land surface temperature, snow depth, net radiation, sensible and latent heat) against both in situ observations and high-quality gridded data.

The remainder of the paper isorganized asfollows: In Section 2 we described the study area, the data usein downscaling schemes. The development of the topography-based downscaling methods and experiment design were discussed in Section 3. Results and discussions were presented in Section 4 and Section 5, respectively. Finally, the conclusion was presented in Section 6.

# 2. Data

# 2.1. Data Used for Downscaling

ERA5 is the ECMWF's fifth generation reanalysis developed for representing the global climate and weather (Hersbach et al., 2020). ERA5 data set provides hourly data at a spatial resolution of $0 . 2 5 ^ { \circ } \times 0 . 2 5 ^ { \circ }$ from 1950 onwards and is widely used as meteorological forcing data to drive the simulation of land surface models (Albrgel et al 018). The ERA orcig fields used or downscaling include surface ir temperature, se dewpoint temperature, surface pressure, specifichumidity, total precipitation, downward longwave and shortwav radiaton, and win spee spann from2018 to 201 The geopotential heiht at surfae pressure vel in ERA5 data (divided by gravitational acceleration) and the Multi-Error-Removed Improved-Terrain (MERIT) digital elevation model (DEM) data at 3-arcsec resolution ( $\mathrm { \sim } 9 0 \mathrm { m }$ at the equator) (Yamazaki, Ikeshima, Tawatari, et al., 2017; Yamazaki, Ikeshima, Sosa, et al., 2017) were used to derive elevation at $0 . 2 5 ^ { \circ }$ and $9 0 \mathrm { m }$ resolution, respectively.Additionally, the ModerateResolution Imaging Spectroradiometer (MODIS) surfac albedo product (MCD43A3 Version 6.1) at a $5 0 0 \ \mathrm { m }$ resolution, including both black-sky and white-sky albedo, was used to downscale shortwave radiation.

![](images/7cc06148d82e118e419c93a56743a2cd629f15335e929ae58da60a330fd054a2.jpg)  
ur The elecesubmais f heUpper Colorado River Basn (a UCRB) and the HeiheRiver Basn , HRB). Locations of observational stations fromhe Global Historical Cimatology Network (GHCN), Local Climatological Data (LCD) and the Natural Resourcs Conservation Service NRCS) Snowpack Telemery (SNOTEL) observing network wre and snow depth mostly overlapping with precipitation stations.

# 2.2. Study Area and Validation Data

# 2.2.1. Study Domains

Two subdomains in the Upper Colorado River Basin (UCRB, Figure 1a) and the Heihe River Basin (HRB, Figure 1b) were selected as study areas due to their topographical diversity and significance for water mant.TheUCR  thosvalbas  e or Tran l 0. u e $( 1 0 0 ^ { \circ } { - } 1 0 2 ^ { \circ } \mathrm { E }$ $3 7 ^ { \circ } - 3 9 ^ { \circ } \mathrm { N } )$ is located in the eastern mountainous areas of the UCRB, with the terrain ranging from 1,500 to $4 { , } 3 0 0 \mathrm { m }$ (Figure 1a). The regions at high altitudes are cold and humid, and those at low altitudes are hot and dry. The annual cumulative precipitation was more than $5 0 0 \mathrm { m m }$ in mountainous areas, and less than $2 5 0 \mathrm { m m }$ ireas Mille al 01.The HR s he sare aniv basorw Chi the center of the Hexi Corridor. The upstream region of the HRB $\mathrm { ^ { 1 0 0 ^ { \circ } - 1 0 2 ^ { \circ } E } }$ $3 7 ^ { \circ } - 3 9 ^ { \circ } \mathrm { N }$ was chosen because the terrain over there varies drastically (Figure 1b), ranging from approximately 1,000 to $5 { , } 0 0 0 \mathrm { m }$ ,engendering sican heterogenei  thespatial distribution  meteorological orci. preipitation and shortwave radiation).

# 2.2.2. In Situ Observations

In the UCRB, the observational meteorological forcing and land state variables were obtained from the Global Historical Climatology Network (GHCN) (Menne et al., 2012), the Local Climatological Data (LCD), and the Natural Resources Conservation Service (NRCS) Snowpack Telemetry (SNOTEL). Table S1 presents all the sites use in the UCRB region, along with the variables provided by each site.We first collected 217 GHCN statns in the UCRB region and excluded those with less than 30 days (more than $9 5 \%$ missing value) of available samples during the 2-year validation period. We set a high threshold to retain more validated stations to ensure the shiu aoo aa weeusvliatnMoreve preue retue v humidity, and wind speed were collected from $1 2 \mathrm { L C D }$ stations. Soil moisture and soil temperature (5 and $2 0 \mathrm { c m }$ were collected from 13 SNOTEL stations and the data within frozen periods (i.e., soil temperature less than $0 ^ { \circ } \mathrm { C }$ were excluded in validation processes due to imprecise measurement in this period.

In the HRB, the observational data for atmospheric variables ( $2 \textrm { m }$ air temperature, $2 \textrm { m }$ dewpoint temperature, surface pressure, specific humidity, total precipitation and $1 0 ~ \mathrm { m }$ wind speed) and land variables (net radiation, sensible heat, latent heat, $4 \mathrm { { c m } }$ soil moisture, and $4 \mathrm { { c m } }$ soil temperature) were collected from four high mountain located sites (Jingyangling, Arou, Yakou, and Xiyinghe sites). These sites were provided by Heihe integrated oati network (Che et al 2019 X.Li et al 013; S. Liu e al 2018), and the ocatn f the ho staions are shown Figure , with the detailed descriptions shown nTablen Supporting Informatin

# 2.2.3. Regional Gridded Data

We further validated the spatial patterns of the downscaled meteorological forcing and CoLM outputs by several high-quality gridded data. A summary of the selected gridded products is listed in Table 3 in Supporting Information S2.

# 2.2.3.1. Meteorological Forcing Variables

Firstly, we validated the downscaling meteorological forcings using the Third Pole meteorological forcing data set (TPMFD) (https://doi.org/10.11888/Atmos.tpdc.300398) in the HRB region. This data set provides hourly data at a spatial resolution of $0 . 0 3 3 ^ { \circ }$ from 1979 to 2022. In this data set, $2 \textrm { m }$ air temperature, $2 \textrm { m }$ specific humidity, $1 0 \mathrm { m }$ wind speed, surface pressure, precipitation, and longwave radiation were generated by fusing longterm ERA5 reanalysis, short-term high-resolution Weather Research and Forecasting (WRF) model simulation, and in situ observations.

Additinally, wevalidated the shortwave radiation in the HRB throuh a state-o-the-art data set over East Asia (Letu et al., 2022). This data provides shortwave radiation at $1 0 \mathrm { - m i n }$ and $0 . 0 5 ^ { \circ }$ resolutions for East Asia-Pacific (EAP) region from 2016 to 2020 based on the Himawari-8 satellie through a topographic-correction model. Compared to the benchmark products of radiation, such as Clouds and the Earth's Radiant Energy System (CERES), ERA5, and the Global Land Surface Satellite (GLASS), the new produc stands out not only or its hih p Le  Boatvh, making them suitable for validating the topographic-based downscaling models.

# 2.2.3.2. Soil Moisture

The SMAP-HydroBlock data is a hyper-resolution satellite-based surface soil moisture product that combines NASA's Soil Moisture Active-Passive (SMAP) L3 Enhance product, hyper-resolution land surface modeling, raditivetranserodelin, ML, andin siu bservations.The at e covers hecntienalUnite State 30- $\textrm { m } 6$ -hourly resolution (20152019) and provides the top 5-cm surface soil moisture in the volumetric unit. We adopted the aggregated version (https://zenodo.org/records/5206725) at $1 { - } \mathrm { k m }$ and 6-hr resolution as validation data i the URCB region. It perorme substantially better than the current state-o-theart MAP products, including SMAP L3E products and the SMAP L4 data assimilation product (Vergopolan et al., 2021).

Th  )a  .LiLi LiPan i, Shi, et al., 2022) at daily and $1 \mathrm { k m }$ resolutions was used as validation data in the HRB region. The SMCI data was obtained by ML using ERA5-Land meteorological forcing data, leaf area index (LAI), land cover types, topography, and soil properties as covariates based on 1,648 station observations of 10 layers of soil moisture provided by the China Meteorological Administration (CMA). This data set generally showed advantages over other ridded soil moisture products, including ERA5-Land, SMAP-L4, and SoMo.ml (Z. Li, Liu, et al., 2022; W. Li, Pan, et al., 2022; Q. Li, Shi, et al., 2022).

# 2.2.3.3. Land Surface Temperature

The Land Surface Temperature/Emissivity Daily L3 Global 1 km SIN Grid Day (MOD21A1D) and Land Surfac Temperature/Emissivity Daily L3 Global 1 km SIN Grid Night (MOD21A1N) of MOD21 were used as reference data at a daily and $1 ~ \mathrm { k m }$ resolution. The MODIS Land Surface Temperature and Emissivity (MOD21) product uses a physics-based algorithm to dynamically retrieve both the land surface temperature and emissivity simultaneously for the three MODIS thermal infrared bands (bands 29, 31, and 32). Notably, this product addresses the documented cold bias of $3 { - } 5 \mathrm { \ K }$ observed in the MOD11 heritage split-window products over arid and semi-arid regions. It is noted that MoDIS data provided surface temperature at overpass time, making it unspron w moeupt dThere wepareelvra temperature between MODIS and model outputs, as done in previous downscaling studies (Xue et al., 2021), to mitigate the errors caused by discrepancies in time.

# 3. Materials and Methods

# 3.1. Downscaling Methods

Metlogilorrbeiclud raeratre r peatue r pee, specific humidity, downward longwave and shortwave radiation, wind speed, and precipitation were spatially downscaled from the original resolution $( 0 . 2 5 ^ { \circ } )$ to fine resolution $( 9 0 ~ \mathrm { m } )$ . The symbol of $\hat { * }$ denotes the downscaled variables. $\hat { Z }$ is the elevation derived at $9 0 ~ \mathrm { m }$ (MERIT Hydro data) and $Z$ is the elevation derived at $0 . 2 5 ^ { \circ }$ (ERA5 data). All coarse-resolution variables were bilinearly interpolated to match the downscaled resolution o $9 0 ~ \mathrm { m }$ and were applied the following downscaling schemes to adjust for topographic effects.

# 3.1.1. Surface Air Temperature, Pressure, Humidity, and Longwave Radiation

The downscaled surface air temperature $( \hat { T } _ { a } )$ and dew temperature $( \hat { T } _ { d } )$ were calculated by:

$$
\begin{array} { r l } & { \hat { T } _ { a } = T _ { a } + \Gamma _ { \mathrm { a } } \big ( \hat { Z } - Z \big ) } \\ & { } \\ & { \hat { T } _ { d } = T _ { d } + \Gamma _ { \mathrm { d } } \big ( \hat { Z } - Z \big ) } \end{array}
$$

where $\Gamma _ { \mathbf { a } }$ and $\Gamma _ { \mathbf { d } }$ are the dynamic lapse rates of surface air and dew temperature, respectively. Firstly, the elevation ana r n   or . Then, anergresin ode mployeestablish theeatinshi etween hetperatund ean, the cefficn detee as he lapse ateor he tart rid (Rou e al 00. Thenamic laps a were calculated at coarse grid, and bilinearly interpolated into $9 0 ~ \mathrm { m }$ grid.

Surf pressur  adjusted byhe downscaltemperatureusng the ydrostaequatin and the ideal as law (Cosgrove et al., 2003).

$$
\hat { P } = P \exp \left[ - \frac { g ( \hat { Z } - Z ) } { R \overline { { { T } } } } \right]
$$

where $R$ is the ideal gas constant, $g$ is the gravitational acceleration constant. $\overline { T }$ is the mean temperature of $\hat { T } _ { a }$ and $T _ { a }$ .

The downscaled speciiumidity is adjusted by the surface pressure and vapor presue $( \hat { E } )$ (Lawrence, 2005):

$$
\hat { q } = \frac { 0 . 6 2 2 \hat { E } } { \hat { P } - 0 . 3 7 8 \hat { E } }
$$

where $\hat { \boldsymbol E }$ is calculated by the dew temperature using Magnus formula:

$$
\hat { E } = C _ { 1 } \exp \left( \frac { C _ { 2 } \hat { T } _ { d } } { C _ { 3 } + \hat { T } _ { d } } \right)
$$

where $C _ { 1 } , C _ { 2 }$ ,and $C _ { 3 }$ are 611.21/611.15, 17.368/22.452, 238.88/272.55 for water/ice surface. To evaluate with the osvatins  avelativuityransor specumditelaivumiityquat Mei et al. (2020).

The downward longwave radiation is adjusted by the downscaled surface air temperatureand total emissivity, which is given by:

$$
\hat { L } = \hat { \varepsilon } \sigma \hat { T _ { a } } ^ { 4 } = ( \widehat { \varepsilon _ { c } } + \Delta \varepsilon ) \sigma \hat { T _ { a } } ^ { 4 }
$$

where the clear-sky emissivity in fine resolution $( \widehat { \varepsilon _ { c } } )$ is computed as Konzelmann et al. (1994) and Fiddes and Gruber (2014), and cloud-sky emissivity $( \Delta \varepsilon )$ is assumed keep constant at both coarse and fine resolution data:

$$
\widehat { \varepsilon _ { c } } = 0 . 2 3 + 0 . 4 3 \left( \frac { \hat { E } } { \hat { T } _ { a } } \right) ^ { \frac { 1 } { 5 . 7 } }
$$

$$
\Delta \varepsilon = \frac { L } { \sigma { T _ { a } } ^ { 4 } } - \varepsilon _ { c } = \frac { L } { \sigma { T _ { a } } ^ { 4 } } - \left( 0 . 2 3 + 0 . 4 3 \left( \frac { E } { T _ { a } } \right) ^ { \frac { 1 } { 5 . 7 } } \right)
$$

Notably, tooaphief weeierat ntodownscale logwave adiaion byutling ty adjusted air and dew temperatures.

# 3.1.2. Wind Speed

According to Liston and Elder (2006), surface wind speed is adjusted by two topographic factors, slope, and curvature:

$$
\hat { w } = \left( 1 + \xi _ { s } \omega _ { s } + \xi _ { c } \omega _ { c } \right) w
$$

where $\omega _ { c }$ is the curvature of the terrain and $\omega _ { s }$ is the slope o the terrain in the direction of the wind, calculated as:

$$
\omega _ { s } = \alpha \cos ( \theta - \beta )
$$

where $\theta$ is the wind direction. $\alpha , \beta$ are the slope and aspect of the terrain, respectively. $\xi _ { s }$ and $\xi _ { c }$ are the scale factors for the slope and curvature, and they are summed to 1. In this paper, $\xi _ { s }$ and $\xi _ { c }$ were assigned to optimized values, 0.58 and 0.42, which is derived by fitting the wind model to in situ wind observations (Liston & Elder, 2006).

The slope and aspect are calculated by the gradient of the elevation:

$$
\alpha = \arctan { \sqrt { \left( { \frac { \partial z } { \partial x } } \right) ^ { 2 } + \left( { \frac { \partial z } { \partial y } } \right) ^ { 2 } } }
$$

$$
\beta = \left\{ \begin{array} { l l } { \displaystyle { \frac { 3 } { 2 } } \pi - \arctan \left( { \frac { \partial z } { \partial y } } { \bigg / } { \frac { \partial z } { \partial x } } \right) , i f } & { \displaystyle { \frac { \partial z } { \partial x } } > 0 } \\ { \displaystyle { \frac { 1 } { 2 } } \pi - \arctan \left( { \frac { \partial z } { \partial y } } { \bigg / } { \frac { \partial z } { \partial x } } \right) , i f } & { \displaystyle { \frac { \partial z } { \partial x } } < 0 } \\ { \displaystyle { 0 , ~ i f } ~ { \frac { \partial z } { \partial x } } = 0 \mathrm { ~ a n d ~ } { \frac { \partial z } { \partial y } } < 0 } \\ { \displaystyle { \pi , ~ i f } ~ { \frac { \partial z } { \partial x } } = 0 \mathrm { ~ a n d ~ } { \frac { \partial z } { \partial y } } > 0 } \end{array} \right.
$$

$z _ { i j }$ $\frac { \partial z } { \partial x }$ $\frac { \partial z } { \partial y }$

$$
\begin{array} { r l } & { \cfrac { \partial z } { \partial x } = \cfrac { \left( z _ { i + 1 , j - 1 } + 2 z _ { i + 1 , j } + z _ { i + 1 , j + 1 } \right) - \left( \ z _ { i - 1 , j - 1 } + 2 z _ { i - 1 , j } + z _ { i - 1 , j + 1 } \right) } { 8 d x } } \\ & { \cfrac { \partial z } { \partial y } = \cfrac { \left( z _ { i + 1 , j - 1 } + 2 z _ { i , j - 1 } + z _ { i - 1 , j - 1 } \right) - \left( \ z _ { i + 1 , j + 1 } + 2 z _ { i , j + 1 } + z _ { i - 1 , j + 1 } \right) } { 8 d y } } \end{array}
$$

where $d x$ and $d y$ is the width and height of the target grid.

T rate erae ur Lisn :

$$
\omega _ { c } = \frac { 1 } { 8 } \Bigg ( \frac { z _ { i - 1 , j } + z _ { i + 1 , j } - 2 z _ { i , j } } { 2 d x } + \frac { z _ { i , j - 1 } + z _ { i , j + 1 } - 2 z _ { i , j } } { 2 d x } + \frac { z _ { i - 1 , j - 1 } + z _ { i + 1 , j + 1 } - 2 z _ { i , j } } { 2 \sqrt { 2 } d x } + \frac { z _ { i - 1 , j + 1 } + z _ { i - 1 , j - 1 } - 2 z _ { i , j } } { 2 \sqrt { 2 } d x } \Bigg )
$$

where the curvature is scaled to $[ - 0 . 5 , 0 . 5 ]$ over the selected domain (Liston & Elder, 2006).

# 3.1.3. Shortwave Radiation

The downward shortwave radiation was first split into direct $( S _ { b } )$ and diffuse $( S _ { d } )$ components and the proportion of diffuse radiation to total shortwave radiation $( k _ { d } )$ is calculated following the regression model proposed by Ruiz-Arias et al. (2010):

$$
k _ { d } = 0 . 9 5 2 + 1 . 0 4 1 \times \exp \left( - \exp \left( 2 . 3 - 4 . 7 0 2 k _ { t } \right) \right)
$$

where $k _ { t }$ is the clearness index defined by the ratio of the top-of-atmosphere and surface radiation.

Then, the topographic-adjusted scheme developed from mountain radiation theory is applied. The downscaled shortwave radiation consists of three components: the diffuse radiation $\widehat { S _ { d } }$ , the direct radiation $\widehat { S _ { b } }$ , and the radiation reflected by the nearby terrain $\widehat { S } _ { r }$ (Dozier & Frew, 1990; Dubayah & Rich, 1995; Rouf et al., 2020; Ruiz-Arias et al., 2010; Tao & Barros, 2018). These components are calculated as follow:

$\widehat { S } _ { b }$ u te $( \hat { \psi } )$ , local illumination $( \theta _ { i } )$ , and shadow factor (δ) (Fiddes & Gruber, 2014):

$$
\widehat { S _ { b } } = S _ { b } \hat { \psi } \cos \theta _ { i } \delta
$$

where $\hat { \psi }$ represents the attenuation of shortwave radiation due to differences in the optical path length resultin from the elevation difference between coarse- and fine-resolutions, and is calculated according to Rouf et al. (2020):

$$
\hat { \psi } = \exp \bigl ( k \bigl ( \hat { P } - P \bigr ) \bigr )
$$

where $k$ is the broadband attenuation coefficient defined as the top-o-atmosphere andsurface radiation difference over pressure difference (Sen Gupta & Tarboton, 2016).

The angle between a plane orthogonal to the sun's rays and the terrain (solar illumination angle $\theta _ { i }$ ), representing the effect of self-shadowed (Figure 2a), was calculated as follows:

$$
\cos \theta _ { i } = \sin \theta _ { z } \cos \alpha + \cos \theta _ { z } \sin \alpha \cos ( \varphi - \beta )
$$

where $\varphi$ is the solar azimuth angle, $\theta _ { z }$ is the solar elevation angle, $\alpha , \beta$ are slope and aspect, respectively (Equations 1114). The solar azimuth angle $\varphi$ and solar elevation angle $\theta _ { z }$ are calculated by:

$$
\sin \theta _ { z } = \cos \lambda \cos \mu \cos \varpi + \sin \lambda \sin \mu
$$

![](images/1947233bc55b1f6fc940df86339147588bde909c895d0697aee7d51ae6d5d26b.jpg)  
Figure 2. (a) Illustration of the terrain self-shadowing and cast-shadowing. $\theta _ { i }$ is illumination angle, $\theta _ { z }$ is solar elevation angle, $\theta _ { s }$ is topographic elevation angle, and $\delta$ is shadow factor; (b) The detailed description of solar elevation angle, and the maximum topographic elevation angle at given azimuth angle $( \theta _ { s , \varphi _ { k } } )$ used in shadow factor calculation scheme; (c) The detailed description of the developed resolution-dependent shadow factor calculation scheme. $\theta _ { 1 , \varphi _ { k } }$ and $\theta _ { 2 , \varphi _ { k } }$ are topographic elevation angles at the front and back boundary of the selectedgrid cell at give azimu angle, respecively. $d x$ is the spatial resolution.

$$
\cos \varphi = \frac { \cos \mu \cos \varpi - \sin \theta _ { z } \cos \lambda } { \sin \lambda \cos \theta _ { z } }
$$

where $\mu , \varpi ,$ $\lambda$ are solar declination angle (B. Y. H. Liu & Jordan, 1960), hour angle, and latitude, respectively.

Shadowing from surrounding terrains is calculated using the maximum topographic elevation angle $\theta _ { s , \varphi _ { k } }$ toward a given azimuth $\varphi _ { k }$ (Figure 2b),

$$
\theta _ { s , \varphi _ { k } } = \arctan \frac { z } { d }
$$

where $d$ and $z$ are the distance to the point with higher elevation, and the associated elevation difference. However, $\theta _ { s , \varphi _ { k } }$ is the topographic elevation angle at the central point of the grid cel (Figure 2c), and the shadow factoris defined as $\delta = 0$ i $\theta _ { z } < \theta _ { s , \varphi _ { k } }$ phea laarTeen factor, totopographicelevaion angles at the front and behind of the grid c were calculated by iguec:

$$
\begin{array} { r } { \theta _ { 1 , \varphi _ { k } } = \arctan \frac { z } { d - \frac { d x } { 2 } } } \\ { \theta _ { 2 , \varphi _ { k } } = \arctan \frac { z } { d + \frac { d x } { 2 } } } \end{array}
$$

atheolueendnhaoc Reeden b $\varphi _ { k }$ solar elevation angle $\theta _ { z }$ and spatial resolution $d x$

$$
\delta = \left\{ \begin{array} { c c } { 0 , } & { i f \theta _ { z , \varphi _ { k } } \le \theta _ { 2 , \varphi _ { k } } } \\ { \theta _ { z } - \theta _ { 2 , \varphi _ { k } } } \\ { \theta _ { 1 , \varphi _ { k } } - \theta _ { 2 , \varphi _ { k } } } \\ { 1 , } & { i f \theta _ { z } \ge \theta _ { 1 , \varphi _ { k } } } \end{array} \right.
$$

$\widehat { S _ { d } }$ on diffuse radiation:

$$
\hat { S } _ { d } = S _ { d } V _ { d }
$$

where $V _ { d }$ is the sky view factor defined as the fractional value of the visible sky.

The sky visibility factor can be calculated as:

$$
V _ { d } = { \frac { 1 } { N } } \sum _ { k = 1 } ^ { N } \Bigl [ \cos \alpha \cos ^ { 2 } \theta _ { s , \varphi _ { k } } + \sin \alpha \cos \bigl ( \varphi _ { k } - \beta \bigr ) \Bigl ( { \frac { \pi } { 2 } } - \theta _ { s , \varphi _ { k } } - \sin \theta _ { s , \varphi _ { k } } \cos \theta _ { s , \varphi _ { k } } \Bigr ) \Bigr ]
$$

where solar azimuth angle varies from $0 ^ { \circ }$ to $3 6 0 ^ { \circ }$ and were divided into 240 parts $( N = 2 4 0 )$ . $\varphi _ { k } , \theta _ { s , \varphi _ { k } }$ are the solar azimuth angle at the kth direction and maximum topographic elevation angle at the given azimuth angle.

$\widehat { S } _ { r }$ is calculate by uliplyradiatn diretinanajustdifueadiati) wisurabedon configuration factor to account for the reflective length and capability of surrounding terrains (Tao & Barros, 2018):

$$
\widehat { S _ { r } } = A C _ { T } \big [ \widehat { S } _ { b } + ( 1 - F _ { \nu } ) \widehat { S } _ { d } \big ]
$$

where $C _ { T }$ is terrain configuration factor, denotes the reflective length of surrounding terrains, which is calculated by $[ 0 . 5 \times ( 1 + \mathrm { c o s } \beta ) - V _ { d } ] . A$ is the surface albedo from MODIS data, which is the weighted sum of the black-sky $( A _ { b } )$ and white-sky albedos $( A _ { w } )$ :

$$
A = ( 1 - k _ { d } ) A _ { b } + k _ { d } A _ { w }
$$

# 3.1.4. Precipitation

The kernel of the proposed downscaling framework is the utilization of AutoML techniques to automatically select optimal ML models and tune the corresponding model hyperparameters. The flowchart of precipitation downscaling was shown in Figure 3, and the calculation procedure was introduced as follows:

Frst a clafitin model was trai on the bnary preiptatn mask baseon AutoML, usig the 1 e predictors:

$$
P _ { m } = \mathrm { A u t o M L } _ { \mathrm { c } } ( \Omega )
$$

where $\mathrm { A u t o M L } _ { \mathrm { c } } ( \ast )$ denotes the AutoML-based classification model and $\Omega$ denotes the predictor set at $0 . 2 5 ^ { \circ }$ reui cudn evehele nfourxilay besThesphebles teeatue urpresue seiydeperatue gwavditn,hortaviat spe Theuxilryvriables are heday years ide/ongitude n eevaiswhiccnai ly, geographical and orography information. $P _ { m }$ is the binary precipitation mask defined by the precipitation; it is 0 for pixels with an hourly precipitation rate greater than $0 . 1 \ \mathrm { m m / h r }$ , and 1 otherwise. Additionally, a regression model was trained between the selected predictors and the logarithmic precipitation intensiyvalue in all raiy pixels based on AutoML:

$$
P ^ { * } = \mathrm { A u t o M L } _ { \mathrm { r } } ( \Omega ^ { * } )
$$

![](images/80dd1af2e896115e99a5dfa7e6cbb2780eb5b47c5b4f26f53d4644f5338577ef.jpg)  
Thear ar ML bas preiascl hetLdou machine learning tools. $\mathbf { A u t o M L } _ { r }$ and $\mathbf { A u t o M L } _ { c }$ denotes trained regression and classification ML models to estimate a ren astm aiu  ahe models.

where A $\mathrm { \mathbf { u t o M L } } _ { \mathrm { r } } ( ^ { * } )$ denotes the AutoML-based regression model and $\Omega ^ { * }$ denotes the predictor set in all rainy pixels (i.e., $P _ { m } = 1 _ { . }$ at $0 . 2 5 ^ { \circ }$ resolution. $P ^ { * }$ denotes the logarithmic precipitation value in rainy pixels. The logarithmic precipitation value is transformed from the precipitation intensity based on $\log _ { 1 0 } ( 1 + p )$ .

Second, the predictor set at $9 0 \textrm { m }$ resolution $( \hat { \Omega } )$ was generated. The atmospheric variables predictors were downscaled to $9 0 \mathrm { m }$ resolution using topographic-based downscaling methods (Sections 3.13.3). Other variables were formed by the $9 0 ~ \mathrm { m }$ variables.

Finally, the $9 0 \mathrm { m }$ precipitation mask $\widehat { ( P _ { m } ) }$ was estimated by the trained $\mathrm { A u t o M L } _ { \mathrm { c l s } } ( * )$ with $9 0 \mathrm { m }$ predictor set $( \hat { \Omega } )$ Then the downscaled logarithmic precipitation value was estimated by the trained $\mathrm { A u t o M L _ { r e g } ( * ) }$ with $\hat { \Omega }$ at all rainy pixels (i.e., $\widehat { P _ { m } } = 1$ and was furter convertd to the actual prepitation.

The proposed downscaling model was implemented in Python, utilizing a fast and lightweight AutoML library (FLAML) for building AutoML models. The candidate estimator list in AutoML models consists of five treebased approaches, including LightGBM (Light Gradient Boosting Machine, Ke et al., 2017), XGBoost (eXtreme Gradient Boosting, T. Chen & Guestrin, 2016), CatBoost (categorical boosting, Prokhorenkova et al., 2018), RF (Breiman, 2001), and Extra-Trees (Extremely randomized trees, Geurts et al., 2006). We optize mean squared error (MSE) for regression tasks and accuracy (i.e, the percentage when predicted value e the rualueorcaiatin tasksAportant paraer cntrol he coplexiymo he time budget, was assigned to $1 { , } 0 0 0 \mathrm { s }$ $\mathord { \sim } 1 5 \mathrm { m i n }$ for each AutoML model. After providing these basic parameters and training data, AutoML automatically found the best ML model and the corresponding optimal hyperparameters for the selected ML model. We trained each AutoML model in parallel using 48 cores on a Linux server (Ubuu20.04.). Notably, i is challengitobta uffictsvaial data t traMLmoe at hillslope-scale. Thus, cross-validation, as typically done with supervised ML, was not feasible. Following the sett Me l020), teownal pore wa peormeeparatey r ea  the stuyyears. For each year, $8 0 \%$ and $2 0 \%$ of the data set were used for training and validation separately. Then the performance of downscaling models was evaluated on all 2 years.

# 3.2. Land Surface Model and Experiment Design

The CoLM model (Dai et al., 2003) combines the advantages of three land surface models: the National Center for Atmospheric Research (NCAR) land surface model (Bonan, 1996), the Biosphere-Atmosphere Transfer Scheme (BATS; Dickinson et al., 1993), and the 1994 version of the Institute of Atmospheric

Physics LSM (IAP94; Dai & Zeng, 1997). In this study, we adopted the new version of the CoLM model (https://github.com/CoLM-SYSU/CoLM202X), which is an updated version of CoLM2014 (http://globalchange.bnu.edu.cn/research/models). The new CoLM model added some new features, including a highresolution data set of soil hydraulic and thermal properties (Dai et al., 2019), new description and numerical solutions of hydrological processes, processes related to biogeophysics, biogeochemistry, and human activities such as irrigation and urban water use. Various studies have shown that the CoLM model can reasonably simulate the energy allocation patterns and land surface state over complex regions (Luo et al., 2009; Song et al., 2008).

Toevaluatehe proposedownscaling schemesatmospheriforcing for modelinland-atmosphere enery and water exchange, we conducted two sets of experiments at $0 . 2 5 ^ { \circ }$ and $9 0 ~ \mathrm { m }$ for each subdomain. These two experiments are driven by the original ERA5 data (at $0 . 2 5 ^ { \circ } .$ ) and the downscaled forcing (at $9 0 \mathrm { m }$ ), separately. The efficiency of proposed downscaling methods was demonstrated when comparing the CoLM outputs of these two experiments. The CoLM simulations were conducted with a 1-hr time step for a period of 2 years (20182019). To eheeei peose si sFirsoLMasu100- year forced by the CRUJRA meteorological data ( $0 . 5 ^ { \circ }$ resolution), and the land states variables from the final zaai Secondly, the year 2018 was dedicated to further spinning up the model to achieve quasi-equilibrium for both surfce and subsurface states at high resolution. The Land cover type data was obtained from the MODI Global Land Cover Type product at a $5 0 0 \ \mathrm { m }$ resolution, adhering to the 17-class International GeosphereBiosphere Program (GBP) classification (Friedl et al., 2010). The soil hydraulic and thermal parameters required by CoLM were prescribed by a global $1 \mathrm { k m }$ resolution data developed by Dai et al. (2019). The Leaf Area Index (LAI) data was obtained from a reprocessed MODIS version 6 product (Yuan et al., 2011) on a global scale at $1 / 2 4 0 ^ { \circ }$ resolution. We evaluated the downscaled forcing data between 2018 and 2019 years andassessed all CoLMoutputs for he ye Du thetaal cs andhemiavaiabilsvaial dat te model only for 2 years. Specifically, the $9 0 ~ \mathrm { m }$ resolution simulation involved 6,361,405 patches (the minimum computation unit at CoLM), requiring 6 days to complete 1-year of simulation using 180 cores. Additionally, the perid during which all required variables were available at the HRB stations was 2018 and 2019. To this end, we selected 2018 and 2019 years as the simulation time range.

# 3.3. Evaluation Metrics

Goodness-of-fit statistics used for evaluation include root mean squared error (RMSE), and normalized Nash-Sutcle efficienc (NNSE). RMSE is a scaled error criteria (Jackson et al., 2019) used for describing the diferences between observed and predicted time series. Smaller RMSE indicates better model performance. The RMSE is calculated as:

$$
\mathrm { { R M S E } = \sqrt { \frac { \sum _ { i = 1 } ^ { N } \bigl ( y _ { i } - \widehat { y _ { i } } \bigr ) ^ { 2 } } { N } } }
$$

where ${ \bf y _ { i } }$ is the observation value of the $i \cdot$ th timesteps, and $\widehat { \mathsf { y } _ { \mathrm { i } } }$ is the corresponding predicted value by our model. N is the number of samples.

The E value (ranges from 0 to )is a percentage error criterion used to describe how much variation n the observations is explained by the model, with 1 indicating a perfect prediction. NSE and NNSE are calculated as

$$
\mathrm { { N S E } = 1 - \frac { \displaystyle \sum _ { i = 1 } ^ { N } \left( y _ { i } - \widehat { y _ { i } } \right) ^ { 2 } } { \displaystyle \sum _ { i = 1 } ^ { N } \left( y _ { i } - \overline { { y _ { i } } } \right) ^ { 2 } } }
$$

$$
{ \mathrm { N N S E } } = { \frac { 1 } { 2 - { \mathrm { N S E } } } }
$$

where $\overline { { \mathbf { y } _ { \mathrm { i } } } }$ is the mean value of the observation value.

# 4 Results

# 4.1. Validation of the Downscaled Meteorological Forcings

The evaluations of surface pressure at both $0 . 2 5 ^ { \circ }$ and $9 0 \mathrm { m }$ against ground-based measurements in the UCRB and HRB regions are shown in Figures 4 and 5. The downscaled surface pressure demonstrated significant improvement over the original data in both regions. Specifically, the mean RMSE was improved by $8 7 . 9 4 \%$ from 35.4 to $4 . 2 7 \ \mathrm { h P a }$ , while the mean NNSE witnessed an improvement from 0.02 to 0.62 in the UCRB region (Table 1). Similarly, in the HRB region, the mean RMSE was improved from 20.28 to $0 . 8 4 \mathrm { h P a }$ , and the mean NNSE was improved from 0.3 to 0.96 (Table 2). Furthermore, the scatter points showed that the downscaled sur pressure d nearly n the :1 line,implyn nearl perfe estiate, whic gifcantly mitigatd the bias of the original data (Figures 4c and 5c). Similarly, significant improvements were also observed in the downscaled relative humidity (Figures 4f and 5f). Specifically, a substantial enhancement in RMSE from $2 6 . 9 5 \%$ to $1 2 . 9 9 \%$ and in NNSE from 0.32 to 0.67 were observed in the UCRB region (Table 1), while the mean RMSE and NNSE were improved by $1 8 . 0 3 \%$ and $3 5 . 4 8 \%$ in the HRB region, respectively (Table 2). Figures 4 and 5 also showhe evaluation surface temperature.The surfc temperature thergial resolution rey exhibited a relatively well match with the observed data (0.87 and 0.74 of NNSE for UCRB and HRB regions). However, thedownscaleperaturrtherprovid better perrmane, partcularyheourig-eevated stations in the HRB region, where RMSE and NNSE were improved by $2 8 . 9 4 \%$ and $1 6 . 2 2 \%$ , respectively. These trelivhe ev teeaue eaviy sr reueh sealie pr across high-elevated regions.

On average, the downscaled wind speed demonstrated better skills than the original data when evaluated against UCRB and HRB measurements. We observed that the original data tended to significantly underestimate wind speed over complex terrain regions, which was consistent with previous studies (T.-.Chen et al. 2024; Minola et al., 2020). Interestingly, the downscaling processes could significantly correct the underestimation bias, reuti  ate point cluster closer th:1 lne Figure  ani.Specialy, the eRM e UCRB region was improved by $1 8 . 9 4 \%$ from 2.27 to $1 . 8 4 \mathrm { m / s }$ , while the mean NNSE was improved by $4 2 . 3 1 \%$ . Similarly, in the HRB region, the mean RMSE was improved by $2 3 . 5 1 \%$ from 3.02 to $2 . 3 1 ~ \mathrm { m / s }$ , and the mean NNSE was improved by $6 6 . 6 7 \%$ . The results underscored the advantages of integrating the windmicrotopography relationship into downscaling methodologies, which could increase wind speed for windward and convex slopes and reduce wind speed for lee and concave slopes.

In general, the range of NNSE values of precipitation is wide with a low mean value at $0 . 2 5 ^ { \circ }$ resolution, indicating the chalenges of accurately estimating precipitation, particularly in high-elevated regions. On average, the orgnal datatended tooverestimateobserve precipitation,whilthedownscaled data couldreducethe ias. In the UCRB region, the mean RMSE was improved by $6 . 3 6 \%$ (from 3.3 to $3 . 0 9 \mathrm { m m } / \mathrm { d a y } ) ,$ , and the mean NNSE was improved by $5 . 5 6 \%$ . A more substantial improvement was observed in the HRB region, with the mean RMSE improved by $2 1 . 4 \%$ (from 4.44 to $3 . 4 9 \mathrm { \ m m / d a y }$ ), and the mean NNSE improved by $3 4 . 2 9 \%$ from 0.35 to 0.47.

Additionally, Figure 6 illustrates the mean RMSE of various forcing variables before and after downscaling usOve aiserha  net  heeR evident across all seasons during downscaling processes, showing the robustness of the proposed downscaling methods across different seasons. Although the overall improvement of downscaled precipitations was not as san wheparhvible  s presue w seeelaiiyot improvement is seen during the June-July-August (JJA) period in both HRB and UCRB regions (Figures 6e and 6j). Figure S1 in Supporting Information S1 showed the average bias of precipitation at both $0 . 2 5 ^ { \circ }$ and $9 0 ~ \mathrm { m }$ against ground measurement in the UCRB region. The results indicated that ERA5 precipitation tended to overestimate precipitationintensityn high-elevated regions such as northeaster and southwestern  the UCRB region (first column in Figure 1in Supporting Information 1), corroborating conclusions drawn in previous (Jio al 0 H.un   and heeult depice  Figure . Nevehees, the algorithm effectively rectified the overestimation bias in high-elevation regions, which is particularly evident during the rainy season JJA (Figure Si in Supporting Information S), thereby howcasing the effectiveness o combining topography-based downscaling methods with AutoML for precipitation downscaling.

![](images/1369d9e122065c14d79179bbc8148ad8489990c780a6363f17284cfe8cb09f93.jpg)  
Figure 4. The RMSE (column 1), NNSE (column 2) and density scatterplots (column 3) of $0 . 2 5 ^ { \circ }$ and $9 0 ~ \mathrm { m }$ meteorological forcings in the evaluation against groundbased surface pressure (row 1), relative humidity (row 2), wind speed (row 3), $2 \mathrm { m }$ air temperature (row 4) and precipitation (row 5) observations over the UCRB region. (a, d, g, j, and m) Represent the box plots and probability density plots of RMSE for $0 . 2 5 ^ { \circ }$ (coarse) and $9 0 \mathrm { m }$ (neeteorological frcig variables, (b, e, h, k, and n)

![](images/40b215cf8d500c143d7b06f4253c444c9fb40151a680a6baad31d3c72598a9c8.jpg)  
Figure 5. The RMSE (column 1), NNSE (column 2) and density scatterplots (column 3) of $0 . 2 5 ^ { \circ }$ and $9 0 ~ \mathrm { m }$ meteorological forcings in the evaluation against groundb surace pressure (row ), relative umidity (row  win speed(row) $2 \mathrm { m }$ a tpeature (row4), preiptatin (ro5), bservations in the Rreion. ( g, j, and m) Represent the box plots and probability density plots of RMSE for $0 . 2 5 ^ { \circ }$ (coarse) and $9 0 \mathrm { m }$ (fine)meteorological forcing variables, (b, e, h, k, and n) represent

Table 1 Relative Improvement With Respect to Ground Observations in the Upper Colorado River Basin (UCRB) Region   

<table><tr><td rowspan="2"></td><td colspan="3">RMSE</td><td colspan="3">NNSE</td></tr><tr><td>Coarse</td><td>Fine</td><td>Relative improvement</td><td>Coarse</td><td>Fine</td><td>Relative improvement</td></tr><tr><td>Surface pressure (hPa)</td><td>35.4</td><td>4.27</td><td>87.94%</td><td>0.02</td><td>0.62</td><td>3,000%</td></tr><tr><td>Relative humidity (%)</td><td>26.95</td><td>12.99</td><td>51.80%</td><td>0.32</td><td>0.67</td><td>109.38%</td></tr><tr><td>Wind speed (m/s)</td><td>2.27</td><td>1.84</td><td>18.94%</td><td>0.26</td><td>0.37</td><td>42.31%</td></tr><tr><td>Air temperature (K)</td><td>3.23</td><td>2.89</td><td>10.53%</td><td>0.87</td><td>0.89</td><td>2.30%</td></tr><tr><td>Precipitation (mm/day)</td><td>3.30</td><td>3.09</td><td>6.36%</td><td>0.54</td><td>0.57</td><td>5.56%</td></tr></table>

Weaditionally validated the spatial pattern of the downscaled forcig data using the high-quality reference forcing data, TPMFD, over the HRB region. Figure 7 ilustrates the annual mean of the original data, the downscaled data, and the TPMFD data, respectively. In general, the downscaled forcings effectively preserved were lower in mountain areas; short and long-wave radiation was lower in mountain areas due o the shadow e  n hewtuepeiatepeeh areas compared to relatively flatter areas. Nonetheless, the downscaled variables could capture more intricate details, ttributed to the inclusion of topography information in the downscaling schemes, which is a cial aspect for hyper-resolution land surface modeling For example, maps of the downscaled surface pressure, air temperature, shortwave radiation and speciichumidty provided reliabledetailsin mountain areas aligned wih topographic features (Figure 1b). Furthermore, when comparing to TMFD, the downscaled data demonstrated improved congruence in both spatial patterns and magnitude relative to the original data. For example, the downcale wi spegreay duce thendeestain biasherigial dataiorcingth resul i situ evaluations (Figures 4i and 5i); the downscaled shortwave data were more similar in spatial detail when carea   ti arlarpt oding eect o the terrain. It is alsoitriguing to ote that ourdownscaled data closely alg with the observed magnitudes, particularly showing a significant adjustment to the lowermagnitudesof theoriginal data (e.g., Northeastern and Southwestern HRB areas).

# 4.2. Validation of Hyper-Resolution CoLM Outputs

The evaluation of LSM outputs at both $0 . 2 5 ^ { \circ }$ and $9 0 ~ \mathrm { m }$ resolutions against ground-based measurements in the UCRB and HRB regions are shown in Figures 8 and 9, respectively. Soil temperature at $9 0 \mathrm { m }$ outperformed that of $0 . 2 5 ^ { \circ }$ in both regions. In the UCRB region, the mean RMSE were improved by $1 8 . 3 \%$ from 4.93 to $4 . 0 3 { \mathrm { K } }$ , and the NNSE were improved from 0.42 to 0.57. Among the 13 stations in the UCRB region, soil temperature at 4 and $2 0 ~ \mathrm { c m }$ were both improved at nine stations, with an average improvement of $1 2 . 9 \%$ and $1 2 . 4 \%$ , respectively.

Table 2 Statisicetric rmospheriForciVariableat Thei Original andDownscaled Resolution,an thorrepon Relative Improvement With Respect to Ground Observations in the Heihe River Basin (HRB) Region   

<table><tr><td rowspan="2"></td><td colspan="3">RMSE</td><td colspan="3">NNSE</td></tr><tr><td>Coarse</td><td>Fine</td><td>Relative improvement</td><td>Coarse</td><td>Fine</td><td>Relative improvement</td></tr><tr><td>Surface pressure (hPa)</td><td>20.28</td><td>0.84</td><td>95.86%</td><td>0.30</td><td>0.96</td><td>220%</td></tr><tr><td>Relative humidity (%)</td><td>29.0</td><td>23.77</td><td>18.03%</td><td>0.31</td><td>0.42</td><td>35.48%</td></tr><tr><td>Wind speed (m/s)</td><td>3.02</td><td>2.31</td><td>23.51%</td><td>0.12</td><td>0.2</td><td>66.67%</td></tr><tr><td>Air temperature (K)</td><td>5.01</td><td>3.56</td><td>28.94%</td><td>0.74</td><td>0.86</td><td>16.22%</td></tr><tr><td>Precipitation (mm/day)</td><td>4.44</td><td>3.49</td><td>21.40%</td><td>0.35</td><td>0.47</td><td>34.29%</td></tr></table>

![](images/5043c8aaf76df0e23f344fcdc5e09dc67da413ac3fc2ec6e6b246de9831eb3f7.jpg)  
Figure 6. Average RMSE computed for $0 . 2 5 ^ { \circ }$ and $9 0 \mathrm { m }$ estimates against ground-based stations in the UCRB region (ae) and HRB region $\mathrm { ( f - j ) }$ against all ground-based stations across four seasons. DJF, December, January, February; MAM, March, April, May; JJA, June, July, August; SON, September, October, November.

Similarly, soil temperature at all four stations in the HRB region were improved by $8 \%$ from 6.11 to $5 . 6 2 \mathrm { K }$ On average, $9 0 \mathrm { m }$ soil moisture showed a slight improvement compared to the $0 . 2 5 ^ { \circ }$ in both regions. Soil moisture at 5 and $2 0 \mathrm { c m }$ were improved in 10 stations out of 13 stations over the UCRB region, respectively. Most improved stations were in mountainous areas such as the northeastern and southwestern regions (Figures 8i and 8), where the overestimation bias of summer precipitation was significantly corected by downscaling processes (Figure S1 in Supporting Information S1). However, the improvement in statistical metrics is relatively small compared to $0 . 3 \mathrm { m m } / \mathrm { d a y }$ (Figure S1 in Supporting Inoatio) orer prepitatio  verid by siuvalidations  i ificantl veretimahe observed precipitation, leading to a slightly improvement in soil moisture. In terms of energy variables, the improvemen  sensble hat flux i the HRB regio  consistent with that o surface l temperature, with a average improvement of $1 4 . 6 \%$ (Figure 9i). Conversely, the latent heat flux was slightly improved due to the small enhancement in soil moisture simulations (Figure 9f). It is encouraging to observe a $4 \%$ improvement in the net radiations, even thoug the ncident hortwave adiation and latent heat fux wer ot greayproved at hee four elevated stations (Figure 9c). Figure 8 also shows the evaluation of snow depth in the UCRB region. Nearly $5 5 . 7 \%$ of stations showed larger than $5 \%$ of improvement, with the mean RMSE improving from 0.37 to $0 . 3 3 \mathrm { m }$ and the mean NNSE improving from 0.6 to 0.64. Most stations with significant improvements were located at higher elevations, while degraded performance mainly occurred at relatively lower elevations (Figure S3 in Supporting Information S1).

Figure 10 illustrates the annual mean of land surface temperature at $0 . 2 5 ^ { \circ }$ , $9 0 ~ \mathrm { m }$ and the reference data in the UCRB e. It s ien hat eypouu o  eehea pa  how cars mulations, uch as owsol teperature  montai areas, butalso addedetaile topography au, eul patt hat ose  atoexae, e aaswe hi zone corresponding to the river channel, which is absent in $0 . 2 5 ^ { \circ }$ simulations. Moreover, the domain averaged temperature was decreased from 281.4 to $2 8 0 . 2 \mathrm { K }$ , which is more consistent to MODIS data $( 2 7 9 . 4 \mathrm { K }$ . Similarly, the $9 0 \mathrm { m }$ soil moisture exhibited much more topographic detail compared to that at $0 . 2 5 ^ { \circ }$ . Although the domainaverage of soil moisture remained unchanged between the $0 . 2 5 ^ { \circ }$ and $9 0 \mathrm { m }$ simulations, there was an increase in volumetric soil ice content $\mathrm { f r o m } 0 . 1 2$ to $0 . 1 4 ~ \mathrm { m m } ^ { 3 } / \mathrm { m m } ^ { 3 }$ and a decrease in volumetric soil liquid water content $\mathrm { f r o m } 0 . 2 6 $ to $0 . 2 5 \mathrm { m m } ^ { 3 } / \mathrm { m m } ^ { 3 }$ (igure S4 in Supporting Information S1). Interestingly, high soil moisture values in topographically characterized areas (e.g., Northeastern of UCRB) were identified in both hyper-resolution simulations and SMAP-HydroBlock data, whereas they were not captured in the $0 . 2 5 ^ { \circ }$ simulations, which suggested that the discrepancies between simulations with different resolutions were closely related to the detailetopraphiature cptured b ontent  this areFigure upportiorat . Moreover, the CoLM simulations tended to overestimate soil moisture compared to SMAP-HydroBlock, which is consistent with theoverestimation bias of precipitation by ERA data.One notable thin is that as thesiulated surface air temperature and land surface temperature were improved in high-elevated areas, the snow water equivalent (SWE) was improved greatly in these areas. The $9 0 \mathrm { m } \mathrm { S W E }$ increased about $1 4 . 2 \mathrm { m m }$ compared to that at $0 . 2 5 ^ { \circ }$ and showed more reasonable terrain details. For instance, mountain areas in the hyper-resolution simulations (Figure 10h) showed high SWE values, which is not reflected at the $0 . 2 5 ^ { \circ }$ resolution. The results shown in the HRB region were similar to those of the UCRB regions, and also demonstrated the superior performanceo the hyper-resolution simulations (Figure S5 in Supporting Information S1).

![](images/2992c44978dac1004dbf48153427f3017b0bd4a4ea97907b9b577e62da93f38d.jpg)  
Figure 7. The multi-year average (2018 and 2019) of the original data (at $0 . 2 5 ^ { \circ } ,$ ), the downscaled data (at $9 0 \mathrm { m }$ and the reference data TPMFD (at $3 \mathrm { k m } \dot { }$ across the HRB $0 . 2 5 ^ { \circ } )$ , e, h, k, n, q, and ) repreent the downscaled atmospheric forcing (at $9 0 \mathrm { m } \mathrm { \Omega }$ , (c, f, i, 1, 0, and r) represent the forcing data from TPMFD (at $3 \mathrm { k m }$ ), and (u) represents the shortwave radiation data for the East Asia Pacific region (at $5 \mathrm { k m } \dot { }$ .

![](images/181df4d1c62599ed821b1f2c3078fb7fd1afbcd792ef14085c42005c22112f7b.jpg)  
Figure 8.

# Discussions

# 5.1. The Improvements of Proposed Downscaling Models

The superiority of proposed shortwave radiation downscaling model, which accounts for both self- and castshadowing effects induced by the local slope and surrounding terrains, is confirmed by in situ and grided dat validations (Figure; Table.Weurher howed the provement incorporatigresolution-epednt shadow factor (RSF) compared to the traditional used binary shadow factor (BSF) (Fiddes & Gruber, 2014; Rouf et al, 2020). Figure 11 showed the spatial distribution of BSF, RSF, difference in shadow factors and the downscaled shortwave radiation during sunrise (8:00) and sunset (18:00) time on 1 April 2019. The differences between these two factors are significant, within $1 0 . 5 \%$ and $1 1 . 4 \%$ of regions at 8:00 (Figure 11c) and 18:00 (Fgure 11), respectively. Mostly diferenceof these two factors mainly occur in the mountainous areas, with bot increases (fully shaded to partly haded) and decreases (unshaded to partly shaded) observed The icrease an decrease cases are alternately istribute due  the complex terains n the HRBreginThe decreas css occupy $5 . 7 \%$ and $7 \%$ , while the increase cases occupy $4 . 8 \%$ and $4 . 4 \%$ of regions at 8:00 (Figure 11c) and 18:00 (Figure 11g), resulting in reduced average shortwave radiation in the mountainous areas. Upon examining the reathi wi va illnow vus psa tuie decrease cases, likely due to the extremely complex terrains.

Figure S6 in Supporting Information S1 shows the annual mean diurnal cycle of the difference between two shadowactor crosoureasons. Theference howebvious dura vriation acros a our seasos. The o u or saller than the topographicelevation angle; while the smallerdifference occurs at noon, particulay at summer wherell regions were not shadowed. These differences are more pronounced in winter and autumn, and saller  spri nd sume seasons, exhibit seasnal varatins. This  because the solr position vs throughout the year. In winter and autumn, the solar elevation angles are lower over the Tibet Plateau (Hao et al 2021), resulting in stronger hadowing efects and thus larger adjustment in shadow actor when consiering resolution dependency. As the sun moves northward and gets closer to the nadir position from spring to sueheadwf deceIteeiy heecour hortavaian nay y up to an average of $5 \ \mathrm { W } / \mathrm { m } ^ { 2 }$ during the sunrise and sunset at $9 0 ~ \mathrm { m }$ resolution, and it is expected that these differences would significantly increase with coarser resolution. Therefore, the impact o spatial scaleon topographic adjustment for shortwave radiation cannot be simply neglected, even at hyper-resolution scales.

Since the proposed downscaling model did not use observational data, we were unable to compare it with supervised ML models. Instead, we compared it with two widely used topographic-based downscaling models, a topography-baseddownscaling model (Tesfa et al., 2020, referred to T20), and aRF-based downscaling model (a simplified edition of Mei et al., 2020, referred to $\operatorname { R F } _ { \mathfrak { p } } .$ . Details regarding these benchmarking downscaling models were provided in Text S2 in Supporting Information S1. Overall, all three downscaling methods demonstrated improved estimation skills compared to the original data (Figure S7 in Supporting Information S1). The T20 method yielded the lowest skill and presented the largest range of goodness-of-fit metrics among the three downscalingmethods.This uggests that soley considering theect topographyn precipitation downscalin may not be sufficient, even for mountain regions. By harnessing the capabilities of ML models to incorporate multi-source features, such as near-surface conditions, the $\mathrm { R F _ { p } }$ model achieved a $5 . 8 \%$ reduction in RMSE and a $6 . 4 \%$ improvement in NNSE. Furthermore, the AutoML-based model demonstrated slightly superior performance to the $\mathrm { R F _ { p } }$ model across all statistical metrics. A qualitative evaluation of the downscaled precipitation, compared to its original resolution counterpart, is depicted in Figure 1. The downscaled precipitation based on three metods al preserves themesoscal feature of the ERA preipitation, whilelso incorporating the toporaphi features of the downscaled atmospheric variables. However, the overall features presented by the T20 model closely resembled the distribution of elevation (Figure  and appeared to overestimate the magnitude  precipitation at high elevations. This sugested that the T0 model would further overestimate precipitation i suh regions (Figure 12b). The $\mathrm { R F _ { p } }$ model reduced bias in northwestern regions but maintained overestimation in norheastern n soutwestergionsInteretingly, theAutoLbasemodeexhibite  similar spati patt to the $\mathrm { R F _ { p } }$ model but significantly reduced bias over these mountain regions, resulting in a better estimate of magnitude. AutoML model comprises a set of different ML algorithms (including RF) and explores several possible hyperparameter combinations of each algorithm during training processes. It has been shown to be at least no worse than user-chosen models and manually tuned parameters in downscaling cases. Although the conventional ML model also yields good performance, it often requires substantial human intervention (which means more training costs and lower generalization). Therefore, the proposed downscaling model could offer enhanced convenienceand mproved generalization when applied tovarius scenarios (e., different regions and data sources). We also compared the downscaled precipitation with the reference data, Daymet V4. The spatial pattern of Daymet was consistent with the three downscaled precipitation data but showed much lower precipitation intensity (Figure 12). Notably, Daymet presented spatial details more similar to the T20 model compared to other models. Daymet estimated precipitation at each grid cell based on weighted interpolation from surrounding weather stations, considering elevation difference as the main factor influencing weight (Thornton e al 021. This method aligned with the T20 model, leadin to a similar spatial patter However, T20 models provided poor validation result and inevitable artificial boundaries.

![](images/141e8f41b46f0edb8616a0a29e18d5c55db7dcfedd30b8b3b5949dcc17220878.jpg)  
Figure 9.

# 5.2. Potential Benefits for Earth System Modeling

In our study, we demonstrate the superiority of downscaled methods by comparing the grid closest to the observatory stations at $0 . 2 5 ^ { \circ }$ and $9 0 \textrm { m }$ , as previous studies did (Fiddes & Gruber, 2014; Mei et al., 2020; Rou al 20. However, this may introduceevaluain eor due  the different spatial scale. The CoLM model enable hyper-resolution simulations using coarse resolution forcing data without requiring external downscaling procedures. Forcing data used to drive simulations at each sub-grid is nearest neighbor interpolated from the coarse-resolution data. We further perform experiments to compare the CoLM outputs at $9 0 \textrm { m }$ driven by coarse-resolution and the downscaled forcing data to show the benefits of downscaling processes even at the same spatial scale. Although the $9 0 \textrm { m }$ CoLM outputs driven by coarse resolution forcings demonstrate comparable and slightly better results than the $0 . 2 5 ^ { \circ }$ estimates (Table was not shown), they performance still far worse than the $9 0 ~ \mathrm { m }$ estimates driven by the downscaled forcing. More importantly, the $9 0 \mathrm { ~ m ~ C o L M }$ outputs driven by the coarse resolution forcing data exhibit inevitable artificial boundaries due to simple neighbor interpolated of coarse resolution data, while those driven by downscaled forcing provide smoother and more reasonable result (Figure omitted). This result reveals that simply increasing spatial resolution of land surface modeling could not bring significantly benefits, which further underscores the potential benefits of incorporating the proposed downscaling schemes into LSMs. Given the promising performance of hillslope scale CoLM simulations driven by the downscaled forcing, it is expected that integrating the proposed downscaling methods into LSMs would yield significant advantages.

![](images/94eddf70b1e43c05db532a9316a7dfb8b3a81997c38ec87d8e302879ed9371eb.jpg)  
Figure 10. The annual mean of land surface temperature, ${ 5 } \mathrm { c m }$ volumetric soil moisture and snow water equivalent at coarseresolution and hyper-resolution, and corresponding reference data (land surface temperature from MODIS, $\mathrm { c } ; 5 ~ \mathrm { c m }$ soil m m SMAP-HyoBlock,   e UCRB en.Wed ot arehe ulaow a eualent (SWE) e Go n va and lack coverage in mountainous areas and glaciers. (a, d, and g) Represent land surface temperature, ${ 5 \mathrm { c m } }$ volumetric soil moisture, and snow water equivalent at a resolution of $0 . 2 5 ^ { \circ }$ , (, e, and h) represent the spatial distribution of corresponding variables at a resolution of $9 0 ~ \mathrm { m }$ after downscaling, (c) represents MODIS land surface temperature, and (f) represents SMAP-HydroBlock soil moisture.

Furthermore, integrating hyper-resolution LSM with downscaling schemes may serve for improving weather and climate predictions in global or regional cimate models. Toinvetigatethe efec odownscaled forcin the land-atmosphere coupling processes, we diagnosed several critical land surface variables (atmospheric model needed from LSMs), including surface air temperature, sensible heat, latent heat, evaporation, and upward longwave radiation (Figure S8 in Supporting Information S1). The $9 0 \textrm { m }$ simulations results, driven by the downscaled forcing, were spatially aggregated to $0 . 2 5 ^ { \circ }$ (the resolution of forcing data) and were compared to the $0 . 2 5 ^ { \circ }$ simulations driven by original forcing. A significant decrease in surface temperature, and corresponding sensible heat were observed. Moreover, the hyper-resolution LSM tends to provide low evaporation (result in more SWE and runoff), and provided reduced latent heat, which is always overestimated in CMIP6 models (F. Wa Taie al 20CWan Wu, e al 02 ZWa, Zhan e al 2021Thea i n coitins ess enery nd es water coul otentially iateheovetate bi  preiatnvn an basinsin CMIP6 (T. Dong & Dong, 2021; Z. Li, Liu, et al., 2022; W. Li, Pan, et al., 2022; Q. Li, Shi, e l 0;Zhu &Yan 2020) andreducehe bias  almeanteperatue stas bias (Fan  al 0 when coupling LSMs with downscaling schemes in Earth System Models.

# 5.3. Limitations

We ended our discussions by pointing out limitations of the proposed downscaling models. Several parameterizations and hyperparameters used to downscale atmospheric variables were optimized based on limited observation from speciiegions, potentily limiting the gobal applicabilty.Forexample, the parametezation use t etiateactfu lardiation quain)was drive ytterresinel todiffuse olar radiation data sets with nly 1measurements across Europe and the United States.Althothis regression model demonstrated superior performance in cross-validation experiments, it may not be suitable for regions without observations, such as Africa and Asia. Additionally, several simplified assumptions in topographic-based downscaling methods may introduced errors in extreme situations. For example, the asuptn that loud-ky missiviy mionstant or bot coarandneri silihedownn pu and structure of clouds.

![](images/c426e144a686fafa0cca121cd60206dba4d1898696c36a3994d4c7651beaf3e6.jpg)  
Figure 11. Spatial distribution of the binary shadow factor (BSF) in the morning $8 { : } 0 0 \mathrm { L T }$ (a), at dusk $1 8 { : } 0 0 \mathrm { L T }$ (e), and proposed resolution-dependent shadow factor (RSF) in the morning $8 { : } 0 0 \mathrm { L T }$ (b), at dusk $1 8 { : } 0 0 \mathrm { L T }$ (  ri The  et he  hadco we how  nd The difference of shortwave radiation (RSF-BSF) is shown in (d) and (h).

# 5.4. Uncertainties in the Evaluation of Radiation Using Site Observations

In this study, we did not evaluate the performance of downscaled radiation using radiation observations in the HRB region. Radiation is typically measured by a four-component radiometer, which records the energy balance betweencomin and utcomingradiatio. Mostly struments are alige parall to the horizontal plane even in complex elevated regions. However, the downscaled radiation is calculated on the slope plane, creating the discrepancy on the reference plane between the downscaled radiation and in situ observations, leading to sicantncrtainty  theevaluati process.T solve the issue several studies (Lin l 0W Wan l01Yan l018havefemeths  jus i uhortvedia sea y i zgHu ep HRB observations, resolving this uncertainty remains a challenge Additionally, another source of uncertainty arises from the mismatch in scale between in situ observations and the gridded downscaled radiation. For the downscaled data, we used mean elevation (and corresponding topographic factors) within a $9 0 \mathrm { m } \times 9 0 \mathrm { m }$ grid to aushortwave radiation whil i siu bservations capture dat t  sle point within that riAdress this issue requires higher-resolution DEM data, which is not currently available.

![](images/c2bc323198b2b4c44e2b262790615c8c0208f3a26da3f506d55642ecdef6da35.jpg)  
Theal m  ifft priaalmodel   UCRe, alRA taphi-aswnlmodeloe . (2, e 20 nrbas o model, a simplified edition of Mei et al. (2020), referred to $\mathrm { R F _ { p } } .$ (d) the proposed automated machine learning-based model, (e) the Daymet precipitation data. The value denotes the domain-average value.

# Conclusions

This study developed a downscaling framework for relevant meteorological forcings variables based on topography-based downscaling methods and automated machine learning (AutoML). We downscaled the ERA5 data set (at $0 . 2 5 ^ { \circ } .$ ) to hillslope scale $( 9 0 \mathrm m )$ across the selected complex terrain regions, and then drive an advanced land surface model, CoLM, for hyper-resolution simulations. We systematically evaluated the downscaled meteorological forcing and the hyper-resolution LSMs outputs against both in situ observations and high-qualiy regional data. Key conclusions drawn from this study are summarized below:

1. Validation based on in situ measurements indicated consistent improvements for five downscaled forcing variables relative to coarse-resolution estimates across all evaluated goodness-of-fit statistic metrics. Moreovr,the downscalforcig aintained the spatil patter theoriginal data, while interatin detailand plausible topographic features. The downscaled forcing also provided more accurate magnitude estimates, with a similar level of performance comparable to regional high-quality forcing data set.   
2. Hyper-resolution LSM outputs, including hydrological and energy variables, demonstrated comparable or beterskil cmpare tothe car-reoluticounterparts, s verifi byhe situ validations.Furhee the hyper-resolution simulations offered a delicate description of land surface processes and attained similar spatial patterns and magnitudes of the regional high-quality benchmark data.   
The downscaling shortwave radiation considers varius topographictors such as lcal umination ngle (self-shadow), shadow factor (cast-shadow), and sky view factor (sky obstruction). Focusing on the most influential factors, we further proposed a resolution-dependent shadow factor to account for cast-shadowing effects. As a result, the model could provide up to a $5 \ \mathrm { W / m } ^ { 2 }$ difference compared to the traditional binary shado factor, particularyat surise an sunset time, resultin  better desciption  the diurnal c shortwave radiation. Furthermore, AutoML-assisted precipitation downscaling model displayed benefits not on i tersroistatiimeri, ut lsonreduhe overesiatnbias  prevusmoein areas of high elevation. Wealso discussed the potential benefits of integrating ourmethods into Land Surace Models and Earth System Models.

# Data Availability Statement

Codsand tools use t reproduce the results are available at L. Li (2024). The ERA5 data set can befound at Hersbach et al. (2023). The TPMFD data can be download from Yang et al. (2023). The East-Asia shortwave radiation data can be found at Husi (2023). The SMAP-HydroBlock data can be download from Vergopolan e al. (2021). The SMCI data can be download from Shangguan et al. (2022). The MODIS surface albedo product can be download from Schaaf and Wang (2021). The MODIS Land Surface Temperature and Emissivity (MOD21) product can be download at Hulley and Hook (2017).

# Acknowledgments

This research were supported by Guangdong Major Project of Basic and Applied Basic Research (2021B0301030007), the Natural Science Foundation of China under Grants (42205149, 42075158, 42375166, 42375144, 42105144), Guangdong Basic and Applied Basic Research Foundation (2024A1515011760, 2024A1515010283), the Southern Marine Science and Engineering Guangdong Laboratory (Zhuhai) (No. SML2023SP216), and the Natural Science Foundation of Guangdong Province (Grant 2023A1515011541).

# References

A hess-22-3515-2018   
States). Climate and Global Dynamics Division. Retrieved from https:/www.osti.gov/biblio/442360   
Breiman, L. (2001). Random forests. Machine Learning, 45(1), 532. htps://doi.org/10.1023/A:1010933404324   
C  . H.  J eBChar at /10   
Chn T   
statodtaveoeIteal JuraCaty,47hts:/doig10.00o3   
in Earth System Models. Water Resources Research, 51(8), 59295956. https://doi.org/10.1002/2015WR017096   
C oo 0 2002JD003118   
drometeorology, 6(4), 483496.https://doi.org/10.1175/jhm409.1   
Y 2019MS001784   
a Y. in Atmospheric Sciences, 14(4), 433460. https://doi.org/10.1007/s00376-997-0063-4   
DY. Meteorological Society, 84(8), 10131024. https://doi.org/10.1175/BAMS-84-8-1013 57759-8 NCA. CA CNoB--10610/XABT $3 8 7 { + } { \mathrm { S T R } } ~ $ www.osti.gov/biblio/5733868   
D H  X. Analysis and Machine Intelligence, 38(2), 295307. https://doi.org/10.1109/tpami.2015.2439281   
T. org/10.1007/s00382-021-05773-1   
Dr J Geoscience and Remote Sensing, 28(5), 963969. https://doi.org/10.1109/36.58986   
9(4), 405419. https:/doi.org/10.1080/02693799508902046   
. Environmental Research Letters, 15(10), 104056. https://doi.org/10.1088/1748-9326/abb051   
Resources Research, 39(12). https://doi.org/10.1029/2003wr002504 387405.https://doi.org/10.5194/gmd-7-387-2014   
A 2009.08.016   
Applied Climatology, 132(1), 287300. https://doi.org/10.1007/s00704-017-2088-7   
G 0 6226-1 System Sciences, 21(2), 10511062. https://doi.org/10.5194/hess-21-1051-2017   
G Resources, 40(1), 467490. https://doi.org/10.1146/annurev-environ-102014-021217   
H D , 62736289. https://doi.org/10.5194/gmd-14-6273-2021 ouoaro0 Research, 52(10), 82178237. https://doi.org/10.1002/2016WR019034   
CCha  atS :o0.8/   
of the Royal Meteorological Society, 146(730), 19992049. https://doi.org/10.1002/qj.3803 https://doi.org/10.1029/2022JD036449   
Hul 0 V006 atase ASESILanoc rectivrchivCenerp:/oir10.5067//DD.00   
L h 1520-0442(2002)015<1731:sdodti>2.0.co;2   
119, 3248. https://doi.org/10.1016/j.envsoft.2019.05.001   
Ji P. Atmospheres, 122(22), 1207712092. https://doi.org/10.1002/2017JD027366   
J D . Reports, 11(1), 17956.https://doi.org/10.1038/s41598-021-97432-y   
.H .   
2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html   
A basin scales. Water Resources Research, 55(2), 11291152. https://doi.org/10.1029/2018WR023521   
(94)90013-2 Bulletin of the American Meteorological Society, 99(4), 791803. https://doi.org/10.1175/bams-d-17-0046.1   
plications. Bulletinf theAmerican Meteorological Society, 86(2), 2534https:/doi.org/10.1175/BAMS-8--225 pic bilsar, e20R0t:o10.09/201   
L HY Society, 103(3), E873E888. https://doi.org/10.1175/BAMS-D-20-0148.1   
L. 5281/zenodo.13151224   
L . and machine learning. Earth System Science Data, 14(12), 52675286. https://doi.org/10.5194/essd-14-5267-2022   
. Journal of Hydrology, 605, 127301. https://doi.org/10.1016/j.jhydrol.2021.127301 00154.1   
L e2021EF002500. https:/doi.org/10.1029/2021EF002500 bright surface at $3 0 \mathrm { m }$ ear-sky daysusiERE data Inteaal ouralDigial Earth, 16(2,317434.https:/doiorg101080 17538947.2023.2263421 the IEEE Conference on Computer Vision and Pattern Recognition Workshops (pp. 136144). climate construction. pj Climate and Atospheri Science, 7(1), 131. https://doi.org/10.1038/s41612-024-00679-1 Hydrometeorology, 7(2), 217234. https://doi.org/10.1175/JHM548.1 Geophysical Research, 104(D16), 1955919567. https://doi.org/10.1029/1999JD900055   
4(3), 119. https://doi.org/10.1016/0038-092X(60)90062-1   
L observatory in China. Vadose Zone Journal, 17(1), 121. https://doi.org/10.2136/vzj2018.04.0072   
Regions Science and Technology, 55(1), 130140. https://doi.org/10.1016/j.coldregions.2008.07.009   
. https://doi.org/10.1175/jcli-d-12-00821.1 climate change simulations. Nature Climate Change, 7(11), 764773. https://doi.org/10.1038/nclimate3418   
M High Mountain Asia. Water Resources Research, 56(11), e2020WR027472. https://doi.org/10.1029/2020WR027472   
atabseJoalAeicanOceeolgy,97 89710hts//oiorg10.175/TE--100. Basin. Water Resources Research, 52(5), 35473562. https://doi.org/10.1002/2015WR017963   
s00382-020-05302-6   
Advances in Modeling Earth Systems, 13(10), e2021MS002509. https://doi.org/10.1029/2021ms002509   
al   
Journal of Hydrometeorology, 7(4), 724738. https://doi.org/10.1175/jhm517.1   
sandingordata-driveEar syste cieceature, 566(7743, 19504https:/doi.rg/10.108/s1586-19-912-   
Journal of Hydrology, 594, 125945. https://doi.org/10.1016/j.jhydrol.2020.125945 Hydrometeorology, 21(1), 93108. https:/doi.org/10.1175/JHM-D-19-0109.1   
  
Sc   02TerAai obal500 a  n Distributed Active Archive Center. https:/doi.org/10.5067/MODIS/MCD43A3.061 u joc.655 Earth Systems, 7(4), 16931715. https://doi.org/10.1002/2015MS000510 el0   
Shangguan, W., Li, Q., & Shi, G. (2022). A $1 ~ \mathrm { k m }$ daily soil moisture dataset over China based on situ measurement (20002020) [Dataset]. National Tibetan Plateau/Third Pole Environment Data Center. https:/doi.org/10.11888/Terre.tpdc.272415   
org/10.1002/2014WR015686 Computer Vision and Pattern Recognition (pp. 35163525). and subtropical artificial coniferous forest sites in China by CoLM. Plateau Meteorology, 27(5), 967977. MountaiAsia basins.Envirnental Resear Comiations, 312), 11003.https:/doi.rg/10.1088/25157620ac0 isprsjprs.2023.12.011   
H ivyary   
TJ 1016/j.jhydrol.2016.12.058   
18-2825-2018   
T odelJoaeyalre5( e20016h:/or10.09/20   
T comprehensiveuncertainty quantification. Scientific Data, 8(1), 190 https://doi.org/10.1038/s41597-021-00973-0   
T H River Basin from 1983 to 2019. Scientific Data, 9(1), 16. https://doi.org/10.1038/s41597-022-01123-w   
approach. Journal of Hydrology, 330(34), 621640. https://doi.org/10.1016/j.jhydrol.2006.04.030 mosturedataset or the conterinous US.Scientfic Data, 8(1), 64.https://doi.org/10.1038/s41597-021-010502 bas soosuvehealUniState 1.) [atase enht:/oirg/10.28/ze.20725 Systems, 3, 434447. Research, 57(4), e2020WR029308. https://doi.org/10.1029/2020wr029308 cns5864:/oi10.19TGRS.019.9 Climatology, 143(1), 521531. https://doi.org/10.1007/s00704-020-03437-4 Climatology, 33(7), 17071719. https:/doi.org/10.1002/joc.3544 meteorology, 18(2), 335348. https://doi.org/10.1175/jhm-d-16-0054.1 States. Journal of Geophysical Research, 107(D20), ACL6-1ACL6-15. https://doi.org/10.1029/2001jd000659   
2010WR010090 Xu L multimodel ensembles in China. Earth and Space Science, 6(12), 25082524. https://doi.org/10.1029/2019ea000995 X e2020JD034131. https://doi.org/10.1029/2020JD034131 map based on latest topography datasets [Dataset]. http://hydro.is.u-tokyo.ac.jp/\~yamadai/MERIT_Hydro evations. Geophysical Research Letters, 44(11), 58445853. https://doi.org/10.1002/2017GL072874 Y https://doi.org/10.1109/TGRS.2018.2838143 P 0 . tpdc.300398 . modelling. Remote Sensing of Environment, 115(5), 11711187. htps://doi.org/10.1016/j.rse.2011.01.001 C   
1029/2021MS002654   
14391457. https://doi.org/10.1029/2017MS001264 Y CMIP5. Advances in Climate Change Research, 11(3), 239251. htps://doi.org/10.1016/j.accre.2020.08.001