# POSTCAST: GENERALIZABLE POSTPROCESSING FOR PRECIPITATION NOWCASTING VIA UNSUPERVISED BLURRINESS MODELING

Junchao Gong1, 2∗, Siwei $\mathbf { T } \mathbf { u } ^ { 2 , 3 }$ ∗, Weidong Yang2, 3∗, Ben Fei2, 4†, Kun Chen2, 3, Wenlong Zhang2   
Xiaokang $\mathbf { Y a n g ^ { 1 } }$ , Wanli Ouyang2, Lei $\mathbf { B } \mathbf { a } \mathbf { i } ^ { 2 \dagger }$   
1Shanghai Jiao Tong University 2Shanghai Artificial Intelligence Laboratory   
3Fudan University 4The Chinese University of Hong Kong

# ABSTRACT

Precipitation nowcasting plays a pivotal role in socioeconomic sectors, especially in severe convective weather warnings. Although notable progress has been achieved by approaches mining the spatiotemporal correlations with deep learning, these methods still suffer severe blurriness as the lead time increases, which hampers accurate predictions for extreme precipitation. To alleviate blurriness, researchers explore generative methods conditioned on blurry predictions. However, the pairs of blurry predictions and corresponding ground truth need to be generated in advance, making the training pipeline cumbersome and limiting the generality of generative models within blur modes that appear in training data. By rethinking the blurriness in precipitation nowcasting as a blur kernel acting on predictions, we propose an unsupervised postprocessing method to eliminate the blurriness without the requirement of training with the pairs of blurry predictions and corresponding ground truth. Specifically, we utilize blurry predictions to guide the generation process of a pre-trained unconditional denoising diffusion probabilistic model (DDPM) to obtain high-fidelity predictions with eliminated blurriness. A zero-shot blur kernel estimation mechanism and an auto-scale denoise guidance strategy are introduced to adapt the unconditional DDPM to any blurriness modes varying from datasets and lead times in precipitation nowcasting. Extensive experiments are conducted on 7 precipitation radar datasets, demonstrating the generality and superiority of our method.

# 1 INTRODUCTION

Precipitation nowcasting, which mostly depends on radar echo data, plays a vital role in predicting local weather conditions for up to six hours (CLIMA & TE). Accurately predicting precipitation events is one of the core tasks in weather prediction. It could mitigate the socioeconomic impacts of extreme precipitation events and serve as a critical tool for transportation management, agricultural productivity, and other aspects. Hence, many excellent methods have been proposed in recent years.

Traditional methods for radar-based precipitation nowcasting rely on statistical models and physical assumptions (del Moral et al., 2018; Woo & Wong, 2017). Although these methods have the advantage of computational efficiency and high explainability, the chaotic and nonlinear nature of short-term precipitation means that the various physical and statistical assumptions introduced in traditional methods have inherent limitations. These methods are only suitable for cases with smooth and simple motion patterns over short periods. Therefore, researchers explore the use of deep learning to mine the spatiotemporal correlations in precipitation nowcasting. These methods treat precipitation as a task of spatiotemporal prediction, predicting future radar echoes given the sequence of historical observations. By designing modules to better model the spatiotemporal dynamics in precipitation nowcasting, many attempts have provided solid improvements in the evaluation of Critical Success Index (CSI) (Shi et al., 2015; Wang et al., 2022; Gao et al., 2022b;a). However, they often suffer from severe blur when the lead time of predictions increases (Gong et al.). Such blur hinders the predictions from containing local patterns that represent small-scale weather systems which are usually correlated to extreme precipitation events (Ravuri et al., 2021). Over the past 50 years, these extreme precipitations have caused 1.01 million related deaths, and over $\mathrm { U S } \$ 2.84$ trillion economic losses. It results in continuous efforts to mitigate the blur in long-term predictions (Douris & Kim, 2021).

![](images/d341e0301e84770fa28e947052fde44768e68680bcaabfb6b4b29843647a2e43.jpg)  
Figure 1: Left: Previous methods require two stages to generate predictions with local weather patterns, which generate (GT, blurry prediction) pairs in stage 1 and apply these pairs to supervise the training of conditional generative models in stage 2. Right: We propose to directly train an unconditional DDPM to convert blurry predictions into the distribution of ground truths.

To avoid blurry predictions, researchers have proposed to utilize probabilistic methods to generate future radar echoes. Probabilistic methods, such as generative adversarial networks (GAN) or diffusion models (DM), sample different latent variables to express the stochasticity of chaotic future weather systems, enabling them to capture local weather patterns instead of the smooth mean value predicted in deterministic methods mentioned above (Ravuri et al., 2021; Gao et al., 2024; Zhao et al., 2024). Furthermore, to simultaneously take advantage of probabilistic and deterministic modeling, recent methods utilize blurry predictions to capture the global movement of precipitation cloud clusters and harness probabilistic components to predict small-scale systems (Gong et al.; Yu et al., 2024; Zhang et al., 2023). However, these deterministic and probabilistic coupling methods also have several challenges. First, the modeling of local patterns is formulated as a prediction task given historical observations and blurry predictions. This formulation introduces the probabilistic model to solve a complex problem including the spatiotemporal correlations between historical observations and blurry predictions. As this formulation raises a complex spatiotemporal modeling task, previous methods train separate probabilistic models for different datasets, different deterministic models, and different lead times, which hampers the generalization capabilities of models. For instance, these methods require retraining when transferred from Shanghai to Hong Kong, as the deterministic models and observations applied by the local Meteorological Bureaus are different. Second, the coupling nowcasting methods have a complex training process. To train the probabilistic component, the blurry predictions and the corresponding ground truth are required to be provided in advance (Gong et al.; Yu et al., 2024; Zhang et al., 2023). As a result, the training process usually contains two or three stages to prepare blurry predictions for the probabilistic model as shown in Figure 1. In summary, the flexibility of predicting precipitation with a deterministic and probabilistic coupling method is limited.

Instead of capturing local patterns by probabilistic predicting, we propose to rethink the blurry predictions from a direct perspective. The blurry predictions could be recognized as the results of blur kernels acting on the predictions with the distribution of real-world data. As shown in Appendix A.2, the blur kernels $\kappa _ { S , T , M }$ are related to sample $S$ , lead time of predictions $T$ and deterministic model $M$ . Thus, we could obtain predictions without blurriness by solving the inverse of blur kernel $\kappa _ { S , T , M }$ . This perspective can lead to a totally different training paradigm to recover local weather patterns.

Motivated by the idea of deblurring, we propose our PostCast. The blur kernel $\kappa _ { S , T , M }$ can be obtained by unsupervised estimation, which alleviates the burden of generating blurry predictions by complex spatiotemporal modeling. Besides, the process of obtaining the inverse solution of blur kernel $\kappa _ { S , T , M }$ is generalizable, enabling our method to be flexibly applied in various datasets, deterministic models, and time steps. Specifically, our PostCast is a unified framework that integrates the generative prior inherent in the pre-trained diffusion model with zero-shot blur kernel estimation mechanism and auto-scale denoise guidance strategy to tackle blurry predictions across various datasets, models, and prediction lengths. Firstly, we utilize the pre-trained unconditional diffusion model on ImageNet from (Nichol & Dhariwal, 2021) for better initialization and fine-tune this diffusion model on five precipitation datasets to enrich it with generative prior that can be utilized to generate high-quality precipitations. After the unconditional diffusion model is finetuned, we can utilize blurry predictions to guide the sampling process. In every sampling step, the diffusion model first generates a clean precipitation image $\tilde { x } _ { 0 }$ from the noisy precipitation image $x _ { t }$ by estimating the noise in $x _ { t }$ . We can add guidance with blurry predictions given by spatiotemporal prediction models on this intermediate variable $\tilde { x } _ { 0 }$ to control the sampling process of the diffusion model. Since blurry prediction undergoes unknown degradation, a zero-shot blur kernel estimation mechanism and an auto-scale denoise guidance strategy are formulated to adaptively simulate this unknown degradation by kernel $\kappa _ { S , T , M }$ at any blur modes. The parameters of the optimizable blur kernel are randomly initialized and optimized by the gradient of the distance metric between blurry prediction and the intermediate variable $\tilde { x } _ { 0 }$ after the optimizable blur kernel. In this way, clean precipitation predictions guided by blurry predictions will be obtained after the sampling process of the diffusion model. Additionally, our method could also obtain the blur kernels that convert clean precipitation predictions into blurry ones, demonstrating the effectiveness of our optimized blur kernel. We demonstrate that our PostCast enhances the blurry predictions of existing methods on several precipitation datasets. Moreover, our PostCast can be adapted to a wide range of sample $S$ , lead time of predictions $T$ , and deterministic model $M$ .

# 2 RELATED WORK

# 2.1 PRECIPITATION NOWCASTING

Notable progress has been achieved by applying deep learning in precipitation nowcasting (Chen et al., 2023; Han et al., 2024b; Xu et al., 2024; Han et al., 2024a; Gong et al., 2024). The initial attempts are deterministic methods focusing on spatiotemporal modeling. Researchers explore different spatiotemporal modelling structures such as RNN (Shi et al., 2015; Wang et al., 2022), CNN (Gao et al., 2022a; Tan et al., 2023), and Transformer (Gao et al., 2022b). However, these methods have a shortage of blurry predictions, which hamper the nowcasting of extreme events. Probabilistic methods are proposed to alleviate blurriness (Ravuri et al., 2021; Gao et al., 2024; Zhao et al., 2024). To further enhance precipitation nowcasting with accurate global movements, later methods combine blurry predictions with probabilistic models. DiffCast (Yu et al., 2024), and CasCast (Gong et al.) exploit how to generate small-scale weather pattern conditioning on the blurry predictions. Although these deterministic-probabilistic coupling methods achieve both global accuracy and local details, they suffer from repeating training for different contexts and require blurry predictions as data for training. From the perspective of deblur, Our method is proposed to simplify the complex training process and enhance the generality for wide use in different contexts.

# 2.2 IMAGE DEBLUR WITH DIFFUSION MODELS

Diffusion-based models have been widely investigated in image deblurring tasks since it is capable of generating high-quality clean images (Song & Ermon, 2019; Ho et al., 2020; Song & Ermon, 2020; Fei et al., 2023). As a pioneering work, a U-Net architecture is trained in (Ho et al., 2020) with a denoising objective to iteratively refine the generated image starting from pure Gaussian noise. For instance, Austin et al. (2021) introduced Discrete Denoising Diffusion Probabilistic Models (D3PMs) as a way to generalize the multinomial diffusion model by incorporating nonuniform transition probabilities.

Diffusion models can be conditioned on class labels or blurry images to further enhance the performance of deblurring effects (Dhariwal & Nichol, 2021; Saharia et al., 2022). Ren et al. (2023) proposes the icDPM, which can better understand the blur and recover the clean image with the blurry input and guidance from the latent space of a regression network. However, these methods merely use the blurry image as a form of guidance, rather than attempting to simulate the blurriness itself, which renders them incapable of achieving a more precise and complete removal of the blur.

![](images/7a9b086c00bec5677b5dead8939a5a4ee1e683b7d63104331451d4dce6afa111.jpg)  
Figure 2: Overview of PostCast for diffusion-based precipitation predictions deblurring. (a) Unconditional diffusion model trained on 5 datasets is used to eliminate noise and estimate $\tilde { x } _ { 0 }$ at every reverse step $t$ , while an optimizable blur kernel is utilized to simulate the blur contained in the blurry image $y ^ { \prime }$ . PostCast introduces a distance metric at each step of the reverse process to quantify the loss between the blurry image $y ^ { \prime }$ and the generated image $\tilde { x } _ { 0 }$ after the blur kernel. (b) The Sampling process integrates a pre-trained diffusion model with guidance from the distance function. The gradient could be employed for updating and simulating a more accurate blur kernel.

Our model attempts to simulate and update the blur kernel and guidance scale in real-time by introducing the guidance of blurry predicted images to form an unconditional diffusion model. The simulation of blur making our model suitable for the general dataset while generating clean precipitation images with rich and accurate details.

# 3 METHOD

In precipitation nowcasting, the increasing blurriness with lead time is a crucial problem to be solved, as the blurriness impedes the accurate spatiotemporal modeling of small-scale weather patterns, which are related to most extreme precipitation events. Previous methods, utilizing the pairs of blurry predictions and observations to train models for the predictions of local weather patterns, are challenged to generalize well to blur modes that do not appear in training. Instead of directly predicting small-scale weather patterns by conditioning on historical observations and blurry predictions, we propose a new pipeline composed of estimating the blurriness in precipitation nowcasting directly and deblurring the blurry predictions with an unconditional diffusion model.

# 3.1 EXPLICITLY MODELING OF THE BLURRINESS IN PRECIPITATION NOWCASTING

There are many blur modes in blurry predictions of precipitation. On the one hand, the blurriness in predictions varies depending on the changes in lead time or fluctuations in weather conditions, influencing both the future probabilities and magnitudes of future changes. On the other hand, demonstrated by the visualizations in Appendix A.2, the differences in spatiotemporal modeling also have impacts on blurriness.

We first propose to explicitly model these blur modes in precipitation nowcasting with a unified formulation:

$$
y ^ { \prime } = c o n v ( \mathcal { K } _ { S , T , M } , y ) .
$$

The above equation means that the blurry prediction $y ^ { \prime }$ is recognized as implementing a convolution operation on the prediction $y$ with local weather patterns similar to observations. $\kappa _ { S , T , M }$ , represented by a $n \times n$ learnable matrix, is the kernel of convolution. The parameters of $\kappa _ { S , T , M }$ varies according to sample $( S )$ , lead time $( T )$ , and prediction model $( M )$ , as blur modes are influenced by weather conditions, lead time, and spatiotemporal modeling.

# 3.2 UNSUPERVISED DEBLUR FOR ANY BLUR MODES IN PRECIPITATION NOWCASTING

Inspired by the formulation of Equation 1, fuzzy prediction could be tackled by solving the fuzzy inverse problem $\kappa _ { S , T , M } ^ { - 1 }$ . However, in precipitation nowcasting, weather conditions vary with space and time, lead time changes in different application scenarios, and spatiotemporal modeling continuously advances. As a result, it is prohibited to generalize to all blur modes in precipitation nowcasting by supervised training with pairs composed of blurry predictions and observations.

To cope with countless blur modes in precipitation nowcasting, we proposed an unsupervised deblurring method based on a pre-trained unconditional diffusion model. Specifically, there is a zeroshot blur estimation mechanism and an auto-scale gradient guidance strategy to generalize our method to any blur modes in precipitation nowcasting.

As shown in Figure 2, our method adds guidance with the blur kernel $\kappa _ { S , T , M }$ and blurry prediction $y ^ { \prime }$ in each reverse step of the pre-trained diffusion model. The parameter of $\kappa _ { S , T , M }$ is randomly initialized and dynamically optimized at each step of the sampling process. In each reverse steps, there are two parts named “Adding Guidance” and “Parameter Update”, respectively. During “Adding Guidance”, the generated radar image $\tilde { x } _ { 0 }$ from pre-trained DDPM undergoes convolution function with blur kernel $\mathrm { ~ \mathcal ~ { ~ K ~ } ~ } _ { \varphi } ^ { t \mathrm { ~ 1 ~ } }$ to establish a distance metric $\mathcal { L }$ with $y ^ { \prime }$ . Guidance from the blurry prediction ensures the accuracy of the model’s deblurring process through “Parameter Update”, while the blur kernel connects the blurry prediction $y ^ { \prime }$ and the generated radar image $\tilde { x } _ { 0 }$ . To implement our zeroshot blur estimation mechanism, we employ $\nabla _ { \varphi } \mathcal { L } _ { \varphi , \tilde { x } _ { 0 } }$ , the gradients of distance metric $\mathcal { L }$ respect to kernel parameter $\varphi _ { t }$ , to estimate the blur kernel from scratch by dynamically updating the parameter itself. Additionally, the distance metric $\mathcal { L }$ also provides the gradients respect to $x _ { t }$ , $\nabla _ { \tilde { x } _ { 0 } } \mathcal { L } _ { \varphi , \tilde { x } _ { 0 } }$ , which is utilized to guide the sampling of $x _ { t - 1 }$ .

Specifically, the sampling process of the diffusion model transforms distribution $p _ { \theta } ( x _ { t - 1 } | x _ { t } )$ into conditional distribution $p _ { \theta } ( x _ { t - 1 } | x _ { t } , y ^ { \prime } )$ . Previous work (Dhariwal & Nichol, 2021) have derived the conditional transformation formula in the reverse process:

$$
\begin{array} { r l } & { \log p _ { \theta } ( x _ { t } | x _ { t + 1 } , y ^ { \prime } ) = \log \left( p _ { \theta } ( x _ { t } | x _ { t + 1 } ) p ( y ^ { \prime } | x _ { t } ) \right) + N _ { 1 } } \\ & { \qquad \approx \log p _ { \theta } ( z ) + N _ { 2 } \ z \sim \mathcal { N } ( z ; \mu _ { \theta } ( x _ { t } , t ) + \Sigma \nabla _ { x _ { t } } \log p ( y ^ { \prime } | x _ { t } ) | _ { x _ { t } = \mu } , \Sigma I ) , } \end{array}
$$

where $N _ { 1 } = \log p _ { \theta } ( y ^ { \prime } | x _ { t + 1 } ) , N _ { 2 }$ is a constant related to the gradient term $\nabla _ { x _ { t } } \log { p ( y ^ { \prime } | x _ { t } ) } | _ { x _ { t } = \mu }$ . And the variance of the reverse process $\Sigma = \Sigma _ { \theta } ( x _ { t } )$ is set as a constant. Based on this derivation, reverse process $p _ { \theta } ( x _ { t - 1 } | x _ { t } , y ^ { \prime } )$ integrates the gradient to update the mean $\mu _ { \theta } ( x _ { t } , t )$ generated from the pretrained DDPM. We exploit the gradient of distance metric $\mathcal { L }$ to approximate the value of $\nabla _ { x _ { t } } \mathbf { \bar { l o g } } p ( y ^ { \prime } | x _ { t } )$ :

$$
\nabla _ { x _ { t } } \log { p ( y ^ { \prime } | x _ { t } ) } | _ { x _ { t } = \mu } = - s \nabla _ { x _ { t } } \mathcal { L } ( \mathcal { K } _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) , y ^ { \prime } ) .
$$

Among them, $s$ is the scaling factor employed to control the degree of guidance and plays a vital role in the quality of radar image generation. However, as there are numerous blur modes in precipitation nowcasting, it is difficult to set the guidance scale $s$ for each blurry mode. Instead, we propose an auto-scale gradient guidance strategy to adaptively derive $s$ for any blurry prediction from an empirical formula:

$$
s = - \frac { ( x _ { t } - \mu ) ^ { T } g + C } { \mathcal { L } ( \mathcal { K } _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) , y ^ { \prime } ) } ,
$$

where $g$ refers to the $\nabla _ { x _ { t } } \log { p ( y ^ { \prime } | x _ { t } ) } | _ { x _ { t } = \mu }$ and $C = \log p ( y ^ { \prime } | x _ { t } ) | _ { x _ { t } = \mu }$ . The detailed derivation process of $s$ is shown in Appendix A.4.

The details of PostCast are shown in Algorithm 1. PostCast undergoes $T$ reverse steps to gradually restore pure Gaussian noise $x _ { T } \sim \mathcal { N } ( 0 , I )$ to high-quality precipitation images.

Algorithm 1 Guided diffusion model with the guidance of blurry prediction $y ^ { \prime }$ . An unconditional diffusion model $\epsilon _ { \theta } ( x _ { t } , t )$ fine-tuned on 5 datasets is given.

Input: Blurry prediction $y ^ { \prime }$ , optimized blur kernel $\kappa$ with parameters $\varphi$ , learning rate $l$ , guidance scale $s$ distance metric $\mathcal { L }$ .

Output: Deblurred prediction $x _ { 0 }$ conditioned on $y ^ { \prime }$ . Sample $x _ { T }$ from $\mathcal { N } ( 0 , I )$

1: for all t from T to 1 do   
2: $\begin{array} { r } { \tilde { x } _ { 0 } = \frac { x _ { t } } { \sqrt { \bar { \alpha } _ { t } } } - \frac { \sqrt { 1 - \bar { \alpha } _ { t } } \epsilon _ { \theta } ( x _ { t } , t ) } { \sqrt { \bar { \alpha } _ { t } } } } \end{array}$   
3: $\mathcal { L } _ { \varphi , \tilde { x } _ { 0 } } = \mathcal { L } ( y ^ { \prime } , \mathcal { K } _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) )$   
4: $\begin{array} { r } { s = - \frac { ( x _ { t } - \mu ) ^ { T } g + C } { \mathcal { L } ( \mathcal { K } _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) , y ^ { \prime } ) } } \end{array}$   
5: x˜0 ← x˜0 − √s(1−α¯t) ∇x˜0 Lφ,x˜0   
6: µ˜t = α¯t−11−α¯t βt x˜0 + √α¯t(1−α¯t−1) x t   
7: β˜t = 1−α¯t−1 β 1−α¯t   
8: Sample $x _ { t - 1 }$ from $\mathcal { N } ( \tilde { \mu } _ { t } , \tilde { \beta } _ { t } I )$   
9: $\varphi  \varphi - l \nabla _ { \varphi } \mathcal { L } _ { \varphi , \tilde { x } _ { 0 } }$   
10: end for   
11: return $x _ { 0 }$

For each reverse steps $t$ , mean $\mu _ { \theta } ( x _ { t } , t )$ is integrated with $\nabla _ { x _ { t } } \log { p ( y ^ { \prime } | x _ { t } ) }$ to sample $x _ { t - 1 }$ . The blur kernel parameter $\varphi$ which is related to reverse step $t$ is dynamically updated by the gradients of distance metric $\mathcal { L } _ { \varphi , \tilde { x } _ { 0 } }$ . The optimizable blur kernel ${ \bar { \kappa _ { \varphi } ^ { t } } }$ and auto-scale guidance factor $s$ enable the model to achieve blur simulation and flexibly eliminate blurriness for any blur modes in precipitation nowcasting.

# 4 EXPERIMENTS

This section includes the setups of the experiments and the analysis of the results. We begin with implementation details in Section 4.1, and evaluation metrics in Section 4.2. In Section 4.3, 4.4, and 4.5, we present comprehensive experiments exhibiting the high generability of PostCast to enhance the extreme part of predictions generated by classical spatiotemporal methods. Finally, the ablation study of PostCast and further analysis of the blur kernel $\kappa _ { S , T , M }$ and auto-scale guidance are presented in Section 4.6.

# 4.1 IMPLEMENTING DETAILS

We uniformly resize the radar images from all datasets to $2 5 6 \times 2 5 6$ . Five datasets, including SEVIR (Veillette et al., 2020), HKO7 (Shi et al., 2017), TAASRAD19 (Franch et al., 2020), Shanghai (Chen et al., 2020), and SRAD2018 (SRAD, 2018), are selected to train the unconditional DDPM, while the other datasets (SCWDS CAP30 (Na et al., 2021), SCWDS CR (Na et al., 2021), MeteoNet (Larvor & Berthomier, 2021)) are prepared for out-of-dataset testing to evaluate the generalization of each method. More details of each dataset can be found in Appendix A.6. We follow (Dhariwal & Nichol, 2021) to train our DDPM model. We utilize the pre-trained unconditional diffusion model on ImageNet for better initialization and fine-tune it on SEVIR, HKO7, TAARSARD19, Shanghai, and SRAD2018 using AdamW with $\beta _ { 1 } = 0 . 9$ and $\beta _ { 2 } = 0 . 9 9 9$ in 16-bit precision with loss scaling, while keeping 32-bit weights, Exponential Moving Average (EMA), and optimizer state. We use an EMA rate of 0.9999 for all experiments. We use PyTorch, and train the models on NVIDIA Tesla A100. Our PostCast uses a blur kernel with a size of $9 \times 9$ . We use the same noise schedule as for training. To recover the prediction with a distribution of real observation, we implement our method with 1000 step DDPM. The cosine learning rate policy is used with initial learning rates 0.0002 for PostCast and the $\beta _ { t }$ we utilize undergoes a linear increase from $\beta _ { 1 } = 1 0 ^ { - 4 }$ to $\beta _ { T } = 0 . 0 2$ .

# 4.2 EVALUATION METRIC

Following (Zhang et al., 2023), we choose the Critical Success Index (CSI) for evaluation. In the field of meteorology, CSI assesses consistency and accuracy between precipitation predictions and observed results. For each dataset, the thresholds with the highest intensity are selected to quantitively evaluate the accuracy of predictions for extreme events. The blurriness in deterministic predictions influences the modeling of small-scale patterns, which are usually correlated to extreme precipitation events. The details of evaluated threshold $\tau$ are given in Appendix. A.5. Before calculating CSI, we begin by setting the predicted and observed pixel values less than $\tau$ to 0 otherwise 1. These binary values enable us to determine the true positive $( \mathrm { T P } )$ , false negative (FN), and true negative (TN) counts. The formulation of CSI is: = T PT P+F N+F P . The CSI value varies between 0 and 1, with values approaching 1 indicating a higher level of agreement between the predicted and observed results.

![](images/481d4ade4d2c01f7efc2fbaffd0a5bf8293bbcff455232d8c474d02b9ed5a10e.jpg)  
Figure 3: Visualization of applying our PostCast on 5 datasets at time step 12 when the spatiotemporal prediction model is TAU.

Table 1: The CSI scores of the highest thresholds evaluated by P1 (max pooling 1), P4 (max pooling 4), and P16 (max pooling 16) at time step 12 (about 1 hour lead time).   

<table><tr><td rowspan="2">Model</td><td colspan="3">SEVIR</td><td colspan="3">HKO7</td><td colspan="3">TAASRAD19</td><td colspan="3">Shanghai</td><td colspan="3">SRAD2018</td></tr><tr><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td></tr><tr><td>TAU</td><td>0.008</td><td>0.014</td><td>0.028</td><td>0.051</td><td>0.064</td><td>0.104</td><td>0.010</td><td>0.017</td><td>0.021</td><td>0.023</td><td>0.029</td><td>0.040</td><td>0.031</td><td>0.028</td><td>0.025</td></tr><tr><td>+ours</td><td>0.043</td><td>0.074</td><td>0.163</td><td>0.060</td><td>0.127</td><td>0.289</td><td>0.044</td><td>00.072</td><td>0.127</td><td>0.051</td><td>0.102</td><td>0.216</td><td>0.100</td><td>0.136</td><td>0.170</td></tr><tr><td>PredRNN</td><td>0.013</td><td>0.014</td><td>0.017</td><td>0.006</td><td>0.008</td><td>0.018</td><td>0.008</td><td>0.010</td><td>0.012</td><td>0.009</td><td>0.012</td><td>0.020</td><td>0.025</td><td>0.044</td><td>0.051</td></tr><tr><td>+ours</td><td>0.059</td><td>0.083</td><td>0.161</td><td>0.050</td><td>0.110</td><td>0.266</td><td>0.038</td><td>0.064</td><td>0.138</td><td>0.031</td><td>0.069</td><td>0.167</td><td>0.086</td><td>0.139</td><td>0.256</td></tr><tr><td>SimVP</td><td>0.015</td><td>0.016</td><td>0.024</td><td>0.042</td><td>0.049</td><td>0.067</td><td>0.000</td><td>0.000</td><td>0.002</td><td>0.025</td><td>0.030</td><td>0.060</td><td>0.037</td><td>0.049</td><td>0.047</td></tr><tr><td>+ours</td><td>00.045</td><td>0.069</td><td>0.140</td><td>0.054</td><td>0.116</td><td>0.264</td><td>021</td><td>0.035</td><td>051</td><td>0.044</td><td>0.094</td><td>0.212</td><td>0.109</td><td>0..172</td><td>0.272</td></tr><tr><td>EarthFormer</td><td>0.032</td><td>0.024</td><td>0.023</td><td>0.025</td><td>0.025</td><td>0.035</td><td>0.019</td><td>0.021</td><td>0.028</td><td>0.021</td><td>0.029</td><td>0.055</td><td>0.036</td><td>0.034</td><td>0.040</td></tr><tr><td>+ours</td><td>00.045</td><td>0.070</td><td>0.131</td><td>0.066</td><td>0.125</td><td>0.257</td><td>0.044</td><td>0.067</td><td>0.143</td><td>0.048</td><td>0.098</td><td>0.226</td><td>0.095</td><td>0.155</td><td>0.276</td></tr></table>

# 4.3 EVALUATION ON MULTIPLE DATASETS

Table 1 presents the quantitive evaluation results of our method’s performance gain for extreme precipitation nowcasting. Specifically, TAU (Tan et al., 2023), PredRNN (Wang et al., 2022), SimVP (Gao et al., 2022a), and EarthFormer (Gao et al., 2022b) are all independently trained on the evaluated datasets. These five datasets are used to train our unconditional DDPM, which makes this evaluation in-domain. As shown in Table 1, our method can be applied to all of these prediction methods including RNN-based, CNN-based, and Transformer-based. It demonstrates that our method is not sensitive to the way how the spatiotemporal correlations are modeled. On each dataset, there are significant improvements in extreme precipitation evaluation when applying our method, which is attributed to the local weather patterns recovered by our method as exhibited in Figure 3. Besides, it reveals the potential of our method to adapt to different blur modes in precipitation nowcasting related to datasets. In summary, PostCast demonstrates outstanding improvement across different prediction models and datasets, proving its effectiveness and flexibility in recovering local weather patterns.

![](images/c6224b91880c316f666f92b83c674300c93a6a880423991b5290b746849b0684.jpg)  
Figure 4: Left: Visualizations on SEVIR. Right: Visulizations on HKO7. Both blurry predictions are given by model TAU. The lead times of predictions are 30 minutes, 60 minutes, and 90 minutes.

Table 2: The CSI scores of the highest thresholds evaluated by P16 (max pooling 16) at different lead times.   

<table><tr><td rowspan="2">Model</td><td colspan="3">HKO7</td><td colspan="3">SEVIR</td><td rowspan="2">Model</td><td colspan="3">HKO7</td><td colspan="3">SEVIR</td></tr><tr><td>30min</td><td>60min</td><td>90min</td><td>30min</td><td>60min</td><td>90min</td><td>30min</td><td>60min</td><td>90min</td><td>30min</td><td>60min</td><td>90min</td></tr><tr><td>TAU</td><td>0.216</td><td>0.104</td><td>0.082</td><td>0.029</td><td>0.028</td><td>0.013</td><td>SimVP</td><td>0.183</td><td>0.067</td><td>0.083</td><td>0.083</td><td>0.024</td><td>0.025</td></tr><tr><td>+ours</td><td>0.369</td><td>0.326</td><td>0.256</td><td>0.228</td><td>0.144</td><td>0.098</td><td>+ours</td><td>0.394</td><td>0.313</td><td>0.266</td><td>0.252</td><td>0.116</td><td>0.093</td></tr><tr><td>PredRNN</td><td>0.127</td><td>0.018</td><td>0.021</td><td>0.079</td><td>0.017</td><td>0.025</td><td>EarthFormer</td><td>0.143</td><td>0.035</td><td>0.042</td><td>0.079</td><td>0.023</td><td>0.022</td></tr><tr><td>+ours</td><td>0.349</td><td>0.190</td><td>0.216</td><td>0.227</td><td>0.104</td><td>0.086</td><td>+ours</td><td>0.376</td><td>0.266</td><td>0.255</td><td>0.250</td><td>0.128</td><td>0.106</td></tr></table>

# 4.4 EVALUATION AT ANY LEAD TIME

Encouraged by the generality of PostCast among datasets and models, in this section, we exhibit the ability of PostCast to be generalized to arbitrary lead times such as 30 min, $6 0 \mathrm { { m i n } }$ , and $9 0 \mathrm { { m i n } }$ , within a zero-shot manner. An example is visualized in Figure 4, showing our method enhances local details and boosts the predictions of extreme values. As shown in Table 2, we conduct experiments on SEVIR and HKO7. For both datasets, no matter which spatiotemporal prediction models are used, our method consistently increases the CSI scores of the highest thresholds $( 3 2 . 2 4 ~ k g / m ^ { 2 }$ for SEVIR, and $3 0 \ m m / h$ for HKO7). Specifically, in SEVIR, the highest CSI scores of $3 0 ~ \mathrm { { m i n } }$ , 60 min, and $9 0 ~ \mathrm { { m i n } }$ reach 0.252, 0.144, and 0.106, respectively. The highest CSI scores evaluated on HKO7 reach 0.394, 0.326, and 0.266 for the lead time of $3 0 \mathrm { { m i n } }$ , $6 0 \mathrm { { m i n } }$ , and $9 0 \mathrm { { m i n } }$ . The consistent gain indicates the generality of our method among different lead times.

# 4.5 DEBLURRING ON OUT-OF-DISTRIBUTION DATASETS

We compare our method with the other two supervised methods (DiffCast (Yu et al., 2024) and CasCast Gong et al.) on three out-of-distribution datasets. The quantitative results are presented in Table 3. CAP30 and CR represent different modalities (constant altitude plan of $3 \mathrm { k m }$ and composite reflectivity) in SCWDS. These 3 datasets are excluded from both the fine-tuning of our unconditional DDPM. CasCast and DiffCast are trained with the same datasets used by our unconditional model for fair comparisons. On SCWDS CAP30 and SCWDS CR datasets, our method notably improves the nowcasting of extreme precipitation. Specifically, the highest P16 of our method reaches 0.269 and 0.338, while other methods only achieve 0.226 and 0.283. On MeteoNet, our method achieves competitive performance when applied on SimVP and EarthFormer, while on TAU and PredRNN, our method remarkably enhances the CSI scores, reaching 0.182 on TAU and 0.148 on PredRNN. Such gap in performance on different spatiotemporal prediction models further reveals the requirement for generalization to various spatiotemporal modeling approaches. To summarize, our method exhibits superiority even on out-of-distribution datasets.

Table 3: Evaluation on out-of-distribution datasets. The CSI scores are calculated within the highest thresholds at a lead time of 1 hour. P1, P4, and P16 indicate max pooling 1, max pooling 4, and max pooling 16, respectively.   

<table><tr><td rowspan="2">Model</td><td colspan="3">SCWDS CAP30</td><td colspan="3">SCWDS CR</td><td colspan="3">MeteoNet</td></tr><tr><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td></tr><tr><td>TAU</td><td>0.038</td><td>0.042</td><td>0.064</td><td>0.082</td><td>0.075</td><td>0.082</td><td>0.001</td><td>0.003</td><td>0.016</td></tr><tr><td>+CasCast</td><td>0.067</td><td>0.102</td><td>0.224</td><td>0.101</td><td>0.145</td><td>0.258</td><td>0.029</td><td>0.067</td><td>0.128</td></tr><tr><td>+DiffCast</td><td>0.023</td><td>0.050</td><td>0.166</td><td>0.051</td><td>0.101</td><td>0.245</td><td>0.006</td><td>0.015</td><td>0.063</td></tr><tr><td>+ours</td><td>0.075</td><td>0.126</td><td>0.269</td><td>0.143</td><td>0.214</td><td>0.338</td><td>0.024</td><td>0.059</td><td>0.182</td></tr><tr><td>PredRNN</td><td>0.003</td><td>0.004</td><td>0.008</td><td>0.040</td><td>0.043</td><td>0.066</td><td>0.000</td><td>0.000</td><td>0.002</td></tr><tr><td>+CasCast</td><td>0.035</td><td>0.056</td><td>0.129</td><td>0.086</td><td>0.139</td><td>0.283</td><td>0.10</td><td>0.030</td><td>0.101</td></tr><tr><td>+DiffCast</td><td>0.017</td><td>0.035</td><td>0.102</td><td>0.066</td><td>0.105</td><td>0.230</td><td>0.006</td><td>0.019</td><td>0.076</td></tr><tr><td>+ours</td><td>0.060</td><td>0.126</td><td>0.267</td><td>0.140</td><td>0.206</td><td>0.315</td><td>0.022</td><td>0.050</td><td>0.148</td></tr><tr><td>SimVP</td><td>0.025</td><td>0.026</td><td>0.035</td><td>0.056</td><td>0.046</td><td>0.041</td><td>0.000</td><td>0.000</td><td>0.002</td></tr><tr><td>+CasCast</td><td>0.069</td><td>0.111</td><td>0.226</td><td>0.098</td><td>0.134</td><td>0.242</td><td>0.030</td><td>0.053</td><td>0.149</td></tr><tr><td>+DiffCast</td><td>0.024</td><td>0.044</td><td>0.129</td><td>0.047</td><td>0.071</td><td>0.169</td><td>0.017</td><td>0.037</td><td>0.105</td></tr><tr><td>+ours</td><td>0.085</td><td>0.136</td><td>0.255</td><td>0.140</td><td>0.205</td><td>0.296</td><td>0.025</td><td>0.054</td><td>0.147</td></tr><tr><td>EarthFormer</td><td>0.021</td><td>0.024</td><td>0.036</td><td>0.072</td><td>0.065</td><td>0.063</td><td>0.000</td><td>0.003</td><td>0.008</td></tr><tr><td>+CasCast</td><td>0.050</td><td>0.089</td><td>0.190</td><td>0.100</td><td>0.130</td><td>0.223</td><td>0.019</td><td>0.055</td><td>0.159</td></tr><tr><td>+DiffCast</td><td>0.041</td><td>0.071</td><td>0.175</td><td>0.101</td><td>0.144</td><td>0.268</td><td>0.009</td><td>0.029</td><td>0096</td></tr><tr><td>+ours</td><td>0.070</td><td>0.117</td><td>0.241</td><td>0.141</td><td>0.211</td><td>0.326</td><td>0.019</td><td>0.058</td><td>0.164</td></tr></table>

Table 4: The ablation study on the optimizable convolutional kernel and the adaptive guidance scale. The CSI scores with the highest thresholds are calculated by P1 (max pooling 1), P4 (max pooling 4), and P16 (max pooling 16). The lead time is $6 0 \mathrm { { m i n } }$ for SEVIR and $7 2 \mathrm { m i n }$ for HKO7 (both 12 steps). In cells marked with a “!”, the corresponding module is employed, while cells with “%” indicate a fixed guidance scale of 3500 or a random blur kernel with a mean value of 0.6, which is consistent with the initial value setting of PostCast, and remain unchanged throughout each step of the reverse process. The reason for these settings can be found in Appendix A.7   

<table><tr><td rowspan="2">Methods</td><td colspan="2">Dynamic Update</td><td colspan="3">SEVIR |</td><td colspan="3">HKO7</td></tr><tr><td>Kernel</td><td>Guidance Scale</td><td>P1</td><td>P4</td><td>P16</td><td>P1</td><td>P4</td><td>P16</td></tr><tr><td>Model A</td><td>×</td><td>×</td><td>0.010</td><td>0.019</td><td>0.048</td><td>0.030</td><td>0.088</td><td>0.219</td></tr><tr><td>Model C</td><td></td><td>X</td><td>0.038</td><td>0.064</td><td>0.115</td><td>0.059</td><td>0.102</td><td>0.232</td></tr><tr><td>PostCast</td><td>√</td><td>✓</td><td>0.045</td><td>0.070</td><td>0.131</td><td>0.066</td><td>0.125</td><td>0.257</td></tr></table>

# 4.6 ABLATION STUDY

In this section, we conduct ablation to validate the effectiveness of our proposed zero-shot blur estimation mechanism and auto-scale gradient guidance strategy. Additionally, further analysis of the blur kernel estimation and the auto-scale guidance is conducted.

Table 4 presents the results of the ablation study on SEVIR and HKO7. “Kernel” stands for the zeroshot blur estimation mechanism, and “Guidance Scale” represents the auto-scale gradient guidance strategy. As shown in Table 4, when the deblur progress is equipped with neither “Kernel” nor “Guidance Scale”, it exhibits relatively low CSI scores for extreme precipitation nowcasting. When the “Kernel” is solely applied, there are significant gains on both SEVIR and HKO7, especially on the CSI-P1 evaluated pixel-wisely. In particular, the CSI-P1 of SEVIR reached 0.038 and that of of HKO7 reached 0.059, indicating the importance of estimating the blur modes. Further, “Guidance Scale” improves the gain of “Kernel”, which suggests adaptively scaling the guidance contributes to better guidance.

Further experiments are conducted to reveal the influence of “Kernel” and “Guidance Scale”. As shown in Figure 5 (a), for the SEVIR dataset, the mean of the kernel stabilizes around 2.65 at reverse step $t = 0$ . And for a single map from the SEVIR datasets, as illustrated in Figure 5 (b), the mean of optimizable blur kernel parameters increases with the sampling process. This increase in magnitude is influenced by the gradient of the distance metric with respect to the parameter. Ultimately, the mean value of convolutional kernel parameters gradually converge to approximately 2.65.

![](images/212eb314596d4e44976f30bb64ca6bd2681adfe17f8708768832e634085efd39.jpg)  
Figure 5: (a) The distribution of the mean of blur kernel at reverse step $t = 0$ on SEVIR dataset. (b) The variation in the mean of the blur kernel with reverse steps on SEVIR dataset.

![](images/4237596898a6f98c2a6a065d868177907d0f6c2bb32c1216cb96ccf60ba6e5a6.jpg)  
Figure 6: (a) Variations in the guidance scale can result in different intensities of precipitation. From left to right, the guidance scale values are 1.25, 1, and 0.75 times of our auto-scale gradient guidance strategy; (b) Different initial values of the blur kernel parameters affect the resultant precipitation intensity maps to varying degrees. As the initial values of parameters decrease from left to right, the precipitation intensities correspondingly diminish. The intermediate map in the model output represents the model’s standard parameter settings, and the results are closest to the ground truth.

The visualization of 10 indicates a close resemblance between the PostCast output map convolved with the optimizable blur kernel at time $t = 0$ and the prediction map, suggesting that the blur kernel effectively estimates the blur present within the prediction map, allowing the model to generate highquality outcomes with faithfulness details that are similar to the ground truth.

Furthermore, the “Kernel” and “Guidance Scale” are capable of controlling the intensity of generated precipitation predictions through parameter adjustments. As illustrated in 6, the zero-shot blur estimation mechanism, combined with auto-scale gradient guidance strategy, enables the model to produce results that most closely approximate the ground truth in terms of small-scale structures and precipitation intensity. By manually increasing or decreasing the values of the guidance scale and blur kernel, we can either enhance or diminish the precipitation intensity in the generated images. This outcome demonstrates the model’s substantial controllability, allowing it to meet diverse usage requirements with greater flexibility.

# 5 CONCLUSION

In this paper, we propose PostCast, a generalizable postprocessing method for precipitation nowcasting to enhance the local weather patterns and extreme precipitation nowcasting. Specifically, it integrates the generative prior in the pretrained diffusion model with zero-shot blur kernel estimation and auto-scale denoise guidance to enhance the blurry predictions. Experiments demonstrate that our method could increase the ability of extreme nowcasting for varying datasets, different lead times, and multiple spatiotemporal prediction models.

# REFERENCES

Jacob Austin, Daniel D Johnson, Jonathan Ho, Daniel Tarlow, and Rianne Van Den Berg. Structured denoising diffusion models in discrete state-spaces. Advances in Neural Information Processing Systems, 34:17981–17993, 2021.

Kang Chen, Tao Han, Junchao Gong, Lei Bai, Fenghua Ling, Jing-Jia Luo, Xi Chen, Leiming Ma, Tianning Zhang, Rui Su, et al. Fengwu: Pushing the skillful global medium-range weather forecast beyond 10 days lead. arXiv preprint arXiv:2304.02948, 2023.

Lei Chen, Yuan Cao, Leiming Ma, and Junping Zhang. A deep learning-based methodology for precipitation nowcasting with radar. Earth and Space Science, 7(2):e2019EA000812, 2020.

THER CLIMA and W TE. Guidelines for nowcasting techniques.

Anna del Moral, Tomeu Rigo, and Maria Carmen Llasat. A radar-based centroid tracking algorithm for severe weather surveillance: Identifying split/merge processes in convective systems. Atmospheric Research, 213:110–120, 2018.

Prafulla Dhariwal and Alexander Nichol. Diffusion models beat gans on image synthesis. Advances in Neural Information Processing Systems, 34:8780–8794, 2021.

James Douris and Geunhye Kim. The atlas of mortality and economic losses from weather, climate and water extremes (1970-2019). 2021.

Ben Fei, Zhaoyang Lyu, Liang Pan, Junzhe Zhang, Weidong Yang, Tianyue Luo, Bo Zhang, and Bo Dai. Generative diffusion prior for unified image restoration and enhancement. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 9935–9946, 2023.

Gabriele Franch, Valerio Maggio, Luca Coviello, Marta Pendesini, Giuseppe Jurman, and Cesare Furlanello. Taasrad19, a high-resolution weather radar reflectivity dataset for precipitation nowcasting. Scientific Data, 7(1):234, 2020.

Zhangyang Gao, Cheng Tan, Lirong Wu, and Stan Z Li. Simvp: Simpler yet better video prediction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 3170–3180, 2022a.

Zhihan Gao, Xingjian Shi, Hao Wang, Yi Zhu, Yuyang Bernie Wang, Mu Li, and Dit-Yan Yeung. Earthformer: Exploring space-time transformers for earth system forecasting. Advances in Neural Information Processing Systems, 35:25390–25403, 2022b.

Zhihan Gao, Xingjian Shi, Boran Han, Hao Wang, Xiaoyong Jin, Danielle Maddix, Yi Zhu, Mu Li, and Yuyang Bernie Wang. Prediff: Precipitation nowcasting with latent diffusion models. Advances in Neural Information Processing Systems, 36, 2024.

Junchao Gong, Lei Bai, Peng Ye, Wanghan Xu, Na Liu, Jianhua Dai, Xiaokang Yang, and Wanli Ouyang. Cascast: Skillful high-resolution precipitation nowcasting via cascaded modelling. In Forty-first International Conference on Machine Learning.

Junchao Gong, Tao Han, Kang Chen, and Lei Bai. Weatherformer: Empowering global numerical weather forecasting with space-time transformer, 2024. URL https://arxiv.org/abs/ 2409.16321.

Tao Han, Song Guo, Zhenghao Chen, Wanghan Xu, and Lei Bai. Weather-5k: A large-scale global station weather dataset towards comprehensive time-series forecasting benchmark. arXiv preprint arXiv:2406.14399, 2024a.

Tao Han, Song Guo, Fenghua Ling, Kang Chen, Junchao Gong, Jingjia Luo, Junxia Gu, Kan Dai, Wanli Ouyang, and Lei Bai. Fengwu-ghr: Learning the kilometer-scale medium-range global weather forecasting. arXiv preprint arXiv:2402.00059, 2024b.

Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in Neural Information Processing Systems, 33:6840–6851, 2020.

Gwennaelle Larvor and Lea Berthomier. Meteonet: An open reference weather dataset for ai by ¨ met´ eo-france. In ´ 101st American Meteorological Society Annual Meeting. AMS, 2021.

Liu Na, Xiong Anyuan, Zhang Qiang, Liu Yujia, Zhan Yunjian, and Liu Yiming. Development of basic dataset of severe convective weather for artificial intelligence training. Journal of Applied Meteorological Science, 32(5):530–541, 2021.

Alexander Quinn Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. In International Conference on Machine Learning, pp. 8162–8171. PMLR, 2021.

Suman Ravuri, Karel Lenc, Matthew Willson, Dmitry Kangin, Remi Lam, Piotr Mirowski, Megan Fitzsimons, Maria Athanassiadou, Sheleem Kashem, Sam Madge, et al. Skilful precipitation nowcasting using deep generative models of radar. Nature, 597(7878):672–677, 2021.

Mengwei Ren, Mauricio Delbracio, Hossein Talebi, Guido Gerig, and Peyman Milanfar. Multiscale structure guided diffusion for image deblurring. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 10721–10733, 2023.

Chitwan Saharia, William Chan, Huiwen Chang, Chris Lee, Jonathan Ho, Tim Salimans, David Fleet, and Mohammad Norouzi. Palette: Image-to-image diffusion models. In ACM SIGGRAPH 2022 Conference Proceedings, pp. 1–10, 2022.

Xingjian Shi, Zhourong Chen, Hao Wang, Dit-Yan Yeung, Wai-Kin Wong, and Wang-chun Woo. Convolutional lstm network: A machine learning approach for precipitation nowcasting. Advances in Neural Information Processing Systems, 28, 2015.

Xingjian Shi, Zhihan Gao, Leonard Lausen, Hao Wang, Dit-Yan Yeung, Wai-kin Wong, and Wangchun Woo. Deep learning for precipitation nowcasting: a benchmark and a new model. In Advances in Neural Information Processing Systems, 2017.

Yang Song and Stefano Ermon. Generative modeling by estimating gradients of the data distribution. Advances in Neural Information Processing Systems, 32, 2019.

Yang Song and Stefano Ermon. Improved techniques for training score-based generative models. Advances in Neural Information Processing Systems, 33:12438–12448, 2020.

SRAD. Standardized radar dataset 2018 (srad2018)., 2018. URL https://tianchi.aliyun. com/competition/entrance/231662/information.

Cheng Tan, Zhangyang Gao, Lirong Wu, Yongjie Xu, Jun Xia, Siyuan Li, and Stan Z Li. Temporal attention unit: Towards efficient spatiotemporal predictive learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18770–18782, 2023.

Mark Veillette, Siddharth Samsi, and Chris Mattioli. Sevir: A storm event imagery dataset for deep learning applications in radar and satellite meteorology. Advances in Neural Information Processing Systems, 33:22009–22019, 2020.

Yunbo Wang, Haixu Wu, Jianjin Zhang, Zhifeng Gao, Jianmin Wang, S Yu Philip, and Mingsheng Long. Predrnn: A recurrent neural network for spatiotemporal predictive learning. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(2):2208–2225, 2022.

Wang-chun Woo and Wai-kin Wong. Operational application of optical flow techniques to radarbased rainfall nowcasting. Atmosphere, 8(3):48, 2017.

Wanghan Xu, Kang Chen, Tao Han, Hao Chen, Wanli Ouyang, and Lei Bai. Extremecast: Boosting extreme value prediction for global weather forecast. arXiv preprint arXiv:2402.01295, 2024.

Demin Yu, Xutao Li, Yunming Ye, Baoquan Zhang, Chuyao Luo, Kuai Dai, Rui Wang, and Xunlai Chen. Diffcast: A unified framework via residual diffusion for precipitation nowcasting. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 27758– 27767, 2024.

Yuchen Zhang, Mingsheng Long, Kaiyuan Chen, Lanxiang Xing, Ronghua Jin, Michael I Jordan, and Jianmin Wang. Skilful nowcasting of extreme precipitation with nowcastnet. Nature, 619 (7970):526–532, 2023.

Zewei Zhao, Xichao Dong, Yupei Wang, and Cheng Hu. Advancing realistic precipitation nowcasting with a spatiotemporal transformer-based denoising diffusion model. IEEE Transactions on Geoscience and Remote Sensing, 2024.

# A APPENDIX

# A.1 LIMITATIONS AND FUTURE WORK

Our work has a certain limitation: As a postprocessing method, the effectiveness of PostCast partially depends on the spatiotemporal prediction models. This may lead to poor performance if the blurry predictions have relatively low accuracy. Motivated by the importance of an accurate prediction, in the future, we will make an effort to improve our method with priors of spatiotemporal prediction modeling.

# A.2 VARING BLUR MODES

![](images/769d64eba26610bee15ca0333cb706910ea9e83c19bd3f3bed3f2b0598334d58.jpg)  
Figure 7: Visualization of predictions of different spatiotemporal prediction models at the lead time of 1 hour on MeteoNet.

![](images/9ea8fc3400e77a73874b3bb2eb2d167f4470b6a148f7a8fb49a0e6aa334425db.jpg)  
Figure 8: Visualization of predictions of EarthFormer on SEVIR at different lead times.

![](images/6347dbb61a366e99dbbbece35047a2bb27d12d409c0422d661dd02d218c622b4.jpg)  
Figure 9: Visualization of 1 hour’s prediction of EarthFormer on different datasets.

In this section, we visualize the blurry predictions with different blur modes. As shown in Figure 7, TAU has a sharper prediction than other models, which indicates the blur modes vary with the spatiotemporal modeling approaches. We also demonstrate that the blur modes change with the lead time in Figure 8. Longer lead time results in a stronger blurry mode and weaker extreme predictions. Figure 9 presents the different blur modes across datasets or samples. In this case, the samples of SEVIR and TAASRAD19 suffer from a severe blurry mode compared, while those of MeteoNet and HKO7 have more local weather patterns. In summary, the blur modes vary with spatiotemporal modeling approaches, lead times, and weather conditions which are represented by datasets and samples. There is an urgent requirement for a method to deal with the countless blur modes.

# A.3 PRELIMINARY

Diffusion model is a generative framework that encompasses both the forward and reverse processes. The forward process gradually destroys the original training data $x _ { 0 }$ by adding Gaussian noise successively, which is defined as a Markov chain:

$$
q ( x _ { 1 } , \cdot \cdot \cdot , x _ { T } | x _ { 0 } ) = \prod _ { t = 1 } ^ { T } q ( x _ { t } | x _ { t - 1 } ) .
$$

Pure Gaussian noise can be obtained after $T$ diffusion steps when $T$ is large enough. Each diffusion steps is defined by the given parameter series $\beta _ { t }$ , which refers to the variance of the forward process. It can be set as a known constant or learned with a separate neural network head (Nichol & Dhariwal, 2021).

$$
q ( x _ { t } | x _ { t - 1 } ) = N ( x _ { t } ; \sqrt { 1 - \beta _ { t } } x _ { t - 1 } , \beta _ { t } I ) .
$$

The reverse process is the inversion of the forward process, aiming to simulate noise from the noise distribution at each diffusion step and recover data from it. However, the mean and variance of the reverse process conditional distribution $p _ { \theta } ( x _ { t - 1 } | x _ { t } ) = \mathcal { N } ( x _ { t - 1 } ; \mu ( x _ { t } , t ) , \Sigma I )$ is difficult to calculate directly. Therefore, we need to learn a noise simulation function $\epsilon _ { \theta } ( x _ { t } , t )$ parameterized by parameter $\theta$ to approximate the mean of the conditional probabilities, which enables the model to simulate and eliminate noise in the data sampled from the reverse process.

Bayesian formula can be utilized to transform the conditional distribution as follows: Bayesian formulas can be employed to derive the mean and variance for each step in the reverse process $p _ { \theta } ( x _ { t - 1 } | x _ { t } )$ .

$$
q ( x _ { t - 1 } | x _ { t } , x _ { 0 } ) = q ( x _ { t } | x _ { t - 1 } , x _ { 0 } ) { \frac { q ( x _ { t - 1 } | x _ { 0 } ) } { q ( x _ { t } | x _ { 0 } ) } } .
$$

Directly expanding the three terms at the right-hand of Equation 8, the mean $\mu _ { \theta }$ and variance $\Sigma _ { \theta }$ can be represented by the following equation:

$$
\begin{array} { l } { \displaystyle \mu _ { \theta } ( { x } _ { t } , t ) = \frac { 1 } { \sqrt { \alpha _ { t } } } ( { x } _ { t } - \frac { \beta _ { t } } { \sqrt { 1 - \bar { \alpha } _ { t } } } \epsilon _ { \theta } ( { x } _ { t } , t ) ) } \\ { \displaystyle \Sigma _ { \theta } ( { x } _ { t } ) = \frac { 1 - \bar { \alpha } _ { t - 1 } } { 1 - \bar { \alpha } _ { t } } \beta _ { t } } \end{array}
$$

where $\alpha _ { t } = 1 - \beta _ { t }$ and $\textstyle { \bar { \alpha } } _ { t } = \prod _ { i = 1 } ^ { t } \alpha _ { t }$ , which indicates that the variance of the reverse process $\Sigma = \Sigma _ { \theta } ( x _ { t } )$ is a constant.

Diffusion model utilizes maximum likelihood estimation to obtain the probability distribution of Markov transition in the reverse process. Specifically, the noise prediction function $\epsilon _ { \theta } ( x _ { t } , t )$ is trained with the purpose of optimizing the following surrogate denoising objective.

$$
E _ { \epsilon \sim \mathcal { N } ( \prime , \mathcal { T } ) , t \sim [ 0 , T ] } [ \| \epsilon - \epsilon _ { \theta } ( x _ { t } , t ) \| ^ { 2 } ] .
$$

# A.4 EMPIRICAL FORMULA OF GUIDANCE SCALE

Previous work (Dhariwal & Nichol, 2021) has derived the conditional distribution formula in the sampling process:

$$
\begin{array} { r } { \log p _ { \theta } ( x _ { t } | x _ { t + 1 } , y ) = \log \left( p _ { \theta } ( x _ { t } | x _ { t + 1 } ) p ( y | x _ { t } ) \right) + N _ { 1 } , } \end{array}
$$

where $N _ { 1 }$ refers to the conditional distribution $p _ { \theta } ( y | x _ { t + 1 } )$ . Since it isn’t dependent on $x _ { t }$ , it can be seen as a normalizing constant. For the first term, the posterior $q ( x _ { t } | x _ { t + 1 } )$ used for sampling is hard to calculate directly. Therefore, we utilize the model with parameter $\theta$ pre-trained on five datasets to approximate the conditional probabilities.

Consider the expansion of $p _ { \theta } ( x _ { t } | x _ { t + 1 } )$ :

$$
\begin{array} { r l r } { \log p _ { \theta } ( x _ { t } | x _ { t + 1 } ) p _ { \theta } ( y | x _ { t } ) } & { = \log p _ { \theta } ( x _ { t } | x _ { t + 1 } ) + \log p _ { \theta } ( y | x _ { t } ) } & \\ & { } & \\ { \qquad \approx - \displaystyle \frac { 1 } { 2 } ( x _ { t } - \mu _ { \theta } ) ^ { T } \Sigma _ { \theta } ^ { - 1 } ( x _ { t } - \mu _ { \theta } ) + \log p _ { \theta } ( y | x _ { t } ) + C _ { 1 } } & \end{array}
$$

$C _ { 1 }$ is a constant generated from the expansion of $p _ { \theta } ( x _ { t } | x _ { t + 1 } )$ , where

$$
C _ { 1 } = - \log \left( 2 \pi \right) ^ { \frac { n } { 2 } } ( \left| \Sigma _ { \theta } \right| ^ { \frac { 1 } { 2 } } ) = - \frac { n } { 2 } \log 2 \pi - \frac { 1 } { 2 } \log \left| \Sigma _ { \theta } \right|
$$

Term $\log p _ { \theta } ( y | x _ { t } )$ reflects the guidance from blurry map $y$ integrated in the reverse process of sampling $x _ { t - 1 }$ . The introduction of distance metric $\mathcal { L }$ and guidance scale $s$ is exploited to characterize the value of $\log p _ { \theta } ( y | x _ { t } )$ as a heuristic algorithms:

$$
\log p _ { \theta } ( y | x _ { t } ) = - s \mathcal { L } ( K _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) , y ) ,
$$

where $\tilde { x } _ { 0 }$ is calculated by estimating and eliminating the noise contained in $x _ { t }$ :

$$
\tilde { x } _ { 0 } = \frac { x _ { t } } { \sqrt { \bar { \alpha } _ { t } } } - \frac { \sqrt { 1 - \bar { \alpha } _ { t } } \epsilon _ { \theta } ( x _ { t } , t ) } { \sqrt { \bar { \alpha } _ { t } } }
$$

Meanwhile, taylor expansion around $x _ { t } = \mu _ { \theta }$ can be leveraged to estimate $\log p _ { \theta } ( y | x _ { t } )$ . By taking the first two terms of the Taylor expansion, it can be estimated that:

$$
\begin{array} { r l } & { \log p _ { \theta } ( y | x _ { t } ) \approx \log p _ { \theta } ( y | x _ { t } ) | _ { x _ { t } = \mu _ { \theta } } + ( x _ { t } - \mu _ { \theta } ) ^ { T } \nabla _ { x _ { t } } \log p _ { \theta } ( y | x _ { t } ) | _ { x _ { t } = \mu _ { \theta } } } \\ & { \qquad = C _ { 2 } + ( x _ { t } - \mu _ { \theta } ) ^ { T } \nabla _ { x _ { t } } \log p _ { \theta } ( y | x _ { t } ) | _ { x _ { t } = \mu _ { \theta } } } \end{array}
$$

By combining the heuristic approximation formula and Taylor expansion mentioned above, we can derive the empirical formula for the guidance scale:

$$
s = - \frac { ( x _ { t } - \mu ) ^ { T } \nabla _ { x _ { t } } \log p _ { \theta } ( y | x _ { t } ) | _ { x _ { t } = \mu _ { \theta } } + C _ { 2 } } { \mathcal { L } ( \mathcal { K } _ { \varphi } ^ { t } ( \tilde { x } _ { 0 } ) , y ) }
$$

Among them, $\mu$ is obtained by pre-trained DDPM. $C _ { 2 }$ is a minor constant that can be disregarded.

By incorporating Equation 19, we can further simplify Equation 14: (Taking $g$ to replace the gradient $\nabla _ { x _ { t } } \log { p _ { \theta } ( y | x _ { t } ) } | _ { x _ { t } = \mu _ { \theta } } )$

$$
\begin{array} { r l r } { \log p _ { \theta } ( x _ { t } | x _ { t + 1 } ) p _ { \theta } ( y | x _ { t } ) \approx - \displaystyle \frac { 1 } { 2 } ( x _ { t } - \mu _ { \theta } ) ^ { T } \Sigma _ { \theta } ^ { - 1 } ( x _ { t } - \mu _ { \theta } ) + ( x _ { t } - \mu _ { \theta } ) ^ { T } g + C _ { 1 } + C _ { 2 } } & { ( 2 1 - x _ { t } ) ( x _ { t } - \mu _ { \theta } ) } \\ { } & { } & { = - \displaystyle \frac { 1 } { 2 } ( x _ { t } - \mu _ { \theta } - \Sigma _ { \theta } g ) ^ { T } \Sigma _ { \theta } ^ { - 1 } ( x _ { t } - \mu _ { \theta } - \Sigma _ { \theta } g ) + \displaystyle \frac { 1 } { 2 } g ^ { T } \Sigma _ { \theta } g + C _ { 1 } + C _ { 2 } } \\ { } & { } & { ( 2 2 - x _ { t } ) ( x _ { t } - \mu _ { \theta } ) } \\ { } & { } & { ( 2 3 - x _ { t } ) ( x _ { t } - \Sigma _ { \theta } g , \Sigma _ { \theta } ) , } \end{array}
$$

where $\begin{array} { r } { N _ { 2 } = \frac { 1 } { 2 } g ^ { T } \Sigma _ { \theta } g + C _ { 2 } } \end{array}$ is a constant related to $g$ . Equation 23 is utilized to sample $x _ { t - 1 }$ in every reverse process $t$ .

# A.5 DETAILS OF EVALUATION THRESHOLDS

Specifically, the evaluated threshold $\tau$ for these datasets is

$$
\tau = \left\{ \begin{array} { l l l } { 3 2 . 2 4 k g / m ^ { 2 } } & { \mathrm { f o r ~ S E V I R } } & { \mathrm { f o r ~  { A K O / K ^ { 2 } H ^ { 3 } } } } \\ { 3 0 } & { m m / h } & { \mathrm { f o r ~ H K O 7 , T A A S R A D 1 9 , S R A D 2 0 1 8 } } \\ { 4 0 } & { d b z } & { \mathrm { f o r ~ S C W D S ~ C A P 3 0 ~ a n d ~ S C W D S ~ C R } } \\ { 4 7 } & { d b z } & { \mathrm { f o r ~ M e t e o N e t } } \end{array} \right.
$$

For the SEVIR dataset, we convert the VIL pixel into $R$ with the units of $k g / m ^ { 2 }$ , which are the true units of VIL images, by the following rule (Veillette et al., 2020):

$$
R ( x ) = { \left\{ \begin{array} { l l } { 0 , } & { { \mathrm { i f ~ } } x \leq 5 } \\ { { \frac { x - 2 } { 9 0 . 6 6 } } , } & { { \mathrm { i f ~ } } 5 < x \leq 1 8 } \\ { \exp \bigl ( { \frac { x - 8 3 . 9 } { 3 8 . 9 } } \bigr ) , } & { { \mathrm { i f ~ } } 1 8 < x \leq 2 5 4 } \end{array} \right. }
$$

Additionally, we transform the radar reflectivity values with dBZ unit in HKO7, TAASRAD19 , and SRAD2018 into rainfall intensity values $( m m / h )$ using the Z-R relationship (Shi et al., 2017; Franch et al., 2020):

$$
d B Z = 1 0 \log a + 1 0 b \log R
$$

where R is the rain-rate level, $a = 5 8 . 5 3$ and $b = 1 . 5 6$ .

# A.6 DATASET DESCRIPTIONS

SEVIR (Veillette et al., 2020) We use the data of NEXRAD which are processed into radar mosaic of Vertically Integrated Liquid (VIL) in SEVIR. It contains image sequences for over 10,000 weather events that cover $3 8 4 \mathrm { k m } \times 3 8 4 \mathrm { k m }$ patches. These weather events are captured over the contiguous US (CONUS). The VIL image has a spatial resolution of $3 8 4 \times 3 8 4$ . We use weather events in 2017 and 2018 for training and events in 2019 for validation and testing.

HKO7 (Shi et al., 2017) In HKO7, the radar echoes are CAPPI (constant altitude plan position indicator) images covering a $5 1 2 \mathrm { k m ^ { 2 } }$ region centered on Hong Kong, captured from an altitude of $2 \mathrm { k m }$ above sea level. The spatial resolution of data is 480x480. HKO7 contains observations from 2009 to 2015. Observations in the years 2009-2014 are split for training and validation, and data from 2015 are used for testing.

TAASRAD19 (Shi et al., 2017) It collected radar echo images from 2010 to 2019 for a total of 1258 days using the maximum reflectivity of vertical, by the weather radar of the Trentino South Tyrol Region, in the Italian Alps. The images cover an area of $2 4 0 \mathrm { k m }$ with a spatial resolution of $4 8 0 \times 4 8 0$ . The radar echoes from 2010-2018 are split into training part, and those of 2019 are used for validation and testing.

Shanghai (Chen et al., 2020) It is a dataset that contains radar echoes represented by the CR (composite reflectivity) collected from the dual polarization Doppler radar located in Pudong, Shanghai. The raw data, spanning from October 2015 to July 2018, are interpolated to $0 . 0 1 \times 0 . 0 1 ^ { \circ }$ longitudelatitude grids with a spatial resolution of $5 0 1 \times 5 0 1$ . We use data from 2015 to 2017 for training, and 2018 for validation and testing.

SRAD2018 (SRAD, 2018) This dataset covers Guangdong Province and Hong Kong during the flood season from 2010 to 2017. The size of radar images is $5 0 1 \mathrm { ~ x ~ } 5 0 1$ with a spatial resolution of 1 km. We follow (SRAD, 2018) to split the dataset for training, validation, and testing.

MeteoNet (Larvor & Berthomier, 2021) MeteoNet is a dataset covering two geographical zones, North-West and South-East of France, during three years, 2016 to 2018. The radar in MeteoNet has a spatial resolution of $0 . 0 1 ^ { \circ }$ . We crop the data to keep the top-left portion with a size of $4 0 0 \times 4 0 0$ . We train the models with images from 2016 to 2017 and validate or test the models with images of 2018.

SCWDS (Na et al., 2021) It is released by the National Meteorological Information Center of China, including a total of 9832 single-station strong precipitation processes across Jiangxi, Hubei, Anhui, Zhejiang, and Fujian from 2016 to 2018. We select $3 \mathrm { k m }$ -CAPPI images as the modality of the SCWDS dataset. Each radar image in SCWDS covers $3 0 1 ^ { 2 }$ grids with a resolution of 0.01 $\mathrm { ~ x ~ } 0 . 0 1$ . Images from 2016 and 2017 are used for training, and those from 2018 are processed for validation and testing.

For each dataset, we randomly sample 500 sequences from the test split to evaluate the effectiveness of our proposed PostCast and other methods.

# A.7 IMPLEMENTING DETAILS OF ABLATION STUDY

The ablation study regarding the effectiveness of proposed zero-shot blur estimation mechanism and auto-scale gradient guidance strategy is conducted at the predictions of EarthFormer on HKO7 and SEVIR datasets. We utilize guidance scale $s = 3 5 0 0$ for the fixed guidance scale model, as this setting closely aligns with the initial value of the guidance scale calculated by the auto-scale gradient guidance strategy for HKO7 and SEVIR datasets. Concurrently, the size of the blur kernel utilized in the ablation study is $9 \times 9$ , and its initial value in the fixed-kernel model is randomly drawn from a Gaussian distribution with a mean of 0.6. This configuration is identical to that of the kernel’s initial value in PostCast, thereby ensuring a fair comparison can be conducted in Table 4.

![](images/8ab496d217efcb2f53874d1c08eacf314331459b70313434dcad3a70bef74988.jpg)  
Figure 10: Visualization of a one-hour prediction by EarthFormer on the SEVIR dataset. From left to right, the three maps represent the PostCast output, output convolved with the optimizable blur kernel at time $t = 0$ , and the prediction map. The convolved map closely resembles the prediction map, indicating that the model’s blur kernel is effective in constructing and simulating the blur in the prediction map.

In this section, we validate whether the optimizable blur kernel effectively emulates the blur present in the prediction map by examining the correlation between the PostCast output and the derived blur kernel. The optimizable blur kernel is proposed to dynamically adjust its parameters in real-time during the reverse steps to simulate blur. As illustrated in Figure 10, the simulated blur map obtained by feeding the PostCast output after $T$ steps into the blur kernel exhibits no significant discrepancies with the actual prediction map. This indicates the efficacy of the blur kernel’s parameters in faithfully replicating the blur inherent within the prediction map.

# A.9 MORE VISUALIZATION RESULTS

We provide more visualizations in Figure 12 11 13 14 15 16 17.

![](images/3d6718af73272fca658a3076b6f3923786b0c8d598359071ad99880c760e91c5.jpg)  
Figure 11: Visualization of applying our PostCast on 5 datasets at time step 12 when the spatiotemporal prediction model is PredRNN.

![](images/3db6cfeb057c08eea672fc2e3420d4e05a9649f0f5a5b6cac64eb62b1130f514.jpg)  
Figure 12: Visualization of applying our PostCast on 5 datasets at time step 12 when the spatiotemporal prediction model is SimVP.

![](images/b45708f16107a041e7f31a5a98999b17a95a7110d7ac4e7024dfd89ca2579775.jpg)  
Figure 13: Visualization of applying our PostCast on 5 datasets at time step 12 when the spatiotemporal prediction model is EarthFormer.

![](images/6427999a514452eb886995f4160948b7aaf448386e5116d345a938b5915491aa.jpg)  
Figure 14: Visualization of applying our PostCast on the out-of-distribution datasets at time step 12 when the spatiotemporal prediction model is TAU. (a): SCWDS CAP30. (b): SCWDS CR. (c): MeteoNet.

![](images/f5e53fac4d64641e44f237e18bb457f875969722e7b6949bdf62261808721ddf.jpg)  
Figure 15: Visualization of applying our PostCast on the out-of-distribution datasets at time step 12 when the spatiotemporal prediction model is PredRNN. (a): SCWDS CAP30. (b): SCWDS CR. (c): MeteoNet.

![](images/e12125762aed1c04a049b4d892a3df6338ff0a496fcded0f0fa9404bfe7581d2.jpg)  
Figure 16: Visualization of applying our PostCast on the out-of-distribution datasets at time step 12 when the spatiotemporal prediction model is ${ \mathrm { S i m V P } } .$ (a): SCWDS CAP30. (b): SCWDS CR. (c): MeteoNet.

![](images/066f9b097d03d6dd61811bcc4994ea3d499a0800ac062dca664cc99aa0ca95dd.jpg)  
Figure 17: Visualization of applying our PostCast on the out-of-distribution datasets at time step 12 when the spatiotemporal prediction model is EarthFormer. (a): SCWDS CAP30. (b): SCWDS CR. (c): MeteoNet..