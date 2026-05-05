# Apple Tasting: Combinatorial Dimensions and Minimax Rates

Vinod Raman∗, Unique Subedi∗, Ananth Raman, and Ambuj Tewari

# Abstract

In online binary classification under apple tasting feedback, the learner only observes the true label if it predicts “1”. First studied by Helmbold et al. [2000a], we revisit this classical partial-feedback setting and study online learnability from a combinatorial perspective. We show that the Littlestone dimension continues to provide a tight quantitative characterization of apple tasting in the agnostic setting, closing an open question posed by Helmbold et al. [2000a]. In addition, we give a new combinatorial parameter, called the Effective width, that tightly quantifies the minimax expected mistakes in the realizable setting. As a corollary, we use the Effective width to establish a trichotomy of the minimax expected number of mistakes in the realizable setting. In particular, we show that in the realizable setting, the expected number of mistakes of any learner, under apple√ tasting feedback, can be $\Theta ( 1 ) , \Theta ( { \sqrt { T } } )$ , or $\Theta ( T )$ . This is in contrast to the full-information realizable setting where only $\Theta ( 1 )$ and $\Theta ( T )$ are possible.

# 1 Introduction

In the standard online binary classification setting, a learner plays a repeated game against an adversary. In each round, the adversary picks a labeled example $( x , y ) \in \mathcal { X } \times \{ 0 , 1 \}$ and reveals the unlabeled example $x$ to the learner. The learner observes $x$ and then makes a prediction $\hat { y } \in \{ 0 , 1 \}$ . Finally, the adversary reveals the true label $y$ and the learner suffers the loss $\mathbb { 1 } \{ \hat { y } ~ \neq ~ y \}$ [Littlestone, 1987]. In many situations, receiving feedback after every prediction may not be realistic. For example, in spam filtering, emails that are classified as spam are often not verified by the user. Accordingly, the learner only receives feedback when an email is classified as “not spam.” In recidivism prediction, a person whose is predicted to re-commit a crime may not be released. Accordingly, we will not know whether this person would have re-committed a crime had they been released. Situations like these are known formally as “apple tasting” [Helmbold et al., 2000a]. In the generic model, a learner observes a sequence of apples, some of which may be rotten. For each apple, the learner must decide whether to discard or taste the apple. The learner suffers a loss if they discard a good apple or if they taste a rotten apple. Crucially, when the learner discards an apple, they do not receive any feedback on whether the apple was rotten or not.

Binary online classification under apple tasting feedback was first studied by Helmbold et al. [2000a] in the realizable setting. Here, they give a simple and generic conversion of a deterministic online learner in the full-information setting into a randomized online learner in the apple tasting setting. In particular, they show that if $M _ { + }$ and $M _ { - }$ are upper bounds on the number of false positive and false negative mistakes of the deterministic online learner respectively, then the expected number of mistakes made by their conversion, under apple tasting feedback, is at most $M _ { + } + 2 \sqrt { T M _ { - } }$ . Along with these upper bounds, they provide lower bounds on the expected number of mistakes for randomized apple tasting learners in terms of the number of false positive and false negative mistakes made by any deterministic online learner in the full-information setting. That is, if there exists $M _ { \mathrm { + } } , M _ { - } \in \mathbb { N }$ such that every deterministic online learner in the full-information setting makes either at least $M _ { + }$ false positive mistakes or $M _ { - }$ false negative mistakes, then every randomized online learner makes at least $\scriptstyle { \frac { 1 } { 2 } } \operatorname* { m i n } \left\{ { \frac { 1 } { 2 } } { \sqrt { T M _ { - } } } , M _ { + } \right\}$ expected number of mistakes under apple tasting feedback. Finally, as an open question, they ask whether their results can be extended to the harder agnostic setting where the true labels can be noisy.

While Helmbold et al. [2000a] establish bounds on the minimax expected number of mistakes in the realizable setting, their bounds are in terms of the existence of an algorithm with certain properties. This is in contrast to much of online learning theory, where minimax regret is often quantified in terms of combinatorial dimensions that capture the complexity of the hypothesis class [Littlestone, 1987, Ben-David et al., 2009, Daniely et al., 2011, Rakhlin et al., 2015]. Accordingly, we revisit apple tasting and study online learnability from a combinatorial perspective. In particular, we are interested in identifying combinatorial dimensions that tightly quantify the minimax regret for apple tasting in both the realizable and agnostic settings. To that end, our main contributions are:

(1) We close the open question posed by Helmbold et al. [2000a] by showing that the minimax expected regret in the agnostic setting, under apple tasting feedback, is at most $3 \sqrt { \mathrm { L } ( \mathcal { H } ) T \log ( T ) }$ and at least $\sqrt { \frac { \mathrm { L } ( \mathcal { H } ) T } { 8 } }$ , where $\operatorname { L } ( \mathcal { H } )$ is the Littlestone dimension of $\mathcal { H }$ .   
(2) On the other hand, we show that the Littlestone dimension alone does not give a tight quantitative characterization in the realizable setting. Instead, we show that the minimax expected number of mistakes in the realizable setting, under apple tasting feedback is $\Theta \Big ( \operatorname* { m a x } \Big \{ \sqrt { ( \mathrm { W } ( \mathcal { H } ) - 1 ) T } , 1 \Big \} \Big ) ,$ where $\mathrm { W } ( \mathscr { H } )$ is the Effective width of $\mathcal { H }$ , a new combinatorial parameter that accounts for the asymmetric nature of the feedback.   
(3) Using the bound above, we establish the following trichotomy on the minimax rates in the realizable setting: (i) $\Theta ( 1 )$ when $\mathrm { W } ( \mathscr { H } ) = 1$ , (ii) $\Theta ( { \sqrt { T } } )$ when $1 < \mathrm { W } ( \mathscr { H } ) < \infty$ , and (iii) $\Theta ( T )$ when $\mathrm { W } ( \mathscr { H } ) = \infty$ .

To prove (1), we extend the EXP3.G algorithm from Alon et al. [2015] to binary prediction with expert advice. Then, we use the standard technique from Ben-David et al. [2009] to construct an agnostic learner using a realizable, mistake-bound learner in the full-information setting. To prove the upper bound in (2), we define a new combinatorial parameter, called the Effective width, and use it to construct a deterministic online learner in the realizable, full-information feedback setting with constraints on the number of false positive and false negative mistakes. We then use this online learner and a conversion technique from Helmbold et al. [2000a] to construct a randomized online learner in the realizable, apple tasting feedback setting with the stated guarantee in (2). For the lower bound in (2), we consider a new combinatorial object called an apple tree and use it to explicitly construct a hard, realizable stream for any randomized, apple tasting learner. This is in contrast to Helmbold et al. [2000a], who prove lower bounds on the minimax expected number of mistakes by converting randomized apple tasting learners into deterministic full-information feedback learners.

# 1.1 Related Works

Apple tasting is usually presented as an example of a more general partial feedback setting called partial monitoring games, where the player’s feedback is specified by a feedback matrix [Cesa-Bianchi and Lugosi, 2006, Bart´ok et al., 2014]. Of particular interest is the work by Bart´ok [2012], who gives a beautiful result (Theorem 2) characterizing the minimax rates in different partial monitoring games (including apple tasting). However, this is done for a slightly different setting where there is no hypothesis class $\mathcal { H }$ , but just a finite set of actions the learner can play. The goal here is to compete with the best fixed action in hindsight. In contrast, in our setting, there is a hypothesis class, often infinite in size, and the goal is compete against the best fixed hypothesis in hindsight. Related to partial monitoring games is sequential prediction with graph feedback, for which apple tasting feedback is also special case [Alon et al., 2015]. In this model, a learner plays a repeated game against an adversary. In each round, the learner selects one of $K$ actions but observes the losses for a subset of the actions determined by a combinatorial structure called a feedback graph. Alon et al. [2015] classify feedback graphs into three types and establish a trichotomy on the rates of the minimax regret based on the type of graph. In this paper, we extend the online learner presented in Alon et al. [2015] to the setting of binary prediction with expert advice to establish the minimax regret of apple tasting in the agnostic setting.

In a parallel direction, there has been an explosion of work using combinatorial dimension to give tight quantitative characterizations of online learnability. For example, Littlestone [1987] proposed the Littlestone dimension and showed that it exactly characterizes the optimal mistake bound of deterministic learners for online binary classification in the full-information, realizable setting. Later, Ben-David et al. [2009] show that the Littlestone dimension also provides a tight quantitative characterization of the optimal expected regret in the full-information, agnostic setting. Later, Daniely et al. [2011] define a multiclass extension of the Littlestone dimension and show that it provides a tight quantitative characterization of realizable and agnostic mutliclass online learnability under full-information feedback when the label space is finite. In their same work, Daniely et al. [2011] define the Bandit Littlestone dimension and show that it exactly characterizes the optimal mistake bound of deterministic learners in the realizable setting under partial feedback setting known as bandit feedback. Daniely and Helbertal [2013] and Raman et al. [2024] later show that the Bandit Littlestone dimension also characterizes agnostic bandit online learnability. Beyond binary and multiclass classification, combinatorial dimensions have been used to characterize online learnability for regression [Rakhlin et al., 2015], list classification [Moran et al., 2023], ranking [Raman et al., 2023b], and general supervised online learning models [Raman et al., 2023a].

# 2 Preliminaries

# 2.1 Notation

Let $\mathcal { X }$ denote the instance space and $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ denote a binary hypothesis class. Given an instance $x \in \mathcal { X }$ , and any collection of hypothesis $V \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , we let $V ( x ) : = \{ h ( x ) : h \in V \}$ denote the projection of $V$ onto $x$ . As usual, $\lfloor N \rfloor$ is used to denote $\{ 1 , 2 , \ldots , N \}$ .

# 2.2 Online Classification and Apple Tasting

In the standard binary online classification setting with full-information feedback a learner $\mathcal { A }$ plays a repeated game against an adversary over $T$ rounds. In each round $t \in [ T ]$ , the adversary picks a labeled instance $( x _ { t } , y _ { t } ) \in \mathcal { X } \times \{ 0 , 1 \}$ and reveals $x _ { t }$ to the learner. The learner makes a (possibly randomized) prediction $\mathcal { A } ( x _ { t } ) \in \{ 0 , 1 \}$ . Finally, the adversary reveals the true label $y _ { t }$ and the learner suffers the 0-1 loss $\mathbb { 1 } \{ \mathcal { A } ( x _ { t } ) \neq y _ { t } \}$ . Given a hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , the goal of the learner is to output predictions such that its expected regret

$$
\mathrm { R } _ { { \mathcal A } } ( T , { \mathcal H } ) : = \operatorname* { s u p } _ { ( x _ { 1 } , y _ { 1 } ) , \ldots , ( x _ { T } , y _ { T } ) } \left( { \mathbb E } \left[ \sum _ { t = 1 } ^ { T } { \mathbb 1 } \{ { \mathcal A } ( x _ { t } ) \neq y _ { t } \} \right] - \operatorname* { i n f } _ { h \in { \mathcal H } } \sum _ { t = 1 } ^ { T } { \mathbb 1 } \left\{ h ( x _ { t } ) \neq y _ { t } \right\} \right)
$$

is small, where the expectation is only over the randomness of the learner. A hypothesis class $\mathcal { H }$ is said to be online learnable under full-information feedback, if there exists an (potentially randomized) online learning algorithm $\mathcal { A }$ such that $\mathrm { R } _ { \cal A } ( T , { \mathcal { H } } ) = o ( T )$ while $\mathcal { A }$ receives the true label $y _ { t }$ at the end of each round. If it is guaranteed that the learner always observes a sequence of examples labeled by some hypothesis $h \in \mathcal H$ , then we say we are in the realizable setting and the goal of the learner is to minimize its expected cumulative mistakes,

$$
\mathrm { M } _ { \boldsymbol { A } } ( \boldsymbol { T } , \mathcal { H } ) : = \operatorname* { s u p } _ { h \in \mathcal { H } } \operatorname* { s u p } _ { x _ { 1 } , \ldots , x _ { T } } \mathbb { E } \left[ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \left\{ \boldsymbol { A } ( x _ { t } ) \neq h ( x _ { t } ) \right\} \right] ,
$$

where again the expectation is taken only with respect to the randomness of the learner. In the apple tasting feedback model, the adversary still picks a labeled instance $( x _ { t } , y _ { t } ) \in \mathcal { X } \times \{ 0 , 1 \}$ and reveals $x _ { t }$ to the learner. However, the learner only gets to observe the true label $y _ { t }$ if they predict $\hat { y } _ { t } = 1$ . Analogous to the full-information setting, a hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ is online learnable under apple tasting feedback, if there exists an online learning algorithm whose expected regret, under apple tasting feedback, on any sequence of labeled instances is $o ( T )$ .

Definition 1 (Agnostic Online Learnability under Apple Tasting Feedback). A hypothesis class $\mathcal { H }$ is online learnable under apple tasting feedback, if there exists an algorithm $\mathcal { A }$ such that $\mathrm { R } _ {  { \mathcal { A } } } ( T ,  { \mathcal { H } } ) = o ( T )$ while $\mathcal { A }$ only receives feedback when predicting 1.

As in the full-information setting, if it is guaranteed that the sequence of examples is labeled by some hypothesis $h \in { \mathcal { H } }$ , then we say we are in the realizable setting and an analogous definition of learnability under apple tasting feedback follows.

Definition 2 (Realizable Online Learnability under Apple Tasting Feedback). A hypothesis class $\mathcal { H }$ is online learnable under apple tasting feedback in the realizable setting, if there exists an algorithm $\mathcal { A }$ such that $\mathrm { M } _ { \mathcal { A } } ( T , \mathcal { H } ) = o ( T )$ while $\mathcal { A }$ only receives feedback when predicting 1.

# 2.3 Trees and Combinatorial Dimensions

In online learning, combinatorial dimensions are defined in terms of trees, a basic unit that captures temporal dependence. A binary tree $\tau$ of depth $d$ is complete if it admits the following recursive structure. A depth one complete binary tree is a single root node with left and right outgoing edges. A complete binary tree $\tau$ of depth $d$ has a root node whose left and right subtrees are each complete binary trees of depth $d - 1$ . Given a complete binary tree $\tau$ , we can label its internal nodes and edges by elements of $\mathcal { X }$ and $\{ 0 , 1 \}$ respectively to get a Littlestone tree.

Definition 3 (Littlestone tree). A Littlestone tree of depth d is a complete binary tree of depth d where the internal nodes are labeled by instances of $\mathcal { X }$ and the left and right outgoing edges from each internal node are labeled by 0 and 1 respectively.

Given a Littlestone tree $\tau$ of depth $d$ , a root-to-leaf path down $\tau$ is a bitstring $\sigma \in \{ 0 , 1 \} ^ { d }$ indicating whether to go left ( $\sigma _ { i } = 0$ ) or to go right ( $\sigma _ { i } = 1$ ) at each depth $i \in [ d ]$ . A path $\sigma \in \{ 0 , 1 \} ^ { d }$ down $\tau$ gives a sequence of labeled instances $\{ ( x _ { i } , \sigma _ { i } ) \} _ { i = 1 } ^ { d }$ , where $x _ { i }$ is the instance labeling the internal node following the prefix $\left( \sigma _ { 1 } , . . . , \sigma _ { i - 1 } \right)$ down the tree. A hypothesis $h _ { \sigma } \in { \mathcal { H } }$ shatters a path $\sigma \in \{ 0 , 1 \} ^ { d }$ , if for every $i \in [ d ]$ , we have $h _ { \sigma } ( x _ { i } ) = \sigma _ { i }$ . In other words, $h _ { \sigma }$ is consistent with the labeled examples when following $\sigma$ . A Littlestone tree $\tau$ is shattered by $\mathcal { H }$ if for every root-to-leaf path $\sigma$ down $\tau$ , there exists a hypothesis $h _ { \sigma } \in { \mathcal { H } }$ that shatters it. Using this notion of shattering, we define the Littlestone dimension of a hypothesis class.

Definition 4 (Littlestone dimension). The Littlestone dimension of $\mathcal { H }$ , denoted $\operatorname { L } ( \mathcal { H } )$ , is the largest $d \in \mathbb { N }$ such that there exists a Littlestone tree $\tau$ of depth d shattered by $\mathcal { H }$ . If there exists shattered Littlestone trees $\tau$ of arbitrary depth, then we say that $\mathrm { L } ( \mathcal { H } ) = \infty$ .

Remarkably, the Littlestone dimension gives a tight quantitative characterization of realizable learnability under full-information feedback. In particular, Littlestone [1987] gives a generic deterministic algorithm, termed the Standard Optimal Algorithm (SOA), and shows that it makes at most $\operatorname { L } ( \mathcal { H } )$ number of mistakes on any realizable stream. Moreover, they showed that for every deterministic learner, there exists a realizable stream that can force at least $\operatorname { L } ( \mathcal { H } )$ mistakes, proving that the Ldim exactly quantifies the mistake bound for deterministic realizable learnability under full-information feedback.

Under apple tasting feedback, one can use the lower and upper bounds derived by Helmbold et al. [2000a] to deduce that the Ldim also provides a qualitative characterization of realizable learnability. However, unlike the full-information feedback setting, the Ldim alone cannot provide matching lower and upper bounds on the minimax expected number of mistakes under apple tasting feedback. Indeed, for the simple class of singletons over the natural numbers, $\mathcal { H } _ { \mathrm { s i n g } } : = \{ x \mapsto \mathbb { 1 } \{ x = a \} : a \in \mathbb { N } \}$ we have that $\mathrm { L } ( \mathcal { H } _ { \mathrm { s i n g } } ) = 1$ while the minimax expected number of mistakes scales with the time horizon $T$ (see Section 3.2). On the other hand, for the “flip” of the singletons, $\mathcal { H } = \{ x \mapsto \mathbb { 1 } \{ x \neq a \} : a \in \mathbb { N } \}$ , we also have that $\mathrm { L } ( \mathcal { H } ) = 1$ , but $\mathcal { H }$ is trivially learnable in at most 1 mistake in the realizable setting. Accordingly, new ideas are needed to handle the asymmetric nature of apple tasting feedback.

As a first step, we go beyond the symmetric nature of complete binary trees and define a new asymmetric binary tree called an apple tree. In particular, a binary tree $\tau$ of depth $d$ and width $w$ is an apple tree if it admits the following recursive structure. An apple tree of width $w \geq d$ is a complete binary tree with depth $d$ . An apple tree with width $w = 1$ and depth $d$ is a degenerate binary tree of depth $d$ where every internal node has only a left child. An apple tree ${ \mathcal { T } } ( w , d )$ of depth $d$ and width $w < d$ has a root node $\boldsymbol { v }$ whose left subtree is an apple tree $\tau ( w , d - 1 )$ and whose right subtree is an apple tree $\mathcal { T } ( w - 1 , d - 1 )$ . At a high-level, the width of an apple tree $w$ controls the number of ones any path starting from the root can have before the path ends. The depth $d$ of an apple tree controls the maximum number of zeros along any path starting from the root. From this perspective, one can alternatively construct an apple tree of width $w$ and depth $d$ by starting with a complete binary tree of depth $d$ and then trimming each path starting from the root node such that it ends once it contains $w$ ones or until a leaf node has been reached. See Figure $1$ for some examples of apple trees.

Similar to Littlestone trees, we can label the internal nodes of an apple tree with instances in $\mathcal { X }$ and the edges with elements of $\{ 0 , 1 \}$ . By doing so, we get an Apple Littlestone (AL) tree.

Definition 5 (Apple Littlestone tree). An Apple Littlestone tree of width w and depth d is an apple tree of width w and depth d where the internal nodes are labeled by instances of $\mathcal { X }$ and the left and right outgoing edges from each internal node are labeled by 0 and 1 respectively.

The notion of shattering for Littlestone trees extends exactly to AL trees. Formally, an AL tree ${ \mathcal { T } } ( w , d )$ of width $w$ and depth $d$ is shattered by $\mathcal { H }$ , if for every path $\sigma$ down the tree $\tau$ , there exists a hypothesis $h _ { \sigma } \in { \mathcal { H } }$ consistent with $\{ ( x _ { i } , \sigma _ { i } ) \} _ { i = 1 } ^ { | \sigma | }$ . Note that, unlike Littlestone trees, AL trees are imbalanced. In fact, for an AL tree $\tau$ of width $w$ and depth $d$ , there can be at most $w$ ones along any valid path $\sigma$ down the tree before the path ends. Therefore, not all root-to-leaf paths are of the same length. Nevertheless, this notion of shattering is still well defined and naturally leads to a combinatorial dimension analogous to the Littlestone dimension.

![](images/e2509523b6f370512e5d4b0dcdd0d17236bea7395711fe1dee2d41d151ae639c.jpg)  
Figure 1: Shattered Apple Littlestone trees of (width, depth): $( 3 , 3 )$ (left), $( 2 , 3 )$ (middle), and $( 1 , 3 )$ (right).

Definition 6 (Apple Littlestone dimension). The Apple Littlestone dimension of $\mathcal { H }$ at width $w \in \mathbb { N }$ , denoted $\mathrm { A L } _ { w } ( \mathcal { H } )$ , is the largest d such that there exists an apple tree ${ \mathcal { T } } ( w , d )$ of width $w$ and depth d shattered by $\mathcal { H }$ . If there exists shattered Apple Littlestone trees $\tau$ with width $w$ of arbitrarily large depth, then we say that $\mathrm { A L } _ { w } ( \mathcal { H } ) = \infty$ . If there are no shattered apple trees $\tau$ of width $w$ , then we say that $\mathrm { A L } _ { w } ( \mathcal { H } ) = 0$ .

In general, the value of $\mathrm { A L } _ { w } ( \mathcal { H } )$ for $w \leq \mathrm { L } ( \mathscr { H } )$ can be much larger than $\operatorname { L } ( \mathcal { H } )$ . For example, even for the class of singletons defined over N, we have that $\mathrm { A L } _ { 1 } ( \mathcal { H } _ { \mathrm { s i n g } } ) = \infty$ while $\mathrm { L } ( \mathcal { H } _ { \mathrm { s i n g } } ) = 1$ . Accordingly, unlike the Ldim, the Apple Littlestone dimension (ALdim), does not provide a qualitative characterization of learnability. Instead, using the ALdim, we define a new combinatorial parameter termed the Effective width. In Section 3, we show that the Effective width provides a tight quantitative characterization of realizable learnability under apple tasting feedback.

Definition 7 (Effective width). The Effective width of a hypothesis class $\mathcal { H }$ , denoted $\mathrm { W } ( \mathscr { H } )$ , is the smallest $w \in \mathbb { N }$ such that $\mathrm { A L } _ { w } ( \mathcal { H } ) < \infty$ . If there is no $w \in \mathbb { N }$ such that $\mathrm { A L } _ { w } ( \mathcal { H } ) < \infty$ , then we say that $\mathrm { W } ( \mathscr { H } ) = \infty$ .

The following lemma, whose proof is in Appendix B, establishes important properties of $\mathrm { A L } _ { w } ( \mathcal { H } )$ and $\mathrm { W } ( \mathscr { H } )$ that we use to characterize learnability.

Lemma 1 (Structural Properties). For every $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , the following statements are true.

(i) $\mathrm { A L } _ { w _ { 1 } } ( \mathcal { H } ) \geq \mathrm { A L } _ { w _ { 2 } } ( \mathcal { H } )$ for all $w _ { 1 } < w _ { 2 }$ .   
(ii) $\mathrm { A L } _ { w } ( \mathcal { H } ) \geq \operatorname* { m i n } \{ w , \mathrm { L } ( \mathcal { H } ) \}$ .   
(iii) $\mathrm { A L } _ { w } ( \mathcal { H } ) = \mathrm { L } ( \mathcal { H } )$ for all $w \geq \operatorname { L } ( \mathscr { H } ) + 1$ when $\mathrm { L } ( \mathcal { H } ) < \infty$ .   
(iv) $\mathrm { W } ( \mathscr { H } ) \leq \mathrm { L } ( \mathscr { H } ) + 1$ when $\mathrm { L } ( \mathcal { H } ) < \infty$ .   
(v) $\mathrm { W } ( \mathcal { H } ) < \infty \Longleftrightarrow \mathrm { L } ( \mathcal { H } ) < \infty$ .

Property (iv) can be tight in the sense that for the class of singletons, $\mathrm { W } ( \mathcal { H } _ { \mathrm { s i n g } } ) = 2$ while $\mathrm { L } ( \mathcal { H } _ { \mathrm { s i n g } } ) = 1$ . Moreover, one cannot hope to lower bound $\mathrm { W } ( \mathscr { H } )$ in terms of $\operatorname { L } ( \mathcal { H } )$ . Indeed, for any finite hypothesis class $\mathcal { H }$ , we have that $\mathrm { W } ( \mathscr { H } ) = 1$ while $\operatorname { L } ( \mathcal { H } )$ can be made arbitrarily large. Finally, as an example, we also compute the Effective width for the $k$ -wise generalization of ${ \mathcal { H } } _ { \mathrm { s i n g } }$ in Appendix G.

# 3 Realizable Learnability

In this section, we revisit the learnability of apple tasting in the realizable setting, first studied by Helmbold et al. [2000a]. Our main result is Theorem 2, which lower- and upper bounds the minimax expected number of mistakes in terms of the Littlestone dimension and the Effective width.

Theorem 2 (Realizable Learnability). For any hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ ,

$$
\begin{array} { r } { \frac { 1 } { 8 } \operatorname* { m i n } \biggr \{ \operatorname* { m a x } \biggr \{ \sqrt { ( \mathbb { W } ( \mathcal { H } ) - 1 ) T } , \mathrm { L } ( \mathcal { H } ) \biggr \} , T \biggr \} \leq \underset { \mathcal { A } } { \operatorname* { i n f } } \mathrm { M } _ { \mathcal { A } } ( T , \mathcal { H } ) \leq \mathrm { A L } _ { \mathbb { W } ( \mathcal { H } ) } ( \mathcal { H } ) + 2 \sqrt { ( \mathbb { W } ( \mathcal { H } ) - 1 ) T } , } \end{array}
$$

The lower and upper bounds of Theorem 2 can be tight up to constant factors. There are two cases to consider. When $\mathrm { W } ( \mathscr { H } ) = 1$ , the lower and upper bounds in Theorem 2 reduce to $\begin{array} { r } { \frac { \mathrm { L } ( \mathcal { H } ) } { 8 } \leq \operatorname* { i n f } _ { \mathcal { A } } \mathrm { M } _ { \mathcal { A } } ( T , \mathcal { H } ) \leq \mathrm { A L } _ { 1 } ( \mathcal { H } ) } \end{array}$ for $T \geq \mathrm { L } ( \mathscr { H } )$ . Taking $| \mathcal { X } | = d < \infty$ and $\mathcal { H } = \{ 0 , 1 \} ^ { \mathcal { X } }$ gives that $\operatorname { L } ( \mathcal { H } ) = \operatorname { A L } _ { 1 } ( \mathcal { H } ) = d$ , ultimately implying that the lower- and upper bounds can be off by only a constant factor of $\frac { 1 } { 8 }$ . Secondly, consider the case where $\mathrm { W } ( \mathscr { H } ) \geq 2$ . Then, if $T \geq \mathrm { m a x } \{ \mathrm { W } ( \mathcal { H } ) - 1 , \mathrm { A L } _ { \mathrm { W } ( \mathcal { H } ) } ^ { 2 } ( \mathcal { H } ) \}$ , Theorem 2 implies that $\begin{array} { r } { \frac { 1 } { 8 } \sqrt { ( \mathrm { W } ( \mathcal { H } ) - 1 ) T } \leq } \end{array}$ $\begin{array} { r } { \operatorname* { i n f } _ { \cal A } \operatorname { M } _ { \cal A } ( T , \mathcal { H } ) \leq 3 \sqrt { ( \operatorname { W } ( \mathcal { H } ) - 1 ) T } } \end{array}$ , showing that the upper- and lower bounds are off only by a constant factor.

Theorem 2 implies that when $\mathrm { W } ( \mathscr { H } ) = 1$ , a constant upper bound on the expected regret is possible. In fact, when $\mathrm { A L } _ { 1 } ( \mathscr { H } ) < \infty$ , there exists a deterministic online learner which makes at most $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ mistakes in the realizable setting under apple tasting feedback (see Appendix A). On the other hand, Theorem 2 also shows that, in full generality, it is not possible to achieve a constant expected mistake bound under apple tasting feedback in the realizable setting. Indeed, if $\mathrm { W } ( \mathscr { H } ) > 1$ , then the worst-case expected mistakes of any randomized learner, under apple tasting feedback, is at least $\Omega ( { \sqrt { T } } )$ . This is in contrast to the fullinformation setting, where the minimax expected number of mistakes in the realizable setting is constant, and that too achieved by a deterministic learner (i.e SOA). Accordingly, Theorem 2 gives a trichotomy in the minimax expected number of mistakes for the realizable setting.

Corollary 3 (Trichotomy in minimax expected number of mistakes). For any hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ ,

$$
\operatorname* { i n f } _ { A } \mathrm { M } _ { A } ( T , \mathcal { H } ) = \left\{ \begin{array} { l l } { \Theta ( 1 ) , } & { i f \mathrm { W } ( \mathcal { H } ) = 1 . } \\ { \Theta ( \sqrt { T } ) } & { i f 2 \leq \mathrm { W } ( \mathcal { H } ) < \infty . } \\ { \Theta ( T ) , } & { \mathrm { W } ( \mathcal { H } ) = \infty . } \end{array} \right.
$$

In Section 4, we will show that $\operatorname* { i n f } _ { A } \mathrm { R } _ { A } ( T , \mathcal { H } ) = \tilde { \Theta } ( \sqrt { T } )$ , where $\tilde { \Theta }$ hides poly-logarithmic factors in $T$ . With this in mind, Corollary 3 shows that when $\mathrm { W } ( \mathscr { H } ) \geq 2$ , realizable learnability under apple tasting feedback can be as hard as agnostic learnability under apple tasting feedback. Unfortunately, for many simple classes, like the singletons over N, we have $\mathrm { W } ( \mathscr { H } ) \geq$ 2. On the other hand, for classes containing hypothesis that rarely output 0, like the “flip” of the class of singletons, realizable learnability under apple tasting feedback can be as easy as realizable learnability under full-information feedback.

# 3.1 Upper Bounds for Randomized Learners in the Realizable Setting

We prove a slightly stronger upper bound than the one stated in Theorem 2.

Lemma 4 (Randomized Realizable Upper Bound). For any hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ ,

$$
\operatorname* { i n f } _ { \mathcal { A } } \mathrm { M } _ { \mathcal { A } } ( T , \mathcal { H } ) \leq \operatorname* { i n f } _ { w \in \mathbb { N } } \left\{ \mathrm { A L } _ { w } ( \mathcal { H } ) + 2 \sqrt { ( w - 1 ) T } \right\} .
$$

The upper bound in Theorem 2 follows by picking $w = \mathrm { W } ( \mathscr { H } )$ . If one picks $w = \operatorname { L } ( \mathcal { H } ) + 1$ , then $\mathrm { A L } _ { w } ( \mathcal { H } ) = \mathrm { L } ( \mathcal { H } )$ and we get an upper bound of $3 \sqrt { \mathrm { L } ( \mathcal { H } ) T }$ on the expected mistakes.

Lemma 4 follows from composing the next two lemmas. Lemma 5 shows that if $\mathrm { A L } _ { w } ( \mathcal { H } ) <$ $\infty$ , then there exists a deterministic online learner, under full-information feedback, that makes at most $w - 1$ false negative mistakes and at most $\mathrm { A L } _ { w } ( \mathcal { H } )$ false positive mistakes. Lemma 6 is from Helmbold et al. [2000a] and shows how to convert any online learner under full-information feedback into an online learner under apple tasting feedback.

Lemma 5. For any $\mathcal { H } \subset \{ 0 , 1 \} ^ { \mathcal { X } }$ and $w \in \mathbb { N }$ such that $\mathrm { A L } _ { w } ( \mathscr { H } ) < \infty$ , there exists a deterministic online learner which, under full-information feedback, makes at most $w - 1$ false negative mistakes and at most $\mathrm { A L } _ { w } ( \mathcal { H } )$ false positive mistakes in the realizable setting.

Proof. Suppose $w \in \mathbb { N }$ such that $\mathrm { A L } _ { w } ( \mathcal { H } ) < \infty$ and denote $\mathcal { A }$ to be Algorithm 1.

# Algorithm 1 Realizable Algorithm Under Full-Information Feedback

Input: $V _ { 1 } = \mathcal { H }$ , pick $w _ { 1 } = w$ such that $\mathrm { A L } _ { w } ( \mathcal { H } ) < \infty$

1 for $t = 1 , . . . , T$ do   
2 Receive $x _ { t }$ .   
3 For each $y \in \{ 0 , 1 \}$ , define $V _ { t } ^ { y } = \{ h \in V _ { t } \mid h ( x _ { t } ) = y \}$ .   
4 if $V _ { t } ( x _ { t } ) = \{ y \}$ then   
5 Predict ˆyt = y.   
6 else   
7 If $| V _ { t } ^ { 1 } | \geq 1$ , and $\mathrm { A L } _ { w _ { t } } ( V _ { t } ^ { 0 } ) < \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ , predict $\hat { y } _ { t } = 1$ . Otherwise, predict $\hat { y } _ { t } = 0$ .   
8 Receive $y _ { t }$ and update $V _ { t } \gets V _ { t } ^ { y _ { t } }$ .   
9 If $\hat { y } _ { t } = 0$ and $y _ { t } = 1$ , then update $w _ { t + 1 }  w _ { t } - 1$ . Else, set $w _ { t + 1 } \gets w _ { t }$ .

# 10 end

Let $( x _ { 1 } , y _ { 1 } ) , . . . , ( x _ { T } , y _ { T } )$ be the stream to be observed by $\mathcal { A }$ . We show that $\mathcal { A }$ , initialized at $w _ { 1 } = w$ , makes at most $\mathrm { A L } _ { w } ( \mathcal { H } )$ false positive mistakes and at most $w - 1$ false negative mistakes. Let $S _ { + } = \{ t \in [ T ] \mid \hat { y } _ { t } = 1$ and $y _ { t } = 0 \}$ be the set of time points where $\mathcal { A }$ makes false positive mistakes, and $S _ { - } = \{ t \in [ T ] \mid \hat { y } _ { t } = 0$ and $y _ { t } = 1 \}$ be the set of time points where $\mathcal { A }$ makes false negative mistakes. We show $| S _ { + } | \leq \mathrm { A L } _ { w } ( \mathcal { H } )$ by first establishing

$$
\mathrm { A L } _ { w _ { t + 1 } } ( V _ { t + 1 } ) \leq \mathrm { A L } _ { w _ { t } } ( V _ { t } ) - \mathbb { 1 } \{ t \in S _ { + } \} , \qquad \forall t \in [ T ] .
$$

This inequality then implies that the number of false positive mistakes of $\mathcal { A }$ is

$$
\begin{array} { r l } {  { \sum _ { t = 1 } ^ { T } \mathbb { 1 } \{ t \in S _ { + } \} \le \sum _ { t = 1 } ^ { T } ( \mathrm { A L } _ { w _ { t } } ( V _ { t } ) - \mathrm { A L } _ { w _ { t + 1 } } ( V _ { t + 1 } ) ) } } \\ & { = \mathrm { A L } _ { w _ { 1 } } ( V _ { 1 } ) - \mathrm { A L } _ { w _ { T + 1 } } ( V _ { T + 1 } ) } \\ & { \le \mathrm { A L } _ { w _ { 1 } } ( V _ { 1 } ) = \mathrm { A L } _ { w } ( \mathcal { H } ) . } \end{array}
$$

To prove inequality (1), we consider the two cases: $t \in S _ { + }$ and $t \not \in S _ { + }$ . Suppose $t \in S _ { + }$ . Then, we know that $\hat { y } _ { t } = 1$ and by the prediction rule of $\mathcal { A }$ , we must have $\mathrm { A L } _ { w _ { t } } ( V _ { t } ^ { 0 } ) < \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ .

Since $y _ { t } = 0$ , we further obtain that $V _ { t + 1 } = V _ { t } ^ { 0 }$ and $w _ { t + 1 } = w _ { t }$ in this case. This yields $\mathrm { A L } _ { w _ { t + 1 } } ( V _ { t + 1 } ) < \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ , which subsequently implies $\mathrm { A L } _ { w _ { t + 1 } } ( V _ { t + 1 } ) \leq \mathrm { A L } _ { w _ { t } } ( V _ { t } ) - \mathbb { 1 } \{ t \in S _ { + } \}$ .

Now, let us consider the case when $t \not \in S _ { + }$ . In the case when $t \notin S _ { + } \cup S _ { - }$ , we have $w _ { t + 1 } = w _ { t }$ and $\mathbb { 1 } \{ t \in S _ { + } \} = 0$ . Thus, we trivially obtain $\mathrm { A L } _ { w _ { t + 1 } } ( V _ { t + 1 } ) \leq \mathrm { A L } _ { w _ { t } } ( V _ { t } ) - \mathbb { 1 } \left\{ t \in S _ { + } \right\}$ since $V _ { t + 1 } \subseteq V _ { t }$ . Next, let us consider the case when $t \in S _ { - }$ . In this case, we have $w _ { t + 1 } = w _ { t } - 1$ , $V _ { t } ~ = ~ V _ { t } ^ { 1 }$ , and $\mathbb { 1 } \{ t \in S _ { + } \} = 0$ . Thus, to establish inequality (1), it suffices to show that $\mathrm { A L } _ { w _ { t } - 1 } ( V _ { t } ^ { 1 } ) \leq \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ . Suppose, for the sake of contradiction, this is not true and we instead have $\mathrm { A L } _ { w _ { t } - 1 } ( V _ { t } ^ { 1 } ) > \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ . Let $d : = \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ . Note that $d > 0$ because there must exist $h _ { 1 } , h _ { 2 } \in V _ { t }$ such that $h _ { 1 } ( x _ { t } ) \neq h _ { 2 } ( x _ { t } )$ or otherwise $\mathcal { A }$ would not have made a false negative mistake. Since $\mathrm { A L } _ { w _ { t } - 1 } ( V _ { t } ^ { 1 } ) > d$ , we are guaranteed the existence of an AL tree $\mathcal { T } _ { 1 } ( w _ { t } - 1 , d )$ shattered by $V _ { t } ^ { 1 }$ . Furthermore, as $\hat { y } _ { t } = 0$ and $| V _ { t } ^ { 1 } | \geq 1$ , the prediction rule implies that $\mathrm { A L } _ { w _ { t } } ( V _ { t } ^ { 0 } ) \geq \mathrm { A L } _ { w _ { t } } ( V _ { t } ) = d$ . Accordingly, we are also guaranteed the existence of an AL tree $\mathcal { T } _ { 0 } ( w _ { t } , d )$ shattered by $V _ { t } ^ { 0 }$ . Now consider an AL tree $\tau$ that has $x _ { t }$ in its root-node, has a subtree $\mathcal { T } _ { 0 } ( w _ { t } , d )$ attached to left-outgoing edge from the root-node and has a subtree $\mathcal { T } _ { 1 } ( w _ { t } - 1 , d )$ attached to right-outgoing edge from the root-node. Since all hypotheses in $V _ { t } ^ { 0 }$ output $0$ on $x _ { t }$ and all hypotheses in $V _ { t } ^ { 1 }$ output $1$ on $x _ { t }$ , the tree $\tau$ shattered by $V _ { t }$ . Since $\tau$ is a valid AL tree of width $w _ { t }$ and depth $d + 1$ , we have that $\mathrm { A L } _ { w _ { t } } ( V _ { t } ) \geq d + 1$ , a contradiction to our assumption that $\mathrm { A L } _ { w _ { t } } ( V _ { t } ) = d$ . Therefore, we must have $\mathrm { A L } _ { w _ { t } - 1 } ( V _ { t } ^ { 1 } ) \leq \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ when $t \in S _ { - }$ .

Next, we show that $\mathcal { A }$ makes at most $w - 1$ false negative mistakes. Let $t ^ { \star } \in [ T ]$ be the time point where the algorithm makes its $( w - 1 )$ -th false negative mistake. If such time point $t ^ { \star }$ does not exist, then we trivially have $| S _ { - } | \le w - 2 < w - 1$ . We now consider the case when $t ^ { \star } \in [ T ]$ exists. It suffices to show that, $\forall t > t ^ { \star }$ , we have $t \notin S _ { - }$ . Suppose, for the sake of contradiction, $\exists t > t ^ { \star }$ such that $t \in S _ { - }$ . Since $\hat { y } _ { t } = 0$ and $y _ { t } = 1$ , we must have $| V _ { t } ^ { 1 } | \geq 1$ . Thus, the prediction strategy implies that $\mathrm { A L } _ { w _ { t } } ( V _ { t } ^ { \cup } ) \geq \mathrm { A L } _ { w _ { t } } ( V _ { t } )$ . Given that $t > t ^ { \star }$ and $\mathcal { A }$ has already made $w - 1$ false negative mistakes, we must have $w _ { t } = 1$ . Thus, we have ${ \mathrm { A L } } _ { 1 } ( V _ { t } ^ { 0 } ) \geq { \mathrm { A L } } _ { 1 } ( V _ { t } ) = : d$ . Note that $d \geq 1$ because there must exist $h _ { 1 } , h _ { 2 } \in V _ { t }$ such that $h _ { 1 } ( x _ { t } ) \neq h _ { 2 } ( x _ { t } )$ . Since $\mathrm { A L } _ { 1 } ( V _ { t } ^ { 0 } ) \geq d$ , we are guaranteed the existence of an AL tree ${ \mathcal { T } } _ { 0 } ( 1 , d )$ of width 1 and depth $d$ shattered by $V _ { t } ^ { 0 }$ . Next, consider a tree $\tau$ with $x _ { t }$ on the root node and has a subtree ${ \mathcal { T } } _ { 0 } ( 1 , d )$ attached to the left-outgoing edge from the root node. Let $h \in V _ { t }$ any hypothesis such that $h ( x _ { t } ) = 1$ . The hypothesis $h$ must exist because $| V _ { t } ^ { 1 } | \geq 1$ . By putting $h$ in the leaf node following the right-outgoing edge from the root node in $\tau$ , it is clear that $\tau$ is a valid AL tree of width 1 and depth $d + 1$ shattered by $V _ { t }$ . The existence of $\tau$ implies that $\mathrm { A L } _ { 1 } ( V _ { t } ) \geq d + 1$ , a contradiction to our assumption $\mathrm { A L } _ { 1 } ( V _ { t } ) = d$ . Thus, $\forall t > t ^ { \star }$ , we have $t \notin S _ { - }$ . Therefore, $\mathcal { A }$ makes no more than $w - 1$ false negative mistakes. ■

We remark that Helmbold et al. [2000b] also give a deterministic online learner in the full-information setting under constraints on the number of false positive and false negative mistakes (see Algorithm SCS in [Helmbold et al., 2000b, Section 2]). However, similar to Helmbold et al. [2000a], their algorithm checks the existence of an online learning algorithm satisfying certain properties. We extend on this result by giving an SOA-type algorithm that only requires computing combinatorial dimensions.

Lemma 6 is the restatement of Corollary 2 in Helmbold et al. [2000a]. For completeness sake, we provide a proof in Appendix C. Lemma 4 follows by composing Lemma 5 and Lemma 6.

Lemma 6 (Helmbold et al. [2000a]). For any $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , if there exists a deterministic learner which, under full-information feedback, makes at most $M _ { - }$ false negative mistakes and at most $M _ { + }$ false positive mistakes, then there exists a randomized learner, whose expected number of mistakes, under apple tasting feedback, is at most $M _ { + } + 2 \sqrt { T M _ { - } }$ in the realizable setting.

# 3.2 Lower Bounds for Randomized Learners in the Realizable Setting

As in the upper bound, we prove a slightly stronger lower bound than the one stated in Theorem 2.

Lemma 7 (Realizable Lower Bound). For any hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ ,

$$
\operatorname* { i n f } _ { A } \mathrm { M } _ { A } ( T , \mathcal { H } ) \geq \frac { 1 } { 8 } \operatorname* { s u p } _ { w \in \mathrm { N } } \sqrt { \operatorname* { m i n } \{ w , \mathrm { L } ( \mathcal { H } ) , T \} \operatorname* { m i n } \{ \mathrm { A L } _ { w } ( \mathcal { H } ) , T \} } .
$$

The lower bounds in Theorem 2 follows by picking $w = \mathrm { W } ( \mathscr { H } ) - 1$ and $w = \operatorname { L } ( \mathcal { H } ) + 1$ respectively. When $w = \mathrm { W } ( \mathscr { H } ) - 1$ , we have that $\operatorname* { m i n } \{ w , \mathrm { L } ( \mathcal { H } ) , T \} = \operatorname* { m i n } \{ \mathrm { W } ( \mathcal { H } ) - 1 , T \}$ and $\operatorname* { m i n } \{ \mathrm { A L } _ { w } ( \mathcal { H } ) , T \} \geq \operatorname* { m i n } \{ \mathrm { W } ( \mathcal { H } ) - 1 , T \}$ using Lemma 1 (ii) and (iv). On the other hand, when $w = \mathrm { L } ( \mathscr { H } ) + 1$ , we have that $\operatorname* { m i n } \{ \mathrm { A L } _ { w } ( \mathcal { H } ) , T \} = \operatorname* { m i n } \{ \mathrm { L } ( \mathcal { H } ) , T \}$ using Lemma 1 (iii).

Proof. Let $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , $w \in \mathbb { N }$ , and $T \in \mathbb N$ be the time horizon. Since learning under apple tasting feedback implies learning under full-information feedback, a lower bound of $\frac { \operatorname* { m i n } \{ T , \mathrm { L } ( \mathcal { H } ) \} } { 2 }$ on the minimax expected number of mistakes follows trivially from the full-information feedsince if this condition is not met, the claimed lower bound is at most back lower bound. Accordingly, for the remainder of the proof we suppose $\frac { \operatorname* { m i n } \{ T , \mathrm { L } ( \mathcal { H } ) \} } { 2 }$ $w \leq \operatorname* { m i n } \{ \mathrm { L } ( \mathcal { H } ) , T \}$ . Let $\tau$ be any , AL tree of width $w$ of depth $d = \left\lfloor \sqrt { w \operatorname* { m i n } \{ T , \mathrm { A L } _ { w } ( \mathcal { H } ) \} } \right\rfloor$ shattered by $\mathcal { H }$ . Such a tree must exist because $d \leq \mathrm { A L } _ { w } ( \mathcal { H } )$ . Let $\mathcal { A }$ be any randomized apple tasting online learner. Our goal will be to construct a hard, determinsitic, realizable stream of instances $( x _ { 1 } , y _ { 1 } ) , . . . , ( x _ { T } , y _ { T } )$ such that $\mathcal { A }$ ’s expected regret is at least $\textstyle { \frac { d } { 4 } }$ .

We first construct a path $\sigma ^ { \star }$ down $\tau$ recursively using $\mathcal { A }$ . Starting with $\sigma _ { 1 } ^ { \star }$ , let $A _ { 1 }$ be the event that $\mathcal { A }$ , if presented with $\lfloor { \frac { d } { w } } \rfloor$ copies of the root node $x _ { 1 } ^ { \star }$ , predicts 1 on at least one of the copies. Then, set $\sigma _ { 1 } ^ { \star } = 0$ if $\mathbb { P } ( A _ { 1 } ) \geq \frac { 1 } { 2 }$ and set $\sigma _ { 1 } ^ { \star } = 1$ otherwise. For $j \geq 2$ , let $x _ { 1 } ^ { \star } , . . . , x _ { j } ^ { \star }$ be the sequence of instances labeling the internal nodes along the prefix $( \sigma _ { 1 } ^ { \star } , . . . , \sigma _ { j - 1 } ^ { \star } )$ down $\tau$ . Let $A _ { j }$ be the event that $\mathcal { A }$ , if simulated with the sequence of $\left( j - 1 \right) \left\lfloor { \frac { d } { w } } \right\rfloor$ labeled instances consisting of $\left\lfloor { \frac { d } { w } } \right\rfloor$ copies of the labeled instance $( x _ { 1 } ^ { \star } , \sigma _ { 1 } ^ { \star } )$ , followed by $\left\lfloor { \frac { d } { w } } \right\rfloor$ copies of the labeled instance $( x _ { 2 } ^ { \star } , \sigma _ { 2 } ^ { \star } )$ ,..., followed by $\lfloor \frac { d } { w } \rfloor$ copies of the labeled instance $( x _ { j - 1 } ^ { \star } , \sigma _ { j - 1 } ^ { \star } )$ , predicts the label 1 at least once when presented with $\lfloor \frac { d } { w } \rfloor$ copies of the instance $\boldsymbol { x } _ { j } ^ { \star }$ . Set $\sigma _ { j } ^ { \star } = 0$ if $\mathbb { P } ( A _ { j } ) \geq \frac { 1 } { 2 }$ and set $\sigma _ { j } ^ { \star } = 1$ otherwise. Continue this process until $\sigma ^ { \star }$ is a valid path that reaches the end of tree $\tau$ .

We now construct our hard, labeled stream in blocks of size $\lfloor { \frac { d } { w } } \rfloor$ . Each block only contains a single labeled instance, repeated $\lfloor { \frac { d } { w } } \rfloor$ times. For the first block $B _ { 1 }$ , repeat the labeled instance $( x _ { 1 } ^ { \star } , \sigma _ { 1 } ^ { \star } )$ . Likewise, for block $B _ { j }$ for $2 \leq j \leq | \sigma ^ { \star } |$ , repeat for $\left\lfloor { \frac { d } { w } } \right\rfloor$ times the labeled instance $( x _ { j } ^ { \star } , \sigma _ { j } ^ { \star } )$ . Now, consider the stream $\boldsymbol { S } = ( B _ { 1 } , . . . , B _ { | \sigma ^ { \star } | } )$ obtained by concatenating the blocks $B _ { 1 } , . . . , B _ { | \sigma ^ { \star } | }$ in that order. If $\begin{array} { r } { | \sigma ^ { \star } | \left\lfloor \frac { d } { w } \right\rfloor < T } \end{array}$ , populate the rest of the stream $S$ with the labeled instance $( \ v x _ { | _ { \sigma ^ { \star } } | } ^ { \star } , \ v \sigma _ { | \sigma ^ { \star } | } ^ { \star } )$ .

We first claim that such a stream is realizable by $\mathcal { H }$ . This follows trivially from the fact that (1) $\sigma ^ { \star }$ is a valid path down $\tau$ , (2) by the definition of shattering, there exists a hypothesis $h \in \mathcal H$ such that for all $j \in [ | \sigma ^ { \star } | ]$ , we have $h ( x _ { j } ^ { \star } ) = \sigma _ { j } ^ { \star }$ and (3) our stream $S$ only contains labeled instances from the set $\{ ( x _ { j } ^ { \star } , \sigma _ { j } ^ { \star } ) \} _ { j }$ . We now claim that $\mathcal { A }$ ’s expected regret on the stream $S$ is at least $\textstyle { \frac { d } { 4 } }$ . To see this, observe that whenever $\sigma _ { j } ^ { \star } = 1$ , $\mathcal { A }$ ’s expected mistakes on the block $B _ { j }$ is at least $\frac { 1 } { 2 } \left\lfloor \frac { d } { w } \right\rfloor$ since $\mathcal { A }$ gets passed the labeled instance $( x _ { j } ^ { \star } , 1 )$ for $\left\lfloor { \frac { d } { w } } \right\rfloor$ iterations, but the probability that it never predicts 1 on this batch after seeing $B _ { 1 } , . . . , B _ { j - 1 }$ is $\mathbb { P } ( A _ { j } ^ { c } ) \geq { \frac { 1 } { 2 } }$ . Likewise, whenever $\sigma _ { j } ^ { \star } = 0$ , $\mathcal { A }$ ’s expected mistakes on the block $B _ { j }$ is at least $\frac { 1 } { 2 }$ since it gets passed the labeled instance $( x _ { j } ^ { \star } , 0 )$ for $\left\lfloor { \frac { d } { w } } \right\rfloor$ time points but predicts 1 on at least one of them with probability $\mathbb { P } ( A _ { j } ) \geq { \frac { 1 } { 2 } }$ .

We now lower bound the expected mistakes of $\mathcal { A }$ on the entire stream $S$ by considering the number of ones in $\sigma ^ { \star }$ on a case by case basis. Note that since $\sigma ^ { \star }$ is a valid path down $\tau$ , we have $w \leq | \sigma ^ { \star } | \leq d$ . Consider the case where $\sigma ^ { \star }$ has $w$ ones. Then, $\mathcal { A }$ ’s expected regret is at least its expected regret on those batches least $\begin{array} { r } { \frac { w } { 2 } \lfloor \frac { d } { w } \rfloor \ge \frac { w } { 2 } \frac { d } { 2 w } \ge \frac { d } { 4 } } \end{array}$ . Consider the case where where $\sigma ^ { \star }$ has $\sigma _ { j } ^ { \star } = 1$ $w - j$ . Thus, its expected regret is at ones for $w \geq j \geq 1$ . Then, $\sigma ^ { \star }$ is a valid path, it must be the case that there are $d - ( w - j )$ zero’s in $\sigma ^ { \star }$ . Therefore, $\mathcal { A }$ ’s expected regret is at least

$$
\frac { ( w - j ) } { 2 } \bigg \lfloor \frac { d } { w } \bigg \rfloor + \frac { d - w + j } { 2 } \geq \frac { d } { 2 } - \frac { w - j } { 2 } + \frac { w - j } { 2 } \bigg \lfloor \frac { d } { w } \bigg \rfloor \geq \frac { d } { 2 } .
$$

where the last inequality follows from the fact that $d \geq w$ . Thus, in all cases, $\mathcal { A }$ ’s expected regret is at least $\textstyle { \frac { d } { 4 } }$ . The claimed lower bound follows by using the fact that $d \ge$ $\sqrt { w \operatorname* { m i n } \{ T , \mathrm { A L } _ { w } ( \mathcal { H } ) \} } / 2$ . ■

# 4 Agnostic Learnability

We show that the Ldim quantifies the minimax expected regret in the agnostic setting under apple tasting feedback, closing the open problem posed by [Helmbold et al., 2000a, Page 138].

Theorem 8 (Agnostic Learnability). For any hypothesis class $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ ,

$$
\sqrt { \frac { \mathrm { L } ( \mathcal { H } ) T } { 8 } } \leq \operatorname* { i n f } _ { A } \mathrm { R } _ { A } ( T , \mathcal { H } ) \leq 3 \sqrt { \mathrm { L } ( \mathcal { H } ) T \ln T } .
$$

The lower bound in Theorem 8 follows directly from the full-information lower bound in the agnostic setting [Ben-David et al., 2009]. Therefore, in this section, we only focus on proving the upper bound. Our strategy will be in two steps. First, we modify the celebrated Randomized Exponential Weights Algorithm (REWA) [Cesa-Bianchi and Lugosi, 2006] to handle apple tasting feedback by using the ideas from Alon et al. [2015]. In particular, our algorithm EXP4.AT is an adaptation of EXP3.G from Alon et al. [2015] to binary prediction with expert advice under apple tasting feedback. Second, we give an agnostic online learner which uses the SOA to construct a finite set of experts that exactly covers $\mathcal { H }$ and then runs EXP4.AT using these experts. The upper bound in Theorem 8 follows immediately from the composition of these two results.

# 4.1 The EXP4.AT Algorithm

In this subsection, we present EXP4.AT, an adaptation of REWA to handle apple tasting feedback.

Theorem 9 (EXP4.AT Regret Bound). If $\begin{array} { r } { \eta = \sqrt { \frac { \ln N } { 2 T } } } \end{array}$ , then for any sequence of true labels $y _ { 1 } , . . . , y _ { T }$ , the predictions $\hat { y } _ { 1 } , . . . , \hat { y } _ { T }$ , output by EXP4.AT satisfy:

$$
\mathbb { E } \left[ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \left\{ \hat { y } _ { t } \neq y _ { t } \right\} \right] \leq \operatorname* { i n f } _ { j \in [ N ] } \sum _ { t = 1 } ^ { T } \mathbb { 1 } \left\{ \mathcal { E } _ { t } ^ { j } \neq y _ { t } \right\} + 3 \sqrt { T \ln N } .
$$

In order to prove Theorem 9, we need the following lemma which gives a second-order regret bound for the EXP4.AT algorithm. The proof of Lemma 10 follows a similar potentialfunction strategy as in the proof of Lemma 4 in Alon et al. [2015] and can be found in Appendix D.

Input: Learning rate $\eta \in ( 0 , \frac { 1 } { 2 } )$   
11 Let $q _ { 1 }$ be the uniform distribution over $[ N ]$   
12 for $t = 1 , . . . , T$ do   
13 Get advice $\mathcal { E } _ { t } ^ { 1 } , . . . , \mathcal { E } _ { t } ^ { N } \in \{ 0 , 1 \} ^ { N }$   
14 Compute $\begin{array} { r } { p _ { t } ^ { 1 } = ( 1 - \eta ) \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \mathcal { E } _ { t } ^ { i } + \eta } \end{array}$   
15 Predict $\hat { y } _ { t } = 1$ with probability $p _ { t } ^ { 1 }$ and $\hat { y } _ { t } = 0$ with probability $p _ { t } ^ { 0 } = 1 - p _ { t } ^ { 1 }$   
16 Observe true label yt if ˆyt = 1 and let ˆℓt(y) = 1{y̸=yt}1{yˆt=1}1   
17 For $i = 1 , . . . , N$ update $\begin{array} { r } { q _ { t + 1 } ^ { i } = \frac { q _ { t } ^ { i } \exp ( - \eta \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { i } ) ) } { \sum _ { j = 1 } ^ { N } q _ { t } ^ { j } \exp ( - \eta \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) ) } } \end{array}$

18 end

Lemma 10 (EXP4.AT Second-order Regret Bound). For any $\eta \in ( 0 , \frac { 1 } { 2 } )$ and any sequence of true labels $y _ { 1 } , . . . , y _ { T }$ , the probabilities $p _ { 1 } , . . . , p _ { T }$ output by EXP4.AT satisfy

$$
\sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \operatorname* { i n f } _ { j \in [ N ] } \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) \leq \frac { \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 1 } ( 1 - p _ { t } ^ { 1 } ) \hat { \ell } _ { t } ( 0 ) ^ { 2 } + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 1 } ( 1 - p _ { t } ^ { 1 } ) \hat { \ell } _ { t } ( 0 ) \leq \frac { \eta } { \eta }
$$

Theorem 9 follows by taking expectations of both sides of the inequality in Lemma 10. The full proof can be found in Appendix E.

# 4.2 Proof Sketch of Theorem 8

Given any hypothesis class $\mathcal { H }$ , we construct an agnostic online learner under apple tasting feedback with the claimed upper bound on expected regret. Similar to the generic agnostic online learner in the full-information setting [Ben-David et al., 2009], the high-level strategy is to use the SOA to construct a small set of experts $E$ such that $| E | \leq T ^ { \mathrm { L } ( \mathcal { H } ) }$ and for every $h \in \mathcal H$ , there exists an expert $\mathcal { E } _ { h } \in E$ such that $\mathcal { E } _ { h } ( x _ { t } ) = h ( x _ { t } )$ for all $t \in [ T ]$ . Then, our agnostic online learner will run EXP4.AT using this set of experts $E$ . The upper bound in Theorem 8 immediately follows from the guarantee of EXP4.AT in Theorem 9 and the fact that we have constructed an exact cover of $\mathcal { H }$ . The full proof of Theorem 8 can be found in Appendix F.

# 5 Discussion and Open Questions

In this work, we revisited the classical setting of apple tasting and studied learnability from a combinatorial perspective. Our work makes an important step towards developing learning theory for online classification under partial feedback. An important future direction is to extend this work to multiclass classification under various partial feedback models, such as those captured by feedback graphs [Alon et al., 2015].

With respect to apple tasting, there are still interesting open questions. For example, our focus in the realizable setting was on randomized learnability. Remarkably, under fullinformation feedback, randomness is not needed to design online learners with optimal mistake bounds (up to constant factors). It is therefore natural to ask whether randomness is actually needed in the realizable setting under apple tasting feedback.

Question 1. For any $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ with $\mathrm { W } ( \mathscr { H } ) < \infty$ , is inf Deterministic $\mathcal { A }$ $\mathrm { M } _ { \mathcal { A } } ( T , \mathcal { H } ) = o ( T ) ^ { \cdot }$ ? In Appendix A, we provide some partial answers. We show that if $\mathrm { W } ( \mathscr { H } ) = 1$ or $\mathrm { L } ( \mathcal { H } ) = 1$ , then such generic deterministic learners do exist with mistake bounds that are constant factors away from the lower bound in Theorem 7. We conjecture that the statement in the open question is true.

Our lower and upper bounds in the agnostic setting are matching up to a factor logarithmic in $T$ . Recently, Alon et al. [2021] showed that in the full-information setting, this $\log ( T )$ factor can be removed from the upper bound, meaning that the optimal expected regret in the agnostic setting under full-information feedback is $\Theta \big ( \sqrt { \mathrm { L } ( \mathcal { H } ) T } \big )$ . As an open question, we ask whether it is possible to also remove the factor of $\log ( T )$ from our upper bound in Theorem 8.

Question 2. For any $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , is it true that $\begin{array} { r } { \operatorname* { i n f } _ { A } \mathrm { R } _ { A } ( T , \mathcal { H } ) = \Theta ( \sqrt { \mathrm { L } ( \mathcal { H } ) T } ) ^ { \cdot } } \end{array}$ ?

# Acknowledgments

AT acknowledges the support of NSF via grant IIS-2007055. VR acknowledges the support of the NSF Graduate Research Fellowship. US acknowledges the support of the Rackham International Student Fellowship.

# References

Noga Alon, Nicolo Cesa-Bianchi, Ofer Dekel, and Tomer Koren. Online learning with feedback graphs: Beyond bandits. In Conference on Learning Theory, pages 23–35. PMLR, 2015.

Noga Alon, Omri Ben-Eliezer, Yuval Dagan, Shay Moran, Moni Naor, and Eylon Yogev. Adversarial laws of large numbers and optimal regret in online classification. In Proceedings of the 53rd Annual ACM SIGACT Symposium on Theory of Computing, pages 447–455, 2021.

G´abor Bart´ok. The role of information in online learning. 2012.

G´abor Bart´ok, Dean P Foster, D´avid P´al, Alexander Rakhlin, and Csaba Szepesv´ari. Partial monitoring—classification, regret bounds, and algorithms. Mathematics of Operations Research, 39(4):967–997, 2014.

Shai Ben-David, D´avid P´al, and Shai Shalev-Shwartz. Agnostic online learning. In COLT, volume 3, page 1, 2009.

Nicolo Cesa-Bianchi and G´abor Lugosi. Prediction, learning, and games. Cambridge university press, 2006.

Amit Daniely and Tom Helbertal. The price of bandit information in multiclass online classification. In Conference on Learning Theory, pages 93–104. PMLR, 2013.

Amit Daniely, Sivan Sabato, Shai Ben-David, and Shai Shalev-Shwartz. Multiclass learnability and the erm principle. In Sham M. Kakade and Ulrike von Luxburg, editors, Proceedings of the 24th Annual Conference on Learning Theory, volume 19 of Proceedings of Machine Learning Research, pages 207–232, Budapest, Hungary, 09–11 Jun 2011. PMLR.

David P Helmbold, Nicholas Littlestone, and Philip M Long. Apple tasting. Information and Computation, 161(2):85–139, 2000a.

David P Helmbold, Nicholas Littlestone, and Philip M Long. On-line learning with linear loss constraints. Information and Computation, 161(2):140–171, 2000b.

Nick Littlestone. Learning quickly when irrelevant attributes abound: A new linear-threshold algorithm. Machine Learning, 2:285–318, 1987.

Shay Moran, Ohad Sharon, Iska Tsubari, and Sivan Yosebashvili. List online classification. In The Thirty Sixth Annual Conference on Learning Theory, pages 1885–1913. PMLR, 2023.

Alexander Rakhlin, Karthik Sridharan, and Ambuj Tewari. Online learning via sequential complexities. J. Mach. Learn. Res., 16(1):155–186, 2015.

Ananth Raman, Vinod Raman, Unique Subedi, Idan Mehalel, and Ambuj Tewari. Multiclass online learnability under bandit feedback. In Proceedings of 35th International Conference on Algorithmic Learning Theory, 2024. accepted.

Vinod Raman, Unique Subedi, and Ambuj Tewari. A combinatorial characterization of online learning games with bounded losses. arXiv preprint arXiv:2307.03816, 2023a.

Vinod Raman, Unique Subedi, and Ambuj Tewari. Online learning with set-valued feedback. arXiv preprint arXiv:2306.06247, 2023b.

# A Upper bounds for Deterministic Learners in the Realizable Setting

In this section, we provide deterministic apple tasting learners for some special classes. Our first contribution shows that when $\mathrm { W } ( \mathscr { H } ) = 1$ , there exists deterministic online learner which makes at most $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ mistakes under apple tasting feedback.

Theorem 11 (Deterministic Realizable upper bound when $\mathrm { W } ( \mathscr { H } ) = 1$ ). For any $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ , there exists a deterministic online learner which, under apple tasting feedback, makes at most $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ mistakes in the realizable setting.

Proof. We will show that Algorithm 3 makes at most $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ mistakes in the realizable setting.

Algorithm 3 Deterministic Realizable Algorithm For Apple Tasting

Input: $V _ { 1 } = \mathcal { H }$

1 for $t = 1 , . . . , T$ do

2 Receive $x _ { t }$ .   
3 If there exists $h \in V _ { t }$ such that $h ( x _ { t } ) = 1$ , predict $\hat { y } _ { t } = 1$ . Else, predict $\hat { y } _ { t } = 0$ .   
4 If $\hat { y } _ { t } = 1$ , receive $y _ { t }$ and update $V _ { t + 1 } \gets \{ h \in V _ { t } : h ( x _ { t } ) = y _ { t } \}$

# 5 end

Let $t \in [ T ]$ be any round such that $\hat { y } _ { t } \ne y _ { t }$ . We will show $\mathrm { A L } _ { 1 } ( V _ { t + 1 } ) \leq \mathrm { A L } _ { 1 } ( V _ { t } ) - 1$ . By the prediction strategy and the fact that we are in the realizable setting, if $\hat { y } _ { t } \neq y _ { t }$ then it must be the case that $\hat { y } _ { t } = 1$ but $y _ { t } = 0$ . For the sake of contradiction, suppose that $\mathrm { A L } _ { 1 } ( V _ { t + 1 } ) = \mathrm { A L } _ { 1 } ( V _ { t } ) = d$ . Then, there exists an AL tree $\tau$ of width 1 and depth $d$ shattered by $V _ { t + 1 }$ . Consider a new AL tree $\tau ^ { \prime }$ of width 1 where the root node labeled is $x _ { t }$ and the left subtree of the root node is $\tau$ . Note that $\tau ^ { \prime }$ is a width 1 AL tree with depth $d + 1$ . Since $\hat { y } _ { t } = 1$ , there exists a hypothesis $h \in V _ { t }$ such that $h ( x _ { t } ) = 1$ . Moreover, for every hypothesis in $h \in V _ { t + 1 } \subset V _ { t }$ , we have that $h ( x _ { t } ) = 0$ . Since $\tau$ is shattered by $V _ { t + 1 } \subset V _ { t }$ and $\tau$ is the left subtree of the root node in $\tau ^ { \prime }$ , we have that $\tau ^ { \prime }$ is an AL tree of width 1 and depth $d + 1$ shattered by $V _ { t }$ . However, this contradicts our assumption that $\mathrm { A L } _ { 1 } ( V _ { t } ) = d$ . Thus, it must be the case $\mathrm { A L } _ { 1 } ( V _ { t + 1 } ) \leq \mathrm { A L } _ { 1 } ( V _ { t } ) - 1$ whenever the algorithm errs, and the algorithm can err at most $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ times before $\mathrm { A L } _ { 1 } ( V _ { t } ) = 0$ . ■

We extend the results of Theorem 11 to hypothesis classes where $\mathrm { L } ( \mathcal { H } ) = 1$ . Note that $\mathrm { A L } _ { 1 } ( { \mathcal { H } } )$ can be much larger than $\operatorname { L } ( \mathcal { H } )$ even when $\mathrm { L } ( \mathcal { H } ) = 1$ . For example, for the class of singletons $\mathcal { H } = \{ x \mapsto \mathbb { 1 } \{ x = a \} : a \in \mathbb { N } \}$ , we have that $\mathrm { L } ( \mathcal { H } ) = 1$ but $\mathrm { A L } _ { 1 } ( \mathcal { H } ) = \infty$ .

Theorem 12 (Deterministic realizable upper bound for $\mathrm { L } ( \mathcal { H } ) = 1$ ). For any $\mathcal { H } \subseteq \{ 0 , 1 \} ^ { \mathcal { X } }$ such that $\mathrm { L } ( \mathcal { H } ) = 1$ , there exists a deterministic learner which, under apple tasting feedback, makes at most $1 + 2 \sqrt { T }$ mistakes in the realizable setting.

Proof. We will show that Algorithm 4 makes at most $1 + 2 \sqrt { T }$ mistakes in the realizable setting under apple tasting feedback after tuning $r$ .

# Algorithm 4 Deterministic Realizable Algorithm For Apple Tasting

Input: $V _ { 1 } = \mathcal { H }$ and $r > 0$ 1 Initialize: $C ( h ) = 0$ for all $h \in \mathcal H$ 2 for $t = 1 , . . . , T$ do 3 Receive example $x _ { t }$ 4 For each $y \in \{ 0 , 1 \}$ , define $V _ { t } ^ { y } = \{ h \in V _ { t } \mid h ( x _ { t } ) = y \}$ . 5 if $V _ { t } ( x _ { t } ) = \{ y \}$ then 6 Predict $\hat { y } _ { t } = y$ 7 else if $\mathrm { L } ( V _ { t } ^ { 0 } ) = 0$ then 8 Predict $\hat { y } _ { t } = 1$ 9 Observe true label $y _ { t }$ 10 Update $V _ { t + 1 } = V _ { t } ^ { y _ { t } }$ 11 else if $\exists h \in V _ { t } ^ { 1 }$ such that $C ( h ) \geq r$ then 12 Predict $\hat { y } _ { t } = 1$ 13 Observe true label $y _ { t }$ 14 Update $V _ { t + 1 } = V _ { t } ^ { y _ { t } }$ 15 else 16 Predict $\hat { y } _ { t } = 0$ 17 for $h \in V _ { t } ^ { 1 }$ do 18 Update $C ( h ) + = 1$ 19 end 20 Set $V _ { t + 1 } = V _ { t }$ 21 end

Let $S = ( x _ { 1 } , h ^ { \star } ( x _ { t } ) ) , . . . , ( x _ { T } , h ^ { \star } ( x _ { T } ) )$ be the stream observed by the learner, where $h ^ { \star } \in { \mathcal { H } }$ is the optimal hypothesis. As in the proof of Lemma 6, consider splitting the stream into the following three parts. Let $S _ { 1 }$ denote those rounds where $\mathrm { L } ( V _ { t } ^ { 0 } ) = 0$ but $y _ { t } = 0$ . Let $S _ { 2 }$ denote the rounds where $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ , $\hat { y } _ { t } = 1$ , but $y _ { t } = 0$ . Finally, let $S _ { 3 }$ denote the rounds where $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ , $\hat { y } _ { t } = 0$ , but $y _ { t } = 1$ . The number of mistakes Algorithm 4 makes on the stream $S$ is at most $| S _ { 1 } | + | S _ { 2 } | + | S _ { 3 } |$ . We now upper bound each of these terms separately.

Starting with $S _ { 1 }$ , observe that if $\mathrm { L } ( V _ { t } ^ { 0 } ) = 0$ , then $| V _ { t } ^ { 0 } | \leq 1$ . Thus, if $y _ { t } = 0$ , Algorithm 4 correctly identifies the hypothesis labeling the data stream and does not make any further mistakes. Accordingly, we have that $| S _ { 1 } | \le 1$ .

Next, $| S _ { 2 } |$ is at most the number of times that Algorithm 4 predicts 1 when $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ . Note that if $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ then $| V _ { t } ^ { 1 } | \leq 1$ . Thus, by the end of the game, there can be at most |{t:L(V 0t )=1}|r hypothesis h ∈ H such that C(h) ≥ r. Since Algorithm 4 only predicts 1 when there exists a hypothesis in $V _ { t } ^ { 1 }$ with count at least $r$ , we have that |{t:L(V 0t )=1}| ≤ T .

Finally, we claim that $| S _ { 3 } | \le r$ . Suppose for the sake of contradiction that $| S _ { 3 } | \ge r + 1$ . Then, by definition, there exists $r + 1$ rounds where $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ , $\hat { y } _ { t } = 0$ but $y _ { t } = 1$ . However, if $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ and $y _ { t } = 1$ , then $V _ { t } ^ { 1 } = \{ h ^ { \star } \}$ . Therefore, on the $r + 1$ ’th round where $\mathrm { L } ( V _ { t } ^ { 0 } ) = 1$ , $\hat { y } _ { t } = 0$ , and $y _ { t } = 1$ , it must be the case $C ( h ^ { \star } ) \geq r$ . However, if this were true, then the Algorithm would have predicted $\hat { y } _ { t } = 1$ on the $r + 1$ ’th round, a contradiction. Thus, it must be the case that $| S _ { 3 } | \le r$ .

Putting it all together, Algorithm 4 makes at most $\textstyle 1 + { \frac { I ^ { \prime } } { r } } + r$ mistakes. Picking $r = \sqrt { T }$ , gives the mistake bound $1 + 2 \sqrt { T }$ , completing the proof. ■

We highlight that Theorem 12 is tight up to constants factors. Indeed, for the class $\mathcal { H }$ of singletons over N, we have that $\mathrm { W } ( \mathscr { H } ) = 2$ . Therefore, Theorem 2 implies the lower bound of T .

# B Proof of Lemma 1

To see (i), observe that given any shattered AL tree $\tau$ of depth $d$ and width $w _ { 2 } > w _ { 1 }$ , we can truncate paths with more than $w _ { 1 }$ ones to get a shattered AL tree $\tau ^ { \prime }$ of the same depth where now every path has at most $w _ { 1 }$ ones and the right most path has exactly $w _ { 1 }$ ones.

To see (ii), consider the case where $w \leq \mathrm { L } ( \mathscr { H } )$ . Then, by property (i), we have that $\mathrm { A L } _ { w } ( \mathcal { H } ) \geq \mathrm { A L } _ { \mathrm { L } ( \mathcal { H } ) } ( \mathcal { H } ) \geq \mathrm { L } ( \mathcal { H } ) \geq w$ . If $w > \mathrm { L } ( \mathcal { H } )$ , then $\mathrm { A L } _ { w } ( \mathscr { H } ) \geq \mathrm { L } ( \mathscr { H } )$ which follows from the fact that an AL tree $^ { \mathscr { I } }$ of width $w$ and depth $\mathrm { L } ( \mathcal { H } ) < w$ is a complete binary tree of depth $\operatorname { L } ( \mathcal { H } )$ .

To see (iii), fix $w \geq \operatorname { L } ( \mathcal { H } ) + 1$ . Then, by property (ii), we have that $\mathrm { A L } _ { w } ( \mathcal { H } ) \geq \mathrm { L } ( \mathcal { H } )$ . Thus, it suffices to show that $\mathrm { A L } _ { w } ( \mathcal { H } ) \leq \mathrm { L } ( \mathcal { H } )$ . Suppose for the sake of contradiction that $\mathrm { A L } _ { w } ( \mathcal { H } ) \geq \mathrm { L } ( \mathcal { H } ) + 1$ . Then, using property (i) and the fact that $w \geq \operatorname { L } ( \mathscr { H } ) + 1$ , we have that $\mathrm { A L } _ { \mathrm { L } ( \mathcal { H } ) + 1 } ( \mathcal { H } ) \geq \mathrm { A L } _ { w } ( \mathcal { H } ) \geq \mathrm { L } ( \mathcal { H } ) + 1$ . Thus, by definition of ALdim, there exists a Littlestone tree of depth $\mathrm { L } ( \mathcal { H } ) + 1$ shattered by $\mathcal { H }$ , a contradiction.

To see (iv), note that when $\mathrm { L } ( \mathcal { H } ) < \infty$ , we have that $\mathrm { A L } _ { \mathrm { L } ( \mathcal { H } ) + 1 } ( \mathcal { H } ) = \mathrm { L } ( \mathcal { H } )$ by property (iii). Thus, by definition of the Effective width, it must be the case that $\mathrm { W } ( \mathscr { H } ) \leq \mathrm { L } ( \mathscr { H } ) + 1$ .

To see (v), it suffices to prove that $\operatorname { L } ( { \mathcal { H } } ) = \infty \implies \operatorname { W } ( { \mathcal { H } } ) = \infty$ since (iv) shows that $\mathrm { L } ( \mathcal { H } ) < \infty \implies \mathrm { W } ( \mathcal { H } ) < \infty$ . This is true because if $\mathrm { L } ( \mathcal { H } ) = \infty$ , then for any width $w \in \mathbb { N }$ and depth $d \in \mathbb { N }$ , one can always prune a shattered Littlestone tree of depth $d$ to get a shattered AL tree of depth $d$ and width $w$ .

# C Proof of Lemma 6

Algorithm 5 Conversion of Full-Information Algorithm to Apple Tasting Algorithm

Input: Full-Information Algorithm $\mathcal { A }$ , false negative mistake bound $M _ { - }$ of $\mathcal { A }$ for $t = 1 , . . . , T$ do

2 Receive $x _ { t }$ and query $\mathcal { A }$ to get $\xi _ { t } = \mathcal { A } ( x _ { t } )$ .   
3 Draw $r \sim \mathrm { U n i f } ( [ 0 , 1 ] )$ and predict

$$
\begin{array} { r } { \hat { y } _ { t } = \left\{ \begin{array} { l l } { ~ 1 \quad } & { \mathrm { i f } ~ \xi _ { t } = 1 . } \\ { ~ 1 \quad } & { \mathrm { i f } ~ \xi _ { t } = 0 \mathrm { a n d } r \leq \sqrt { M _ { - } / T } . } \\ { ~ 0 \quad } & { \mathrm { o t h e r w i s e } . } \end{array} \right. } \end{array}
$$

4

If $\hat { y } _ { t } = 1$ , receive $y _ { t }$ and update $\mathcal { A }$ by passing $( x _ { t } , y _ { t } )$ .

5 end

If $T \leq M _ { - }$ , then the claimed expected mistake bound is $\geq T$ , which trivially holds for any algorithm. So, we only consider the case when $T > M _ { - }$ . Let $\mathcal { A }$ be a deterministic online learner, which makes at most $M _ { - }$ false negative mistakes and at most $M _ { + }$ false positive mistakes under full-information feedback. We now show that Algorithm 5, a randomized algorithm that uses $\mathcal { A }$ in a black-box fashion, has expected mistake bound at most $M _ { + } ~ +$ $2 \sqrt { T M _ { - } }$ in the realizable setting under apple-tasting feedback.

For each bitstring $b \in \{ 0 , 1 \} ^ { 3 }$ , define $S _ { b } = \{ t \in [ T ] \mid b _ { 1 } = \xi _ { t } , b _ { 2 } = \hat { y } _ { t }$ , and $b _ { 3 } = y _ { t } \}$ . Here, $b _ { 1 } , b _ { 2 } , b _ { 3 }$ are the first, second, and third bits of the bitstring $b$ . Using this notation, we can write the expected mistake bound of Algorithm 5 as

$$
\mathbb { E } [ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \{ \hat { y } _ { t } \neq y _ { t } \} ] = \mathbb { E } [  | S _ { 1 0 1 } | + | S _ { 0 0 1 } | + | S _ { 1 1 0 } | + | S _ { 0 1 0 } | ] .
$$

Since $\hat { y } _ { t } = 1$ whenever $\xi _ { t } = 1$ , we have $| S _ { 1 0 1 } | = 0$ . Note that $| S _ { 0 0 1 } | \le N$ , where $N$ is the number of failures before $M _ { - }$ successes in independent Bernoulli trials with probability $\sqrt { M _ { - } / T }$ of success. That is, $N$ quantifies the number of rounds before $\xi _ { t }$ is flipped $M _ { - }$ number of times from $0$ to $1$ in rounds when $y _ { t } = 1$ . Recalling that $N \sim$ Negative-Binomial $( M _ { - } , \sqrt { M _ { - } / T } )$ , we have

$$
\mathbb { E } [ | S _ { 0 0 1 } | ] \le \mathbb { E } [ N ] \le M _ { - } \left( \sqrt { \frac { T } { M _ { - } } } - 1 \right) \le \sqrt { M _ { - } T } - M _ { - } .
$$

Moreover, using the fact that $\mathcal { A }$ makes at most $M _ { + }$ false positive mistakes, we have $| S _ { 1 1 0 } | \leq$ $M _ { + }$ .

Finally, using the prediction rule in Algorithm 5, we have

$$
1 0 | \mathbf { \Psi } | \leq \mathbb { E } \left[ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \left\{ \xi _ { t } = 0 \ \mathrm { ~ a n d ~ } \ \hat { y } _ { t } = 1 \right\} \right] \leq \mathbb { E } \left[ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \left\{ r \leq \sqrt { \frac { M _ { - } } { T } } \right\} \right] \leq T \sqrt { \frac { M _ { - } } { T } } = \sqrt { M _ { - } }
$$

Putting everything together, we have

$$
\mathbb { E } \left[ \sum _ { t = 1 } ^ { T } { \mathbb { 1 } \{ { \hat { y } } _ { t } \neq y _ { t } \} } \right] \leq { \sqrt { M _ { - } T } } - M _ { - } + M _ { + } + { \sqrt { M _ { - } T } } \leq M _ { + } + 2 { \sqrt { M _ { - } T } } .
$$

This completes our proof.

# D Proof of Lemma 10

Observe that $\begin{array} { r } { \hat { \ell } _ { t } ( y ) \le \frac { 1 } { \eta } } \end{array}$ for $y \in \{ 0 , 1 \}$ since $p _ { t } ^ { 1 } \geq \eta$ . Let $\begin{array} { r } { \bar { \ell } _ { t } = \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) } \end{array}$ and define $\ell _ { t } ^ { \prime }$ such that $\ell _ { t } ^ { \prime } ( y ) = \hat { \ell } _ { t } ( y ) - \bar { \ell } _ { t }$ for all $y \in \{ 0 , 1 \}$ . Notice that executing EXP4.AT on the loss vectors $\hat { \ell } _ { 1 } , . . . , \hat { \ell } _ { T }$ is equivalent to executing EXP4.AT on the loss vectors $\ell _ { 1 } ^ { \prime } , . . . , \ell _ { T } ^ { \prime }$ . Indeed, since $\ell _ { t }$ is constant over the experts, the weights $q _ { t } ^ { i }$ remained unchanged regardless of whether $\ell _ { t } ^ { \prime }$ or $\widehat { \ell } _ { t }$ is used to update the experts. Moreover, we have that $\ell _ { t } ^ { \prime } ( y ) \geq - \frac { 1 } { \eta }$ .

We start by following the standard analysis of exponential weighting schemes. Let $w _ { 1 } ^ { i } = 1$ , $w _ { t + 1 } ^ { i } = w _ { t } ^ { i } \mathrm { e x p } ( - \eta \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) )$ , and $\begin{array} { r } { W _ { t } = \sum _ { i = 1 } ^ { N } w _ { t } ^ { i } } \end{array}$ . Then, $\begin{array} { r } { q _ { t } ^ { i } = \frac { w _ { t } ^ { i } } { W _ { t } } } \end{array}$ and we have

$$
\begin{array} { r l } { \displaystyle \frac { W _ { i + 1 } } { W _ { t } } = \sum _ { i = 1 } ^ { N } \frac { w _ { i } ^ { \prime } } { W _ { t } } } \\ { \displaystyle } & { = \sum _ { i = 1 } ^ { N } \frac { w _ { i } ^ { \prime } ( x ) ( \xi - y _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) } { W _ { t } } } \\ { \displaystyle } & { = \sum _ { i = 1 } ^ { N } a _ { i } ^ { \prime } \exp ( - \eta \ell _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) } \\ { \displaystyle } & { = \sum _ { i = 1 } ^ { N } a _ { i } ^ { \prime } \exp ( - \eta \ell _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) } \\ { \displaystyle } & { \le \sum _ { i = 1 } ^ { N } a _ { i } ^ { \prime } \big ( 1 - \eta ( \ell _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) + \eta ^ { 2 } ( \ell _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) ^ { 2 } \big ) } \\ { \displaystyle } & { = 1 - \eta \sum _ { i = 1 } ^ { N } a _ { i } ^ { \prime } \rho _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) + \eta ^ { 2 } \sum _ { i = 1 } ^ { N } a _ { i } ^ { \prime } ( \ell _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) ^ { 2 } . } \end{array}
$$

where the inequality follows from the fact that $\ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) \geq - \frac { 1 } { \eta }$ and $e ^ { x } \leq 1 + x + x ^ { 2 }$ for all $x \leq 1$ . Taking logarithms, summing over $t$ , and using the fact that $\ln ( 1 - x ) \leq - x$ for all $x \ge 0$ we get

$$
\ln \frac { W _ { T + 1 } } { W _ { 1 } } \leq - \eta \sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) + \eta ^ { 2 } \sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } ( \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) ) ^ { 2 } .
$$

Also, for any expert $j \in \lfloor N \rfloor$ , we have

$$
\ln \frac { W _ { T + 1 } } { W _ { 1 } } \ge \ln \frac { w _ { T + 1 } ^ { j } } { W _ { 1 } } = - \eta \sum _ { t = 1 } ^ { T } \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { j } ) ) - \ln N .
$$

Combining this with the upper bound on $\ln { \frac { W _ { T + 1 } } { W _ { 1 } } }$ , rearranging, and dividing by $\eta$ , we get

$$
\sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) \leq \sum _ { t = 1 } ^ { T } \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { j } ) + \frac { \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } ( \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) ) ^ { 2 } .
$$

Using the definition of $\ell _ { t } ^ { \prime }$ , we further have that

$$
\sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { i } ) \leq \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) + \frac { \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } ( \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { i } ) ) ^ { 2 } .
$$

Next, observe that

$$
\sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { i } ) = \left( \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \mathcal { E } _ { t } ^ { i } \right) \hat { \ell } _ { t } ( 1 ) + \left( 1 - \sum _ { i = 1 } ^ { N } q _ { t } ^ { i } \mathcal { E } _ { t } ^ { i } \right) \hat { \ell } _ { t } ( 0 ) = \frac { 1 } { 1 - \eta } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \frac { \eta } { 1 - \eta } \hat { \ell } _ { t } ( x _ { t } ) \sum _ { i = 1 , 2 , 3 } \hat { \ell } _ { t } ( x _ { t } ) \sum _ { i = 1 , 4 , 4 , 4 } \hat { \ell } _ { t } ( y ) \ell _ { t } ( x _ { t } ) .
$$

Moreover,

$$
\begin{array} { r l } { \displaystyle \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ( \xi _ { i } ^ { \prime } ) ) ^ { 2 } = \displaystyle \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { \prime } \left( \sum _ { s \in \{ 0 , 1 \} } 1 \{ y = \xi _ { i } ^ { \prime } \} \xi _ { i } ^ { \prime } ( y ) \right) ^ { 2 } } & { } \\ & { = \displaystyle \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { \prime } \left( \sum _ { w < \{ 1 , 1 \} } 1 \{ y = \xi _ { i } ^ { \prime } \} \xi _ { i } ^ { \prime } ( y ) ^ { 2 } \right) } \\ & { = \displaystyle \sum _ { w \in \{ 0 , 1 \} } \left( \sum _ { i = 1 } ^ { N } \xi _ { i } ^ { \prime } ( y = \xi _ { i } ^ { \prime } ) \right) \bar { \varepsilon } _ { i } ^ { \prime } ( y ) ^ { 2 } } \\ & { = \left( \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { \prime } \xi _ { i } ^ { \prime } \right) \bar { \varepsilon } _ { i } ^ { \prime } ( 1 ) ^ { 2 } + \left( 1 - \sum _ { i = 1 } ^ { N } \phi _ { i } ^ { \prime } \xi _ { i } ^ { \prime } \right) \bar { \varepsilon } _ { i } ^ { \prime } ( y ) ^ { 2 } } \\ & { \leq \frac { 1 } { 1 - \eta } \displaystyle \sum _ { y \in \{ 0 , 1 \} } p _ { i } ^ { \prime } \xi _ { i } ^ { \prime } ( y ) ^ { 2 } . } \end{array}
$$

Therefore, for any fixed expert $j$ ,

$$
\frac { 1 } { - \eta } \sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \frac { \eta } { ( 1 - \eta ) } \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) \leq \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) + \frac { \ln N } { \eta } + \frac { \eta } { 1 - \eta } \sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \ell _ { t } ^ { t } ( y ) \leq \frac { \eta } { \eta } ,
$$

Multiplying by $1 - \eta$ and rearranging, we have

$$
\sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - ( 1 - \eta ) \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) \leq \frac { ( 1 - \eta ) \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \ell _ { t } ^ { \prime } ( \mathcal { E } _ { t } ^ { j } )
$$

which further implies the guarantee:

$$
\begin{array} { c } { \displaystyle \sum _ { t = 1 } ^ { T } \displaystyle \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \displaystyle \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) \leq \frac { \ln N } { \eta } + \eta \displaystyle \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \displaystyle \sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \ell _ { t } ^ { \prime } ( y ) ^ { 2 } } \\ { = \displaystyle \frac { \ln N } { \eta } + \eta \displaystyle \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \displaystyle \sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } ( \hat { \ell } _ { t } ( y ) - \bar { \ell } _ { t } ) ^ { 2 } . } \end{array}
$$

Next, note that

$$
\begin{array} { r l } & { \displaystyle \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } ( \hat { \ell } _ { t } ( y ) - \bar { \ell } _ { t } ) ^ { 2 } = \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) ^ { 2 } - \left( \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) \right) ^ { \prime } } \\ & { \qquad \le \displaystyle \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) ^ { 2 } - \sum _ { y \in \{ 0 , 1 \} } ( p _ { t } ^ { y } ) ^ { 2 } \hat { \ell } _ { t } ( y ) ^ { 2 } } \\ & { \qquad = \displaystyle \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } ( 1 - p _ { t } ^ { y } ) \hat { \ell } _ { t } ( y ) ^ { 2 } } \\ & { \qquad \le p _ { t } ^ { 1 } ( 1 - p _ { t } ^ { 1 } ) \hat { \ell } _ { t } ( 0 ) ^ { 2 } + p _ { t } ^ { 1 } \hat { \ell } _ { t } ( 1 ) ^ { 2 } , } \end{array}
$$

where the first inequality is true because of the nonnegativity of the losses $\widehat { \ell } _ { t }$ and the last inequality is true because $0 \leq p _ { t } ^ { 1 } \leq 1$ . Putting things together, we have that

$$
\sum _ { = 1 } ^ { r } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) \leq \frac { \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 1 } ( 1 - p _ { t } ^ { 1 } ) \hat { \ell } _ { t } ( 0 ) ^ { 2 } + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 1 } \hat { \ell } _ { t } ( 1 - p _ { t } ^ { 1 } ) \hat { \ell } _ { t } ( 1 - p _ { t } ^ { 1 } ) .
$$

Since expert $j \in \lfloor N \rfloor$ was arbitrary, this completes the proof.

# E Proof of Theorem 9

From Lemma 10, we have that for an fixed expert $j \in \lfloor N \rfloor$

$$
\sum _ { t = 1 } ^ { T } \sum _ { y \in \{ 0 , 1 \} } p _ { t } ^ { y } \hat { \ell } _ { t } ( y ) - \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( \mathcal { E } _ { t } ^ { j } ) \leq \frac { \ln { N } } { \eta } + \eta \sum _ { t = 1 } ^ { T } \hat { \ell } _ { t } ( 1 ) + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 0 } p _ { t } ^ { 1 } \hat { \ell } _ { t } ( 0 ) ^ { 2 } + \eta \sum _ { t = 1 } ^ { T } p _ { t } ^ { 1 } \hat { \ell } _ { t } ( 1 ) ^ { 2 }
$$

Taking expectations on both sides and using the fact that $\mathbb { E } _ { t } \left[ \hat { \ell } _ { t } ( y ) \right] ~ = ~ \mathbb { 1 } \left\{ y ~ \neq ~ y _ { t } \right\}$ , $\begin{array} { r } { \mathbb { E } _ { t } \left[ \hat { \ell } _ { t } ( y ) ^ { 2 } \right] = \frac { \mathbb { 1 } \{ y \neq y _ { t } \} } { p _ { t } ^ { 1 } } } \end{array}$ gives

$$
\begin{array} { r l r } {  { \beth } \Im \{ \hat { y } _ { t } \neq y _ { t } \} \Bigg ] - \sum _ { t = 1 } ^ { T } \Im \{ \mathcal { E } _ { t } ^ { j } \neq y _ { t } \} \leq \frac { \ln N } { \eta } + \eta \sum _ { t = 1 } ^ { T } \Im \{ 1 \neq y _ { t } \} + \eta \sum _ { t = 1 } ^ { T } \mathbb { E } [ p _ { t } ^ { 0 } p _ { t } ^ { 1 } \frac { \mathbb { 1 } \{ 0 \neq y _ { t } \} } { p _ { t } ^ { 1 } } +  } & { } \\ & { } & { \qquad \leq  \frac { \ln N } { \eta } + 2 \eta T . } \end{array}
$$

Substituting η = q $\begin{array} { r } { \eta = \sqrt { \frac { \ln N } { 2 T } } } \end{array}$ ln N2T , we have

$$
\mathbb { E } \left[ \sum _ { t = 1 } ^ { T } \mathbb { 1 } \{ \hat { y } _ { t } \neq y _ { t } \} \right] - \sum _ { t = 1 } ^ { T } \mathbb { 1 } \{ \mathcal { E } _ { t } ^ { j } \neq y _ { t } \} \leq 2 \sqrt { 2 T \ln N } \leq 3 \sqrt { T \ln N } ,
$$

which completes the proof.

# F Proof of Theorem 8

Let $( x _ { 1 } , y _ { 1 } ) , . . . , ( x _ { T } , y _ { T } )$ denote the stream of labeled instances to be observed by the agnostic learner and let $h ^ { \star } = \arg \operatorname* { m i n } _ { h \in \mathcal { H } } \sum _ { t = 1 } ^ { T } \mathbb { 1 } \{ h ( x _ { t } ) \neq y _ { t } \}$ be the optimal hypothesis in hindsight. Given the time horizon $T$ , let $L _ { T } = \{ L \subset [ T ] : | L | \leq \mathrm { L } ( \mathcal { H } ) \}$ denote the set of all possible subsets of $\lfloor T \rfloor$ of size of $\operatorname { L } ( \mathcal { H } )$ . For every $L \in L _ { T }$ , define an expert $\mathcal { E } _ { L }$ , whose prediction on time point $t \in [ T ]$ on instance $x _ { t }$ is defined by

$$
\mathcal { E } _ { L } ( x _ { t } ) = \left\{ \begin{array} { l l } { \mathrm { S O A } \left( x _ { t } | \{ ( x _ { i } , \mathcal { E } _ { L } ( x _ { i } ) ) \} _ { i = 1 } ^ { t - 1 } \right) , } & { \mathrm { i f ~ } t \notin L } \\ { \neg \mathrm { S O A } \left( x _ { t } | \{ ( x _ { i } , \mathcal { E } _ { L } ( x _ { i } ) ) \} _ { i = 1 } ^ { t - 1 } \right) , } & { \mathrm { o t h e r w i s e } } \end{array} \right.
$$

where SOA $\left( \boldsymbol { x } _ { t } | \{ ( \boldsymbol { x } _ { i } , \mathcal { E } _ { L } ( \boldsymbol { x } _ { i } ) ) \} _ { i = 1 } ^ { t - 1 } \right)$ denotes the prediction of the SOA on the instance $x _ { t }$ after running and updating on the labeled stream $\{ ( x _ { i } , \mathcal { E } _ { L } ( x _ { i } ) ) \} _ { i = 1 } ^ { t - 1 }$ . Let $E = \{ \mathcal { E } _ { L } : L \in L _ { T } \}$ denote the set of all Experts parameterized by subsets $L \in L _ { T }$ . Observe that $| E | \leq T ^ { \mathrm { L } ( \mathcal { H } ) }$ .

We claim that there exists an expert $\mathcal { E } _ { L ^ { \star } } \in E$ such that for all $t \in [ T ]$ , we have that $\mathcal { E } _ { L ^ { \star } } ( x _ { t } ) = h ^ { \star } ( x _ { t } )$ . To see this, consider the hypothetical stream of instances labeled by the optimal hypothesis $S ^ { \star } = \{ ( x _ { t } , h ^ { \star } ( x _ { t } ) ) \} _ { t = 1 } ^ { T }$ . Let $L ^ { \star } = \{ t _ { 1 } , t _ { 2 } , \ldots \}$ be the indices on which the SOA would have made mistakes had it run and updated on $S ^ { * }$ . By the guarantee of SOA, we know that $| L ^ { \star } | \leq \mathrm { L } ( \mathcal { H } )$ . By construction of $E$ , there exists an expert $\mathcal { E } _ { L ^ { \star } }$ parameterized by $L ^ { \star }$ . We claim that for all $t ~ \in ~ [ T ]$ , we have that ${ { \mathcal E } _ { L ^ { \star } } ( x _ { t } ) = h ^ { \star } ( x _ { t } ) }$ . This follows by strong induction on $t \in [ T ]$ . For the base case $t = 1$ , there are two subcases to consider. If $1 \in L ^ { \star }$ , then we have that $\mathcal { E } _ { L ^ { \star } } ( x _ { 1 } ) = \neg \mathrm { S O A } ( x _ { 1 } | \{ \} ) = h ^ { \star } ( x _ { 1 } )$ , by definition of $L ^ { \star }$ . If $1 \notin L ^ { \star }$ , then $\mathcal { E } _ { L ^ { \star } } ( x _ { 1 } ) = \mathrm { S O A } \left( x _ { 1 } | \{ \} \right) = h ^ { \star } ( x _ { 1 } )$ also by definition of $L ^ { \star }$ . Now for the induction step, suppose that ${ \mathcal { E } } _ { L ^ { \star } } ( x _ { i } ) = h ^ { \star } ( x _ { i } )$ for all $i \leq t$ . Then, if $t + 1 \in L ^ { \star }$ , we have that $\mathcal { E } _ { L ^ { \star } } ( x _ { t + 1 } ) =$ ¬SOA $\begin{array} { r } { x _ { t + 1 } | \{ ( x _ { i } , \mathcal { E } _ { L ^ { \star } } ( x _ { i } ) ) \} _ { i = 1 } ^ { t } ) = \neg \mathrm { S O A } \left( x _ { t + 1 } | \{ ( x _ { i } , h ^ { \star } ( x _ { i } ) ) \} _ { i = 1 } ^ { t } \right) = h ^ { \star } ( x _ { t + 1 } ) } \end{array}$ . If $t + 1 \not \in L ^ { \star }$ , then EL⋆ (xt+1) = SOA  xt+1|{(xi, EL⋆ (xi))}ti=1 = SOA  xt+1|{(xi, h⋆(xi))}ti=1 = h⋆(xt+1). The final equality in both cases are due to the definition of $L ^ { \star }$ .

Now, consider the agnostic online learner $\mathcal { A }$ that runs EXP4.AT using $E$ . By Theorem 9, we have that

$$
\begin{array} { r } { \mathbb { E } \left[ \displaystyle \sum _ { t = 1 } ^ { T } { \mathbb { 1 } \{ { \cal A } ( x _ { t } ) \neq y _ { t } \} } \right] \leq \displaystyle \operatorname* { i n f } _ { \varepsilon \in { \cal E } } \sum _ { t = 1 } ^ { T } { \mathbb { 1 } \{ { \mathcal E } ( x _ { t } ) \neq y _ { t } \} } + 3 \sqrt { T \ln | E | } } \\ { \leq \displaystyle \sum _ { t = 1 } ^ { T } { \mathbb { 1 } \{ { \mathcal E } _ { L ^ { \star } } ( x _ { t } ) \neq y _ { t } \} } + 3 \sqrt { { \mathrm { L } ( \mathcal H ) } T \ln T } } \\ { = \displaystyle \sum _ { t = 1 } ^ { T } { \mathbb { 1 } \{ h ^ { \star } ( x _ { t } ) \neq y _ { t } \} } + 3 \sqrt { { \mathrm { L } ( \mathcal H ) } T \ln T } . } \end{array}
$$

Thus, $\mathcal { A }$ achieves the stated upper bound on expected regret under apple tasting feedback, which completes the proof.

# G Effective width of the $k$ -wise generalization of ${ \mathcal { H } } _ { \mathrm { s i n g } }$

In this section, we compute the Effective width of the $k$ -wise generalization of the class of singletons ${ \mathcal { H } } _ { \mathrm { s i n g } }$ .

Proposition 13. Let $\chi \ = \ \mathbb { N }$ and ${ \mathcal { H } } _ { k } \ = \ \{ x \ \mapsto \ \mathbb { 1 } \{ x \ \in \ A \} \ : \ A \ \subset \ \mathbb { N } , | A | \ \leq \ k \}$ . Then, $\mathrm { W } ( \mathscr { H } ) = k + 1$ and $\mathrm { A L } _ { \mathrm { W } ( \mathscr { H } ) } = 0$ .

Proof. Consider an Apple Littlestone tree ${ \mathcal { T } } ( w , d )$ of width $w = k$ and depth $d \geq w$ such that all the internal nodes on level $i \in [ d ]$ are labeled by the instance $i \in \mathbb N$ . It is not too hard to see that $\mathcal { H } _ { k }$ shatters ${ \mathcal { T } } ( w , d )$ . Since $d \geq w$ was chosen arbitrarily, this is true for all $d \in \mathbb { N }$ and thus $\mathrm { A L } _ { k } ( \mathcal { H } _ { k } ) = \infty$ . On the other hand, consider an Apple Littlestone tree $\tau ^ { \prime } ( w ^ { \prime } , d )$ o f width $w ^ { \prime } = k + 1$ and depth $d \in \mathbb { N }$ . Note that in order to shatter $\tau ^ { \prime }$ , there must exist a hypothesis that outputs at least $k + 1$ ones across $k + 1$ distinct instances in $\mathcal { X }$ . However, by definition, every hypothesis $h \in \mathcal H$ outputs 1 on at most $k$ distinct instances. Thus, $\tau ^ { \prime }$ cannot be shattered by $\mathcal { H } _ { k + 1 }$ . Since this is true for all such $d \in \mathbb { N }$ , we have that $\mathrm { A L } _ { k + 1 } ( \mathcal { H } _ { k } ) = 0$ . This completes the proof as it must be the case that $\mathrm { W } ( \mathscr { H } ) = k + 1$ . ■