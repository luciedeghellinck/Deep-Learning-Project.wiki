# Introduction

Causal inference is the process of determining the outcome caused by an event. Conditional Average Treatment Effect (CATE) is a measure of the extent to which a specific event affects the outcome of a situation. For example, this can be used to observe whether a specific medical treatment is useful: the effectiveness of the treatment can be obtained by comparing the health status of people who have/haven't received the treatment. This is especially useful if the characteristics of the person are known in order to calculate the effect of the treatment conditioned on the individual. That would entail that given the patient, the doctor can predict the outcome for those specific features.

On the surface, this seems like an easy problem to solve until it is realised that the same person can't both receive and not receive the treatment. That means that given a specific person, it is not possible to observe a causal effect directly and obtain a label. As a consequence, labels and predicted outcomes cannot be compared to train prediction models. To solve this, algorithms can be designed to compare the outcomes of a large number of people with different characteristics. 


# Theory

The dataset contains three elements per data point: 
* Feature vector $X$: This is a vector containing the values of each characteristic, i.e.: someone's age, gender, height, etc
* Treatment $T$: This is a binary treatment assignment where $T=1$ means there is a treatment and $T=0$ means there is none.
* Outcome $Y$: This is a value that represents the extent to which there is an effect. The outcome associated with a treatment is indicated as $Y(1)$ and the outcome associated with a lack of treatment is indicated as $Y(0)$.

Since the CATE represents the extent to which a treatment affects the outcome, it is indicated by the difference between $Y(1)$ and $Y(0)$. Indeed, this suggests that a treatment is effective if there is a large difference in outcome when the patient is treated and not treated. Since the CATE is conditional on the feature vector, this is more precisely defined as: 

$$\tau(x) = \mathbb{E}\big[ Y(1) - Y(0) | X=x \big]$$

As explained before, this ground-truth CATE $\tau$ is never directly visible since there will never be two persons wcharacteristicsaractersitics. This means the outcomes with and without treatment $Y(1)$ and $Y(0)$ can never be observed for the same feature vector $X$.

## CATE Predictors $\hat{\tau}$ and the true performance metric $\mathcal{R}_{true}$

Many studies have tried to find predictors $\hat{\tau}$ that approach the ground-truth CATE $\tau$. This resemblance is given by the true performance metric $\mathcal{R}_{true}$ defined as the MSE between them. The lower $\mathcal{R}_{true}$ is, the better $\hat{\tau}$ approximates $\tau$.

$$\mathcal{R}_{true}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tau(X) - \hat{\tau}(X))^2 \Big]$$

## Performance estimator $\hat{\mathcal{R}}$

The same problem arises to evaluate $\mathcal{R}_{true}$ in the sense that $\tau$ is still not observable for $X$. The paper here introduces its main idea: the value of $\mathcal{R}_{true}(\hat{\tau})$ doesn't matter! What matters is important is how well different predictors $\hat{\tau}$ compare with one another. Instead, it proposes a performance estimator $\hat{\mathcal{R}}(\hat{\tau})$ that maintains the relative performance between the predictors $\hat{\tau}$. 

More precisely, given two predictors $\hat{\tau}$ and $\hat{\tau}'$, their relative performance should be predicted the same way by both the true performance metric $\mathcal{R}_{true}$ and its estimator $\hat{\mathcal{R}}$. 

$$\mathcal{R}_{true}(\hat{\tau}) \leq \mathcal{R}_{true}(\hat{\tau}') \Rightarrow \hat{\mathcal{R}}(\hat{\tau}) \leq \hat{\mathcal{R}}(\hat{\tau}')$$

## Plug-in $\tilde{\tau}$

The paper decides to define the performance estimator $\hat{\mathcal{R}}$ as the resemblance between the predictor $\hat{\tau}$ and a plug-in $\tilde{\tau}$. This is the same definition as the true performance metric $\mathcal{R}_{true}$ apart from the fact the ground-truth $\tau$ is replaced by a plug-in $\tilde{\tau}$.

$$\hat{\mathcal{R}}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tilde{\tau}(X) - \hat{\tau}(X))^2 \Big]$$

It is now possible to clearly state the aim of the paper: 
* A dataset $\lbrace X_i, Y_i, Y_i \rbrace^n$ is available to calculate the CATE $\tau(X)$ per feature vector $X$ for a specific treatment $T$.
* The predictor $\hat{\tau}_{best}$ matching the unobservable ground-truth $\tau$ the best must be selected from a set $\mathcal{M}$. 
* The metric to be minimised is $R_{true}$ that describes the difference between $\hat{\tau}_{best}$ and $\tau$.
* It is impossible to obtain $R_{true}$ since $\tau$ is not observable, so a new metric $\hat{\mathcal{R}}$ is defined in such a way that good predictors $\hat{\tau}$ should perform as well on $\hat{\mathcal{R}}$ as on $\mathcal{R}_{true}$. 
* In $\hat{\mathcal{R}}$, the predictors $\hat{\tau}$ must be compared to a plug-in $\tilde{\tau}$. This $\tilde{\tau}$ must be found in a way that maintains the ranking of predictors $\hat{\tau}$.
* 

## Propensity score

A final term that needs to be defined is the probability that a person with a certain feature vector $X$ is treated. This is called propensity and is defined as: 

$$e(x) = \mathbb{P}(T = 1 | X=x)$$

## Methods

Different plug-in $\tilde{\tau}$ are already available from previous research such as IPW validation, plug-in validation and $\tau$-risk. This paper implements a new method called Counterfactual Cross-Validation that aims to improve on the previous methods.

### IPW Validation 

The plug-in IPW $\hat{\tau}$ is defined as the outcome weighted by its probability of happening. 

$$\hat{\tau}_{IPW}(X_i, T_i, Y_i) = \frac{T_i}{e(X_i)} Y_i - \frac{1-T_i}{1 - e(X_i)} Y_i = \begin{cases} \frac{-Y_i}{\mathbb{P} (T = 0 | X = x)} & T_i = 0 \\
\frac{Y_i}{\mathbb{P}(T = 1 | X = x)} & T_i = 1 \end{cases} $$

This causes the performance estimator to be defined as: 

$$\hat{\mathcal{R}}_{IPW}(\hat{\tau}) = \frac{1}{n} \sum_{i=1}^n \big(\tilde{\tau}_{IPW}(X_i, T_i, Y_i) - \hat{\tau}(X_i) \big)^2$$


### Plug-in Validation 

Counterfactual regression (CFR) is used to estimate $\tilde{\tau}_i^{(1)}$ and $\tilde{\tau}_i^{(0)}$ for the potential outcomes. This causes the performance estimator to be defined as: 

$$\hat{\mathcal{R}}_{Plug-in}(\hat{\tau}) = \frac{1}{n} \sum_{i=1}^n \big((\tilde{\tau}_i^{(1)} - \tilde{\tau}_i^{(0)})- \hat{\tau}(X_i) \big)^2$$

### $\tau$-risk

If $m$ is described as the observed outcome $\mathbb{E}[Y|X]$ which can be learned through a gradient boosting regressor (GBR), the $\tau$-risk performance estimator is defined as: 

$$\hat{\mathcal{R}}_{Plug-in}(\hat{\tau}) = \frac{1}{n} \sum_{i=1}^n \big((Y_i - m(X_i) - (T_i - e(X_i))\hat{\tau}(X_i) \big)^2$$

### Counterfactual Cross-Validation (CFCV)

CFCV defines its plug-in $\tilde{\tau}$ and its performance estimator as: 

$$\tilde{\tau}(X, T, Y; f_t) = \frac{T - e(X)}{e(X) (1 - e(X))} (Y - f_t(X)) + f_1(X) - f_0(X)$$

$$\hat{\mathcal{R}}(\hat{\tau}) = \frac{1}{n} \sum_{i=1}^n \big(\tilde{\tau}(X_i, T_i, Y_i) - \hat{\tau}(X_i) \big)^2$$

The regression function $f_t$ is obtained by a feed-forward neural network. A better understanding can be obtained from the following image. The feature vector $X$ is fed into the first part of the network to transform it into a representation space $\Phi$ that is independent of $T$. Then, the value of the treatment $T$ decides whether the data point is used to train the top or bottom network. The output functions $f_0$ and $f_1$ obtained are the ones used in the above definition of $\tilde{\tau}$.
![FFN](https://user-images.githubusercontent.com/122616734/232046295-2cb9c8b1-540f-47f6-8182-5d528bc91993.png)


## Evaluation metrics

Now that four plug-in $\tilde{\tau}$ have been described, there needs to be a way to compare the different methods to observe which one chooses the CATE predictor $\hat{\tau} \in \mathcal{M}$ that fits the ground-truth $\tau$ the best. The metrics used are rank correlation, regret and normalised root mean square. 

### Rank correlation

Once each candidate predictor $\hat{\tau}$ has been ranked according to the performance estimator $\hat{\mathcal{R}}$ and the true performance metric $\mathcal{R}_{true}$, both rankings can be compared. The closer the performance estimator ranking is to the true performance ranking, the better the plug-in $\tilde{\tau}$. The higher this value, the best.

### Regret

Regret is the difference between the true performance $\mathcal{R}_{true}$ of the selected model $\hat{\tau}_{selected}$ and that of the best possible candidate in $\mathcal{M}$ $\hat{\tau}_{best}$. The lower this value, the best.

$$Regret = \frac{\mathcal{R}_{true}(\hat{\tau}_{selected}) - \mathcal{R}_{true}(\hat{\tau}_{best})}{\mathcal{R}_{true}(\hat{\tau}_{best})}$$

### Normalised root mean square (NRMSE)

NRMSE is used as a measure that facilitates the comparison between methods.

$$NRMSE = \sqrt{\frac{\frac{1}{n} \sum_{i=1}^n \big(\tau(X_i) - \hat{\tau}(X_i) \big)^2}{\mathbb{V}(\tau(X))}}$$

# Model

## Dataset

The dataset used is the Infant Health Development Program (IHDP) which contains a randomised study of the impact of educational and follow-up interventions on the cognitive development of children. It contains $747$ children with feature vectors of $25$ characteristics.

## Set of candidate predictors $\mathcal{M}$

The candidate predictors $\hat{\tau}$ are formed by taking one of the following machine learning algorithms and one of the following meta-learners. This makes a total of 25 $\hat{\tau}$ that can be chosen.

Machine Learning Algorithms: 
* Decision tree
* Random forest
* Gradient boosting tree
* Ridge regressor
* Support vector regressor

Meta-learners: 
* S-Learner
* X-Learner
* T-Learner
* Domain adaptation learner
* Doubly robust learner

# Reproduction

## Why Reproduction
The value of a reproduction is often strongly understated, as reproducing a paper does not necessarily provide new knowledge to the community. However, reproductions are vital in a quickly expanding field in order to create a durable ecosystem. Having a successful reproduction of a paper verifies not only the method that is used to gain a result but also verifies that the way it is communicated in a paper is good enough to be used in the long term. In case of an unsuccessful reproduction new questions arise for the scientific community to answer, either about the quality of the paper or the method described, depending on the cause of the unsuccessful reproduction. Verification of these methods is also important for creating a good ecosystem for proper research where researchers are held accountable for poorly written papers or cherry-picked results. Reproduction in that sense legitimizes the (research done in) the field.
 
## Approach
Reproducing this paper required a structured and organized approach, especially because the paper itself took quite some time to fully grasp. We began by creating a sprint plan for several weeks, which was evaluated and discussed every week to ensure that the work was progressing as intended, and amended when necessary. Once the sprint plan was in place, we developed a clear architecture design to group important parts of the code. This helped to ensure that we could find and solve bugs encountered.

When it came to selecting frameworks, we used frameworks such as torch, econML, and ScikitLearn. Torch was particularly useful for building and training the counterfactual cross-validation network, while econML and ScikitLearn provided a range of regression models that were used to validate the results of the paper.

## Issues
Reproducing the research paper we encountered a few issues that impacted our results. One issue we encountered was the inadequate amount of data to properly train the counterfactual cross-validation Network. The paper used 100 iterations from the Infant Health Development Program (IHDP) (Hill, 2011) as data, which was found to be insufficient in testing. To overcome this, we merged 1000 iterations and preprocessed them to create a dataset that was sufficient for training the Neural Network.

Another issue we encountered was that EconML did not converge when doing propensity regression in its models, leading to high values of NRMSE in the results. Deciding between various flawed models still verifies the selection method, but it might explain why the observed NRMSE is so much higher in the reproduction than in the original paper.

In the paper, the Mahalanobis distance was used to compute the distance between the distribution of people that were treated and untreated (Mahalanobis, 1936). However, we could not compute this distance directly and instead estimated it using the Sinkhorn Distance (Cuturi, 2013). By doing so, we ensured that the distance computation was accurate enough to produce reliable results.

Lastly, we modified the learning rate used for training the Neural Network used in Counterfactual Cross-Validation as it did not converge with the learning rate given in the paper. By lowering the learning rate by a factor of 10, we were able to optimize the learning process and ensure that the Neural Network was working effectively.

Code:
We implemented the Counter Factual Cross-Validation and other model selection methods using a 3. step approach
- 1. Train the CFCV Network and 25 candidate models
- 2. Select the best model using our selection methods: CFCV, IPW, Tau-Risk and Plug-in.
- 3. Generate performance metrics for each of the selected methods: Rank-correlation, Regret and NRMSE.

Since generating the 25 candidate models and training the CFCV network was non-trivial, we implemented the generation of these models in factory classes. The selection methods were given an appropriate interface to rank the list of candidate models and select the best model. Since some of the metrics also do model selection (For regret the best model for a dataset needs to be determined), the measurement interface also implements the model selection interface.

Because this project became relatively complex quite quickly we also implemented unit tests present in the tests folder on the repository, they verify basic expected behaviours of sub-functions of our system.

# Reproduced results
In order to ensure adequate training, a larger IHDP dataset with 1000 realizations was utilized in the present study. The mean, standard deviation, and worst-case performance metrics of the three models were then evaluated, and the results are presented below. Consistent with the findings reported in the original paper, the CF-CV method demonstrated superior performance among the four methods evaluated. Specifically, CF-CV outperformed the other three methods in terms of rank correlation. Although CF-CV produced similar results to the plug-in validation method, it still outperformed the other two methods. Furthermore, CF-CV exhibited the best worst-case performance and the lowest standard deviation, indicating its ability to select a well-performed CATE model stably.

The results as produced by our reproduction:
<img width="689" alt="Table1" src="https://user-images.githubusercontent.com/117487361/232235293-27d67968-4f9c-4722-a9a2-65aade1b8565.png">


The results generated by the original paper below:
![image](https://user-images.githubusercontent.com/45289782/234554157-2282a159-9936-4c3a-9f2a-57c7d28f77f9.png)

However, different from the original paper, the plug-in validation method and CF-CV produced very similar regret and NRMSE result. This discrepancy may be attributed to differences in the counterfactual regression model used in the plug-in validation method, or potentially due to the relatively small size of the dataset used for training the CF-CV model. Further investigation is desired to determine the exact reason for this discrepancy.
# Conclusion
In conclusion, we were able to reproduce the CF-CV method and obtain similar results to those reported in the original paper. However, given the potential impact of dataset size on the model's performance, future research may benefit from re-implementing the CF-CV method using a larger dataset.

# References
    Saito, Y., & Yasui, S. (2020). Counterfactual Cross-Validation: Stable Model Selection Procedure for Causal Inference Models. ArXiv [Stat.ML]. Retrieved from http://arxiv.org/abs/1909.05299
    Mahalanobis, P. C. (1936). On the generalized distance in statistics. Proceedings of the National Institute of Sciences of India, 2(1), 49-55.
    Cuturi, M. (2013). Sinkhorn distances: Lightspeed computation of optimal transportation distances. Advances in Neural Information Processing Systems, 26, 2292-2300.
    Hill, J. L. (2011). Bayesian nonparametric modeling for causal inference. Journal of Computational and Graphical Statistics, 20(1), 217-240.
