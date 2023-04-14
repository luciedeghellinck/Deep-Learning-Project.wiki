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

As explained before, this ground-truth CATE $\tau$ is never directly visible since there will never be two persons with the same charactersitics. This means the outcomes with and without treatment $Y(1)$ and $Y(0)$ can never be observed for the same feature vector $X$.

## CATE Predictors $\hat{\tau}$ and the true performance metric $\mathcal{R}_{true}$

Many studies have tried to find predictors $\hat{\tau}$ that approach the ground-truth CATE $\tau$. This resemblance is given by the true performance metric $\mathcal{R}_{true}$ defined as the MSE between them. The lower $\mathcal{R}_{true}$ is, the better $\hat{\tau}$ approximates $\tau$.

$$\mathcal{R}_{true}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tau(X) - \hat{\tau}(X))^2 \Big]$$

## Performance estimator $\hat{\mathcal{R}}$

The same problem arises to evaluate $\mathcal{R}_{true}$ in the sense that $\tau$ is still not observable for $X$. The paper here introduces its main idea: the value of $\mathcal{R}_{true}(\hat{\tau})$ doesn't matter! What matters is important is how well different predictors $\hat{\tau}$ compare with one another. Instead, it proposes a performance estimator $\hat{\mathcal{R}}(\hat{\tau})$ that maintains the relative performance between the predictors $\hat{\tau}$. 

More precisely, given two predictors $\hat{\tau}$ and $\hat{\tau}'$, their relative performance should be predicted the same way by both the true performance metric $\mathcal{R}_{true}$ and its estimator $\hat{\mathcal{R}}$. 

$$\mathcal{R}_{true}(\hat{\tau}) \leq \mathcal{R}_{true}(\hat{\tau}') \Rightarrow \hat{\mathcal{R}}(\hat{\tau}) \leq \hat{\mathcal{R}}(\hat{\tau}')$$

## Plug-in $\tilde{\tau}$

The paper decides to define the performance estimator $\hat{\mathcal{R}}$ as the resemblance between the predictor $\hat{\tau}$ and a plug-in $\tilde{\tau}$. This is the same definition as the true performance metric $\mathcal{R}_{true}$ apart from the fact the ground-truth $\tau$ is replaced by a plug-in $\tilde{\tau}$. Since it is now possible to evaluate the performance estimator $\hat{\mathcal{R}}$ on real data, the expected value $\mathbb{E}$ can be replaced by the mean.

$$\hat{\mathcal{R}}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tilde{\tau}(X) - \hat{\tau}(X))^2 \Big]$$

It is now possible to clearly state the aim of the paper: 
* A dataset $\lbrace X_i, Y_i, Y_i \rbrace^n$ is available to calculate the CATE $\tau(X)$ per feature vector $X$ for a specific treatment $T$.
* The predictor $\hat{\tau}_{best}$ matching the unobservable ground-truth $\tau$ the best must be selected from a set $\mathcal{M}$. 
* The metric to be minimised is $R_{true}$ that describes the difference between $\hat{\tau}_{best}$ and $\tau$.
* It is impossible to obtain $R_{true}$ since $\tau$ is not observable, so a new metric $\hat{\mathcal{R}}$ is defined in such a way that good predictors $\hat{\tau}$ should perform as well on $\hat{\mathcal{R}}$ as on $\mathcal{R}_{true}$. 
* In $\hat{\mathcal{R}}$, the predictors $\hat{\tau}$ must be compared to a plug-in $\tilde{\tau}$. This $\tilde{\tau}$ must be found in a way that maintains the ranking of predictors $\hat{\tau}$.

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

NRMSE is used as a measure that facilitates the comparison between methods. The lower 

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

# Reproduced results

<style type="text/css">
.tg  {border-collapse:collapse;border-spacing:0;}
.tg td{border-color:black;border-style:solid;border-width:1px;font-family:Arial, sans-serif;font-size:14px;
  overflow:hidden;padding:10px 5px;word-break:normal;}
.tg th{border-color:black;border-style:solid;border-width:1px;font-family:Arial, sans-serif;font-size:14px;
  font-weight:normal;overflow:hidden;padding:10px 5px;word-break:normal;}
.tg .tg-c3ow{border-color:inherit;text-align:center;vertical-align:top}
.tg .tg-0pky{border-color:inherit;text-align:left;vertical-align:top}
</style>
<table class="tg">
<thead>
  <tr>
    <th class="tg-0pky">　</th>
    <th class="tg-c3ow">Rank Correlation</th>
    <th class="tg-c3ow"></th>
    <th class="tg-c3ow"></th>
    <th class="tg-c3ow">Regret </th>
    <th class="tg-c3ow"></th>
    <th class="tg-c3ow"></th>
    <th class="tg-c3ow">NRMSE</th>
    <th class="tg-c3ow"></th>
    <th class="tg-c3ow"></th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="tg-0pky">Methods</td>
    <td class="tg-c3ow"> Mean</td>
    <td class="tg-c3ow">$\pm$StdErr</td>
    <td class="tg-c3ow">Worst-case</td>
    <td class="tg-c3ow">Mean</td>
    <td class="tg-c3ow">StdErr</td>
    <td class="tg-c3ow">Worst-case</td>
    <td class="tg-c3ow"> Mean</td>
    <td class="tg-c3ow">StdErr</td>
    <td class="tg-c3ow">Worst-case</td>
  </tr>
  <tr>
    <td class="tg-0pky">IPW</td>
    <td class="tg-0pky">0.343</td>
    <td class="tg-0pky">0.323</td>
    <td class="tg-0pky">0.962</td>
    <td class="tg-0pky">1.802</td>
    <td class="tg-0pky">1.789</td>
    <td class="tg-0pky">8.666</td>
    <td class="tg-0pky">204.950</td>
    <td class="tg-0pky">121.618</td>
    <td class="tg-0pky">761.733</td>
  </tr>
  <tr>
    <td class="tg-0pky">Tau Risk</td>
    <td class="tg-0pky">0.320</td>
    <td class="tg-0pky">0.295</td>
    <td class="tg-0pky">0.983</td>
    <td class="tg-0pky">2.779</td>
    <td class="tg-0pky">2.735</td>
    <td class="tg-0pky">14.775</td>
    <td class="tg-0pky">281.990</td>
    <td class="tg-0pky">135.955</td>
    <td class="tg-0pky">801.608</td>
  </tr>
  <tr>
    <td class="tg-0pky">Plug-in</td>
    <td class="tg-0pky">0.366</td>
    <td class="tg-0pky">0.332</td>
    <td class="tg-0pky">0.000</td>
    <td class="tg-0pky">3.057</td>
    <td class="tg-0pky">2.403</td>
    <td class="tg-0pky">0.709</td>
    <td class="tg-0pky">288.512</td>
    <td class="tg-0pky">105.983</td>
    <td class="tg-0pky">158.554</td>
  </tr>
  <tr>
    <td class="tg-0pky">CFCV</td>
    <td class="tg-0pky">0.279</td>
    <td class="tg-0pky">0.296</td>
    <td class="tg-0pky">0.994</td>
    <td class="tg-0pky">3.060</td>
    <td class="tg-0pky">2.409</td>
    <td class="tg-0pky">12.571</td>
    <td class="tg-0pky">288.544</td>
    <td class="tg-0pky">105.933</td>
    <td class="tg-0pky">585.986</td>
  </tr>
</tbody>
</table>

# Conclusion
