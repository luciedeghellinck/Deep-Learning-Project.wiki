# Introduction

Causal inference is the process by which it is assumed that one event causes another. Conditional Average Treatment Effect (CATE) is a measure of the extent to which a specific event affects the outcome of a situation. For example, this can be used to observe whether a specific medical treatment is useful: the effectiveness of the treatment can be obtained by comparing the health status of people who have/haven't received the treatment. This is especially useful if the characteristics of the person are known in order to calculate the effect of the treatment conditioned on the individual. That would entail that given the patient, the doctor can predict the predicted outcome for those specific features.

On the surface, this seems like an easy problem to solve until it is realised that the same person can't both receive and not receive the treatment. That means that given a specific person, it is not possible to observe a causal effect directly and obtain a label. As a consequence, labels and predicted outcomes cannot be compared to train prediction models. To solve this, algorithms can be designed to compare the outcomes of a large number of people with different characteristics. 

## Previous work

The inverse probability weighting (IPW) proposes a pseudo-label for the calculation of an evaluation metric

All the existing metrics aim to estimate the true metric of interest directly

This paper focuses on choosing the best model/hyperparameters from potential candidates which means that only the rank order of the performance of the candidate predictors needs to be known.


# Theory

The dataset contains three elements per data point: 
* Feature vector $X$: This is a vector containing the values of each characteristic, i.e.: someone's age, gender, height, etc
* Treatment $T$: This is a binary treatment assignment where $T=1$ means there is a treatment and $T=0$ means there is none.
* Outcome $Y$: This is a value that represents the extent to which there is an effect. The outcome associated with a treatment is indicated as $Y(1)$ and the outcome associated with a lack of treatment is indicated as $Y(0)$

Since the CATE represents the extent to which a treatment affects the outcome, it is indicated by the difference between $Y(1)$ and $Y(0)$. Indeed, this suggests that a treatment is effective if there is a large difference in outcome when the patient is treated and not treated. Since the CATE is conditional on the feature vector, this is more precisely defined as: 

$$\tau(x) = \mathbb{E}\big[ Y(1) - Y(0) | X=x \big]$$

As explained before, this ground-truth CATE $\tau$ is never directly visible since no two persons in practice. This means the outcomes with and without treatment $Y(1)$ and $Y(0)$ can never be observed for the same feature vector $X$.

## CATE Predictors $\hat{\tau}$ and the true performance metric $\mathcal{R}_{true}$

Many studies have tried to find predictors $\hat{\tau}$ that approach the ground-truth CATE $\tau$. This resemblance is given by the true performance metric $\mathcal{R}_{true}$ defined as the MSE between them: 

$$\mathcal{R}_{true}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tau(X) - \hat{\tau}(X))^2 \Big]$$

## Performance estimator $\hat{\mathcal{R}}$

The same problem arises in the sense that $\tau$ is still not observable for $X$. The paper here introduces its main idea: the value of $\mathcal{R}_{true}(\hat{\tau})$ doesn't matter! What matters is important is how well different predictors $\hat{\tau}$ compare with one another. Instead, it proposes a performance estimator $\hat{\mathcal{R}}(\hat{\tau})$ that maintains the relative performance between the predictors $\hat{\tau}$. 

More precisely, given two predictors $\hat{\tau}$ and $\hat{\tau}'$, their relative performance should be predicted the same way by both the true performance metric $\mathcal{R}_{true}$ and its estimator $\hat{\mathcal{R}}$. 

$$\mathcal{R}_{true}(\hat{\tau}) \leq \mathcal{R}_{true}(\hat{\tau}') \Rightarrow \hat{\mathcal{R}}(\hat{\tau}) \leq \hat{\mathcal{R}}(\hat{\tau}')$$

## Plug-in $\tilde{\tau}$

The paper decides to define the performance estimator $\hat{\mathcal{R}}$ as the resemblance between the predictor $\hat{\tau}$ and a plug-in $\tilde{\tau}$. This is the same definition as the true performance metric $\mathcal{R}_{true}$ apart from the fact the ground-truth $\tau$ is replaced by a plug-in $\tilde{\tau}$. Since it is now possible to evaluate the performance estimator $\hat{\mathcal{R}}$ on real data, the expected value $\mathbb{E}$ can be replaced by the mean.

$$\hat{\mathcal{R}}(\hat{\tau}) = \mathbb{E}_X \Big[ (\tilde{\tau}(X) - \hat{\tau}(X))^2 \Big] = \frac{1}{n} \sum_{i=1}^n \big(\tilde{\tau}(X_i, T_i, Y_i) - \hat{\tau}(X_i) \big)^2$$

It is now possible to clearly state the aim of the paper: 
* A dataset $\lbrace X_i, Y_i, Y_i \rbrace^n$ is available to calculate the CATE $\tau(X)$ per feature vector $X$ for a specific treatment $T$.
* The predictor $\hat{\tau}_{best}$ matching the unobservable ground-truth $\tau$ the best must be selected from a set $\mathcal{M}$. 
* The metric to be minimised is $R_{true}$ that describes the difference between $\hat{\tau}_{best}$ and $\tau$.
* It is impossible to obtain $R_{true}$ since $\tau$ is not observable, so a new metric $\hat{\mathcal{R}}$ is defined in such a way that good predictors $\hat{\tau}$ should perform as well on $\hat{\mathcal{R}}$ as on $\mathcal{R}_{true}$. 
* In $\hat{\mathcal{R}}$, the predictors $\hat{\tau}$ must be compared to a plug-in $\tilde{\tau}$. This $\tilde{\tau}$ must be found in a way that maintains the ranking of predictors $\hat{\tau}$.

## Methods

Different plug-in $\tilde{\tau}$ are already available from previous research such as IPW validation, plug-in validation and $\tau$-risk. This paper implements a new method called Counterfactual Cross-Validation that aims to improve on the previous methods.

### IPW Validation 

### Plug-in Validation 

### $\tau$-risk

### Counterfactual Cross-Validation (CFCV)


## Evaluation metrics

Now that four plug-in $\tilde{\tau}$ have been described, there needs to be a way to compare the different methods to observe which one chooses the CATE predictor $\hat{\tau} \in \mathcal{M}$ that fits the ground-truth $\tau$ the best. The metrics used are rank correlation, regret and normalised root mean square. 

### Rank correlation

### Regret

### Normalised root mean square (NRMSE)

# Model
## Dataset
## ...

# Reproduced results

# Conclusion
