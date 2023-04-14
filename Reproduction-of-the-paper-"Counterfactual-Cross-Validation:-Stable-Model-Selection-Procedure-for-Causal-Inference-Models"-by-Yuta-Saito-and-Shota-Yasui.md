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

$\tau(x) = \mathbb{E}[Y(1) - Y(0) | X=x]$

# Model
## Dataset
## ...

# Reproduced results

# Conclusion
