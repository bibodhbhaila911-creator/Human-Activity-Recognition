---
title: "Human Activity Recognition Using Smartphone Sensors"
subtitle: "Draft report"
---

**Student:** Bibodh Bhaila

**Student ID:** 26140455

**Course:** [Add course name]

**Date:** 2 January 2027

# 1. Introduction

Smartphones have sensors that measure movement. This project asks: can a computer tell what a person is doing using only these phone sensors? This could help a fitness app see how much of the day a person is active or resting.

The data is "Human Activity Recognition with Smartphones" from [Kaggle](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones). It was recorded with a phone worn on the waist. There are six activities: laying, sitting, standing, walking, walking upstairs and walking downstairs.

# 2. Exploratory Data Analysis (EDA)

## Problem

Each row of sensor data must be given one of the six activity names. This is a classification problem.

## Objectives

1. Check the data for missing values and duplicate rows.
2. Train a model that recognises the six activities.
3. Test it on people it has not seen before.
4. Find which activities are hardest to tell apart.

## Data checks

| Data | Rows | Sensor features | People |
|:-----|-----:|----------------:|-------:|
| Train | 7,352 | 561 | 21 |
| Test | 2,947 | 561 | 9 |

No person is in both files. Neither file has missing values or duplicate rows.

## Activity counts

![Number of training rows for each activity](figures/activity_counts.png){width=4.5in}

The counts are fairly balanced. Laying has the most rows (1,407) and walking downstairs has the fewest (986). Because no activity is very rare, accuracy is a reasonable score.

## Activities in two dimensions

![Training rows shown with two PCA components](figures/pca_scatter.png){width=4.8in}

PCA squeezes the 561 features into two numbers so that they can be plotted. There are two main groups: still activities on the left (sitting, standing, laying) and walking activities on the right. Inside each group the activities overlap, so two numbers are not enough to separate all six.

# 3. Methodology

1. **Inputs and answer:** the 561 sensor features are the inputs and `Activity` is the answer. `subject` (the person's number) is not an input.
2. **Scaling:** all features are put on a similar scale. This is done inside a pipeline, so the scaling is learned from the training rows only.
3. **Comparing models:** 5-fold `GroupKFold` splits the training people into five groups. Each group is used once for checking, while the model learns from the other four. The same person is never in both parts.
4. **Final test:** the best model is trained on all training rows and then checked on the test file.

# 4. Machine-learning models

**Logistic regression (main model).** It gives every feature a weight for each activity, adds them up, and turns the totals into probabilities. The activity with the highest probability is the prediction.

**MLP (comparison model).** This is a small neural network. It passes the features through a hidden layer, so it can learn more complex patterns.

Decision tree, k-NN and SVM were also tried in the notebook. They scored lower, so they are not discussed here.

# 5. Results and analysis

## Comparing the two models

| Model | Average accuracy (5 groups) | Standard deviation |
|:------|----------------------------:|-------------------:|
| Logistic regression | 93.4% | 4.4% |
| MLP | 93.1% | 3.9% |

The two scores are very close, so neither model is clearly better. Logistic regression was chosen because it had the higher average and is simpler to explain.

## Test result

Logistic regression reached **95.5% accuracy** on the 2,947 test rows.

![Confusion matrix on the test set](figures/confusion_matrix.png){width=5in}

The rows show the real activity and the columns show the prediction. Numbers on the diagonal are correct.

- Sitting was the hardest activity. The model found 88% of the sitting rows and called 58 of them standing. A likely reason is that the body is still and upright in both, so a phone on the waist records similar signals.
- Laying and walking were the easiest, with 99% found correctly.
- Still and walking activities were almost never mixed up. Counting only active or inactive, accuracy was 99.9%.

The average of 93.4% is the safer estimate for new people, because every training person was used for checking. The 95.5% test score comes from only nine people.

## PCA check

Using PCA to keep 95% of the variance (102 components) lowered the average accuracy from 93.4% to 91.9%. For this reason the final model uses all 561 features.

# 6. Conclusion

A computer can recognise these six activities well using phone sensors. Logistic regression reached 93.4% average accuracy in cross-validation and 95.5% on the test set. Sitting and standing were the hardest to tell apart. The model was very good at telling active from inactive, so it could help a fitness app estimate active time.

**Limitations**

- Only six everyday activities, with no running, cycling or gym exercises.
- Only 30 volunteers.
- The phone was worn on the waist, so other positions may give different results.

# 7. Code and Git link

**Git link:** <https://github.com/bibodhbhaila911-creator/Human-Activity-Recognition>

The full code is in the notebook `ML-project.ipynb`. The main steps are below.

```python
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import classification_report

# Load the data
train = pd.read_csv("Data/train.csv")
test = pd.read_csv("Data/test.csv")

# Separate the inputs and the answer
X_train = train.drop(columns=["Activity", "subject"])
y_train = train["Activity"]
X_test = test.drop(columns=["Activity", "subject"])
y_test = test["Activity"]

# Compare the two models on different groups of people
log_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
mlp_model = make_pipeline(StandardScaler(), MLPClassifier(random_state=42))

for model in [log_model, mlp_model]:
    scores = cross_val_score(model, X_train, y_train,
                             groups=train["subject"], cv=GroupKFold(5))
    print(scores.mean(), scores.std(ddof=1))

# Final test of the chosen model
log_model.fit(X_train, y_train)
predictions = log_model.predict(X_test)
print(classification_report(y_test, predictions))
```
