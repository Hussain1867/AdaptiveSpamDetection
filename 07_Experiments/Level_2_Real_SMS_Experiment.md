# Level 2 - Real SMS Machine Learning Experiment

Date: 1 December 2026

## Objective

Evaluate and improve two machine learning classifiers
using 500 real SMS messages.

## Dataset Preparation

Cleaned dataset: 5171 messages
Normalized duplicate groups: 38
Additional normalized repeated records: 41
Conflicting normalized labels: 0

Full training dataset: 3623
Full validation dataset: 775
Reserved final testing dataset: 773
Cross-dataset normalized group overlap: 0

## Experimental Dataset

Total messages: 500
Training: 400 (349 ham, 51 spam)
Validation: 100 (87 ham, 13 spam)
Random state: 42

## Initial Model Training

Algorithms:
- Multinomial Naive Bayes
- Logistic Regression

Feature extraction: TF-IDF
Vocabulary size: 1848

## Initial Results

Majority-class baseline accuracy: 87%
Naive Bayes accuracy: 87%
Logistic Regression accuracy: 87%

All three approaches detected zero spam messages.
Spam precision, recall and F1-score were all zero.

## ISSUE-007 - Classification Failure

Both trained models assigned spam probabilities
below the default 0.50 decision threshold.

Class imbalance and limited training data are
possible contributing factors.

## Threshold Investigation

Tested thresholds:
0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05

Selected experimental threshold: 0.20

## Improved Naive Bayes Results

Accuracy: 95%
Spam precision: 100%
Spam recall: 61.54%
Spam F1-score: 76.19%

True negatives: 87
False positives: 0
False negatives: 5
True positives: 8

## Improved Logistic Regression Results

Accuracy: 96%
Spam precision: 90.91%
Spam recall: 76.92%
Spam F1-score: 83.33%

True negatives: 86
False positives: 1
False negatives: 3
True positives: 10

## Model Persistence

Both models were successfully serialized and reloaded.
Probability estimates remained identical.
Predictions at the 0.20 threshold remained identical.
All four verification checks passed.

## Findings

Logistic Regression at 0.20 achieved the highest
spam F1-score among the tested configurations.

Naive Bayes at 0.20 achieved zero false positives.

## Limitations

Only 100 validation messages were evaluated,
including 13 spam messages.

Threshold selection and evaluation used the same
validation dataset.

The results do not establish independent final
performance.

The threshold remains an external configuration.
It is not embedded in the saved models.

Normalization cannot detect every near-duplicate.

## Next Steps

Develop the full-scale machine learning baseline.
Investigate class weighting and model performance.
Preserve the 773 reserved final testing messages.
Prepare for LLM integration and adaptive retraining.

AI assistance was used for code drafting
and technical learning guidance.
