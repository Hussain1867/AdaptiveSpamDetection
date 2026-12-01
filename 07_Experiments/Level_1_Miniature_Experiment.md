# Level 1 - Miniature Machine Learning Experiment

## Objective

Understand and compare two machine learning
algorithms for SMS spam classification.

## Dataset

Total fictional messages: 20
Ham: 10
Spam: 10
Training messages: 14
Testing messages: 6
Overlapping messages: 0
Random state: 42

## Techniques

Text preprocessing
Tokenization
Bag of Words
TF-IDF
Multinomial Naive Bayes
Logistic Regression

## Naive Bayes Results

Accuracy: 66.67%
Spam precision: 60%
Spam recall: 100%
Spam F1-score: 75%

True negatives: 1
False positives: 2
False negatives: 0
True positives: 3

## Logistic Regression Results

Accuracy: 100%
Spam precision: 100%
Spam recall: 100%
Spam F1-score: 100%

True negatives: 3
False positives: 0
False negatives: 0
True positives: 3

## Model Persistence

Naive Bayes saved and reloaded successfully.
All six predictions remained identical.

## Findings

Logistic Regression performed better in this
small educational experiment.

## Limitations

Only 20 fictional messages were used.
Only six messages were used for evaluation.
These results cannot establish real-world accuracy.
The exact causes of classification errors
require further investigation.

## Next Stage

Reserve independent final evaluation data.
Develop a 500-message experimental prototype.
Compare both algorithms using real SMS data.

AI assistance was used for code drafting
and technical learning guidance.
