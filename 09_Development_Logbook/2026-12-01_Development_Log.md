# Development Log - 1 December 2026

## Stage 04 - Miniature Machine Learning Prototype

Session started on 30 November and continued
into 1 December 2026.

## Work Completed

- Created and verified 20 fictional SMS messages.
- Separated 14 training and 6 testing messages.
- Practised text preprocessing and tokenization.
- Implemented Bag of Words and TF-IDF.
- Trained a Multinomial Naive Bayes classifier.
- Tested predictions on unseen messages.
- Calculated model evaluation metrics.
- Verified model saving and reloading.
- Trained a Logistic Regression classifier.
- Compared both algorithms.
- Created and verified an experiment report.

## Experimental Results

Naive Bayes:
Accuracy: 66.67%
Precision: 60%
Recall: 100%
F1-score: 75%

Logistic Regression:
Accuracy: 100%
Precision: 100%
Recall: 100%
F1-score: 100%

## Problems Identified

Naive Bayes incorrectly classified two legitimate
messages as spam.

Further investigation is required.

## Limitations

The experiment used only 20 fictional messages.
Results do not establish real-world performance.

## Next Steps

Reserve independent final evaluation data.
Develop a 500-message experimental prototype.
Compare both algorithms using real SMS messages.

AI assistance was used for code drafting
and technical learning guidance.

---

## Level 2 - Real SMS Machine Learning Prototype

### Work Completed

- Investigated 38 normalized duplicate groups.
- Separated 5171 messages into three datasets.
- Verified zero normalized group overlap.
- Reserved 773 messages for final evaluation.
- Created a 500-message experimental dataset.
- Trained Naive Bayes and Logistic Regression.
- Established a majority-class baseline.
- Evaluated accuracy, precision, recall and F1.
- Investigated classification failure.
- Tested seven thresholds for each model.
- Verified model persistence.
- Created and verified the experiment report.

### Problem Identified - ISSUE-007

Both models initially achieved 87% accuracy
but failed to detect any spam messages.

All validation spam probability estimates
were below the default 0.50 threshold.

### Experimental Solution

Adjusted the classification threshold to 0.20
without retraining either model.

### Results

Naive Bayes:
Accuracy improved from 87% to 95%.
Spam F1-score improved from 0% to 76.19%.

Logistic Regression:
Accuracy improved from 87% to 96%.
Spam F1-score improved from 0% to 83.33%.

### Skills Practised

- Stratified sampling
- Data leakage prevention
- Class imbalance analysis
- Model benchmarking
- Classification threshold tuning
- Model failure investigation
- Model persistence testing

### Issue Status

ISSUE-007: Experimentally mitigated.
Independent final evaluation remains pending.

### Limitations

Threshold selection used the validation dataset.
Results are not independent final performance.
Only 13 spam messages were included in validation.

### Next Steps

Develop the full-scale machine learning baseline
using the reserved training and validation partitions.

Keep the 773 final testing messages untouched.

AI assistance was used for code drafting
and technical learning guidance.
