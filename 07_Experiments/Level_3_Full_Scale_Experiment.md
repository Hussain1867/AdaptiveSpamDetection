# Level 3 – Full-Scale Machine Learning Experiment

## 1. Experiment Information

- Project: Adaptive Spam Detection Using Large Language Models and Machine Learning
- Experiment: Level 3
- Date: 16 December 2026
- Stage: Full-Scale Machine Learning Development
- Status: Completed – Independent final evaluation pending

## 2. Objectives

- Develop machine learning classifiers using the full training partition.
- Establish a majority-class benchmark.
- Compare Multinomial Naive Bayes and Logistic Regression.
- Investigate the effects of class imbalance.
- Evaluate class weighting and classification thresholds.
- Analyse incorrect predictions.
- Select an initial machine learning model.
- Implement and test a reusable spam detection component.

## 3. Dataset Preparation

The UCI SMS Spam Collection was cleaned by removing 403 exact duplicate records from the original 5,574 messages.

The remaining 5,171 messages were divided into three partitions.

| Partition | Ham | Spam | Total |
|---|---:|---:|---:|
| Training | 3,164 | 459 | 3,623 |
| Validation | 677 | 98 | 775 |
| Final Testing | 677 | 96 | 773 |
| Total | 4,518 | 653 | 5,171 |

Normalized message grouping was used to reduce data leakage between partitions.

Zero normalized group overlap was identified.

The final testing partition was excluded from model training, threshold optimization and model selection.

## 4. Development Environment

- Python 3.12.10
- Visual Studio Code
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Pytest
- Git and GitHub

All experiments were conducted using the project's isolated Python virtual environment.

## 5. Machine Learning Methodology

The machine learning pipeline consisted of:

1. Loading labelled training messages.
2. Separating message text from classification labels.
3. Converting text into numerical features using TF-IDF.
4. Training a supervised classification algorithm.
5. Generating predictions using validation messages.
6. Calculating evaluation metrics.
7. Saving trained models for future use.

Each full-scale classifier was trained using 3,623 messages.

The TF-IDF vectorizer learned a vocabulary of 7,066 features.

## 6. Evaluation Metrics

Spam was treated as the positive classification label.

- Accuracy: Proportion of correctly classified messages.
- Precision: Proportion of predicted spam messages that were actually spam.
- Recall: Proportion of actual spam messages successfully detected.
- F1-score: Harmonic mean of spam precision and recall.
- False positive: A legitimate message incorrectly classified as spam.
- False negative: A spam message incorrectly classified as legitimate.
- False positive rate: Proportion of legitimate messages incorrectly classified as spam.

A reusable evaluation function was developed and successfully passed eight initial metric verification checks.

## 7. Default Model Comparison

All models were evaluated using the same 775 validation messages.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-score |
|---|---:|---:|---:|---:|
| Majority Baseline | 87.35% | 0.00% | 0.00% | 0.00% |
| Naive Bayes | 95.23% | 100.00% | 62.24% | 76.73% |
| Logistic Regression | 97.16% | 98.72% | 78.57% | 87.50% |

### Confusion Matrix Results

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Majority Baseline | 677 | 0 | 98 | 0 |
| Naive Bayes | 677 | 0 | 37 | 61 |
| Logistic Regression | 676 | 1 | 21 | 77 |

### Findings

The majority-class baseline achieved 87.35% accuracy without detecting any spam messages.

This demonstrated why accuracy alone is insufficient when evaluating an imbalanced classification dataset.

Logistic Regression achieved a higher spam recall and F1-score than Naive Bayes under the default classification settings.

## 8. Class Imbalance Investigation

The training dataset contained substantially more legitimate messages than spam messages.

- Ham: 3,164 messages.
- Spam: 459 messages.

A weighted Logistic Regression classifier was developed using the balanced class-weighting option.

This increased the relative importance of minority-class training examples.

### Class Weighting Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Original Logistic Regression | 97.16% | 98.72% | 78.57% | 87.50% |
| Weighted Logistic Regression | 97.55% | 88.35% | 92.86% | 90.55% |

### Findings

Class weighting reduced missed spam messages from 21 to 7.

However, incorrectly classified legitimate messages increased from 1 to 12.

This demonstrated the trade-off between detecting spam and protecting legitimate communications.

## 9. Classification Threshold Optimization

A total of 57 model and threshold configurations were evaluated across three trained classifiers.

The investigation examined how changing the classification threshold affected:

- Accuracy
- Precision
- Recall
- F1-score
- False positives
- False negatives
- False positive rate

An experimental maximum false positive rate of 1% was established as a model selection constraint.

### Best Configurations by F1-score

| Model | Threshold | Accuracy | F1-score |
|---|---:|---:|---:|
| Naive Bayes | 0.15 | 97.55% | 89.95% |
| Logistic Regression | 0.30 | 98.06% | 92.06% |
| Weighted Logistic Regression | 0.55 | 98.06% | 92.39% |

### Best Configurations Under the 1% False Positive Rate Constraint

| Model | Threshold | F1-score | False Positive Rate |
|---|---:|---:|---:|
| Naive Bayes | 0.15 | 89.95% | 0.89% |
| Logistic Regression | 0.30 | 92.06% | 0.59% |
| Weighted Logistic Regression | 0.60 | 92.15% | 0.74% |

Weighted Logistic Regression at a threshold of 0.60 achieved the highest F1-score among the eligible configurations tested.

## 10. Incorrect Prediction Analysis

Incorrect predictions from the optimized Logistic Regression models were investigated.

| Model | False Positives | False Negatives | Total Errors |
|---|---:|---:|---:|
| Original Logistic Regression | 4 | 11 | 15 |
| Weighted Logistic Regression | 5 | 10 | 15 |

Fourteen validation messages were incorrectly classified by both models.

A total of 30 error records were generated across the two classifiers.

### Observed Difficulties

- Legitimate messages containing words commonly associated with spam.
- Spam messages resembling ordinary conversations.
- Informal language and abbreviations.
- Context-dependent messages.
- Promotional messages without obvious spam-related vocabulary.

These observations suggest limitations in relying primarily on lexical features.

Further investigation is required to determine whether contextual analysis using large language models can improve classification.

Detailed message-level error records were retained locally.

## 11. Initial Model Selection

The following configuration was selected as the initial machine learning baseline.

| Configuration | Selected Value |
|---|---|
| Model version | v1 |
| Algorithm | Weighted Logistic Regression |
| Feature extraction | TF-IDF |
| Class weighting | Balanced |
| Classification threshold | 0.60 |
| Positive label | Spam |
| Negative label | Ham |

### Final Selected Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 98.06% |
| Precision | 94.62% |
| Recall | 89.80% |
| F1-score | 92.15% |
| False Positive Rate | 0.74% |
| Correct Predictions | 760 |
| Incorrect Predictions | 15 |

### Confusion Matrix

| Actual Classification | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Ham | 672 | 5 |
| Spam | 10 | 88 |

The selected classifier detected 88 of the 98 spam messages while correctly protecting 672 of the 677 legitimate messages.

These results represent validation performance rather than independent final testing performance.

## 12. Reusable Spam Detection Component

A reusable spam detection component was implemented in:

`05_Development/spam_detector.py`

The model configuration was stored separately in:

`05_Development/initial_model_config.json`

The component supports:

- Loading the selected trained model.
- Reading the classification threshold.
- Validating message input.
- Generating spam probability estimates.
- Returning spam or ham classifications.
- Reporting the model version.

Separating the model configuration from the prediction component supports future model replacement and adaptive retraining.

## 13. Software Testing and Verification

The project underwent automated functionality testing.

| Verification | Result |
|---|---|
| Core environment tests | 8 passed |
| Evaluation metric checks | 8 passed |
| Spam detector tests | 10 passed |
| Python file syntax checks | 19 passed |
| Combined Pytest suite | 18 passed |

The spam detector tests covered:

- Configuration loading.
- Spam prediction.
- Ham prediction.
- Threshold logic.
- Invalid input handling.
- Model reloading.
- Validation result consistency.

The combined Pytest suite completed successfully with no failed tests.

## 14. Experimental Evidence

The following files provide supporting evidence for the experiment.

### Development Files

- `05_Development/08_evaluate_model.py`
- `05_Development/09_full_majority_baseline.py`
- `05_Development/10_train_full_naive_bayes.py`
- `05_Development/11_train_full_logistic.py`
- `05_Development/12_compare_full_models.py`
- `05_Development/13_train_weighted_logistic.py`
- `05_Development/14_compare_class_weighting.py`
- `05_Development/15_optimize_thresholds.py`
- `05_Development/16_analyze_model_errors.py`
- `05_Development/spam_detector.py`
- `05_Development/initial_model_config.json`

### Experimental Results

- `07_Experiments/Level_3_Default_Model_Results.csv`
- `07_Experiments/Level_3_Class_Weight_Results.csv`
- `07_Experiments/Level_3_Threshold_Results.csv`

### Testing Evidence

- `08_Testing/test_spam_detector.py`
- `08_Testing/Level_3_Detector_Test_Results.txt`

### Locally Stored Model and Error Analysis

- `06_Datasets/full_weighted_logistic_regression.joblib`
- `06_Datasets/Level_3_Validation_Error_Analysis.csv`

## 15. Limitations

- The SMS dataset is historical and may not represent modern spam patterns.
- The validation dataset contains only 98 spam messages.
- Normalized grouping cannot identify every possible near-duplicate message.
- TF-IDF has limited ability to represent semantic context.
- Threshold optimization and model selection used the same validation partition.
- Probability estimates have not been independently calibrated.
- Independent final evaluation remains outstanding.
- Large language model integration and adaptive retraining have not yet been implemented.

## 16. Conclusion

The Level 3 experiment established a functional full-scale machine learning baseline for adaptive spam detection.

Class weighting and threshold optimization improved spam detection compared with the default Logistic Regression classifier.

Weighted Logistic Regression with a classification threshold of 0.60 was selected because it achieved the highest F1-score among the tested configurations satisfying the experimental false positive rate constraint.

The reusable detection component and successful automated tests provide a foundation for subsequent large language model integration, feedback collection and adaptive retraining.

## 17. Next Development Stage

- Research and select suitable large language models.
- Develop the Creative LLM component.
- Develop the Target LLM component.
- Investigate contextual spam classification.
- Implement verified feedback storage.
- Develop the adaptive retraining mechanism.
- Compare baseline and adapted model performance.
- Conduct independent final evaluation.

## 18. Dataset Reference

UCI Machine Learning Repository. SMS Spam Collection.

https://archive.ics.uci.edu/dataset/228/sms+spam+collection