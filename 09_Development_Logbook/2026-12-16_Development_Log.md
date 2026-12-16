# Development Log – 16 December 2026

## Project Information

- Project: Adaptive Spam Detection Using Large Language Models and Machine Learning
- Development Stage: Level 3 – Full-Scale Machine Learning
- Module: 6COM2017 – AI Project

## 1. Session Objectives

- Develop the full-scale machine learning baseline.
- Compare classifier performance.
- Investigate class imbalance.
- Optimize classification thresholds.
- Analyse classification errors.
- Select and implement the initial spam detection model.
- Complete software testing and technical documentation.

## 2. Work Completed

- Reopened and verified the project development environment.
- Confirmed the Python virtual environment was active.
- Verified the existing training and validation datasets.
- Confirmed the integrity of the reserved final testing dataset.
- Developed a reusable model evaluation function.
- Established a majority-class benchmark.
- Trained a full-scale Multinomial Naive Bayes classifier.
- Trained a full-scale Logistic Regression classifier.
- Developed a balanced Weighted Logistic Regression classifier.
- Compared default classification performance.
- Investigated class weighting.
- Evaluated 57 model and threshold configurations.
- Analysed incorrect validation predictions.
- Selected the initial machine learning model.
- Created a separate model configuration file.
- Developed a reusable spam detection component.
- Implemented automated functionality tests.
- Improved Python code documentation.
- Completed syntax and functionality verification.
- Created the Level 3 full-scale experiment report.

## 3. Dataset Information

| Partition | Messages |
|---|---:|
| Training | 3623 |
| Validation | 775 |
| Reserved Final Testing | 773 |
| Total | 5171 |

The final testing dataset was not used for model training or model selection.

## 4. Experimental Results

### Default Model Comparison

| Model | Accuracy | Spam F1-score |
|---|---:|---:|
| Majority Baseline | 87.35% | 0.00% |
| Naive Bayes | 95.23% | 76.73% |
| Logistic Regression | 97.16% | 87.50% |
| Weighted Logistic Regression | 97.55% | 90.55% |

### Selected Initial Model

- Algorithm: Weighted Logistic Regression
- Feature extraction: TF-IDF
- Classification threshold: 0.60
- Model version: v1

| Metric | Value |
|---|---:|
| Accuracy | 98.06% |
| Spam Precision | 94.62% |
| Spam Recall | 89.80% |
| Spam F1-score | 92.15% |
| False Positive Rate | 0.74% |
| True Negatives | 672 |
| False Positives | 5 |
| False Negatives | 10 |
| True Positives | 88 |

These results were obtained from the validation dataset.

## 5. Problems Encountered and Solutions

### Problem 1 – Class Imbalance

The dataset contained significantly more legitimate messages than spam messages.

The majority-class benchmark achieved relatively high accuracy without detecting any spam.

Solution:

Balanced class weighting and additional evaluation metrics were investigated.

Outcome:

Weighted Logistic Regression improved spam recall and F1-score.

### Problem 2 – Classification Trade-Off

Increasing spam sensitivity also increased the number of legitimate messages incorrectly classified as spam.

Solution:

Classification thresholds were compared using a maximum experimental false positive rate of 1%.

Outcome:

A threshold of 0.60 was selected for Weighted Logistic Regression.

### Problem 3 – Existing Experimental Output

Rerunning the model comparison script produced a FileExistsError because the output file already existed.

Solution:

Exception handling was added to prevent accidental overwriting and provide a clear status message.

Outcome:

Existing experimental evidence was protected.

### Problem 4 – Incorrect Classification

Both optimized Logistic Regression models incorrectly classified some validation messages.

Solution:

Message-level error analysis was performed to investigate common classification difficulties.

Outcome:

Fourteen shared incorrect messages were identified, providing motivation for further contextual classification research.

## 6. Software Testing

| Test | Result |
|---|---|
| Evaluation metric verification | 8/8 passed |
| Spam detector functionality | 10/10 passed |
| Combined Pytest suite | 18/18 passed |
| Python syntax verification | 19/19 passed |

No failures were reported in these completed checks.

The combined Pytest suite completed in 5.36 seconds.

## 7. Code Documentation

Python comments were reviewed and improved to explain:

- Program objectives.
- Input and output files.
- Dataset preparation.
- Feature extraction.
- Model training.
- Classification thresholds.
- Evaluation methodology.
- File protection.
- Error handling.

Documentation-only changes were checked to ensure the executable Python structure remained unchanged.

The intentional exception-handling improvement was treated separately as a functional change.

## 8. Learning Outcomes

The development session provided practical experience in:

- Supervised machine learning.
- TF-IDF feature extraction.
- Naive Bayes classification.
- Logistic Regression classification.
- Class imbalance management.
- Balanced class weighting.
- Classification threshold optimization.
- Confusion matrix interpretation.
- Model selection.
- Model persistence.
- Software testing.
- Exception handling.
- Reusable component development.
- Technical documentation.

## 9. Critical Reflection

Accuracy alone was insufficient for assessing spam detection performance because the dataset was imbalanced.

Class weighting improved spam detection but introduced additional false positives.

Threshold optimization provided a method of balancing spam detection performance against the protection of legitimate messages.

The remaining incorrect predictions demonstrate that the selected classifier has limitations when dealing with contextual and ambiguous messages.

These observations provide a basis for investigating large language model integration.

## 10. Supporting Evidence

- 07_Experiments/Level_3_Default_Model_Results.csv
- 07_Experiments/Level_3_Class_Weight_Results.csv
- 07_Experiments/Level_3_Threshold_Results.csv
- 07_Experiments/Level_3_Full_Scale_Experiment.md
- 08_Testing/Level_3_Detector_Test_Results.txt
- 08_Testing/Level_3_Complete_Test_Results.txt
- 05_Development/spam_detector.py
- 05_Development/initial_model_config.json

## 11. Limitations

- The dataset is historical and imbalanced.
- Threshold selection used validation data.
- Independent final model performance remains unverified.
- TF-IDF has limited semantic understanding.
- Large language model integration remains incomplete.
- Adaptive retraining remains incomplete.

## 12. Next Steps

- Synchronize completed Level 3 files with GitHub.
- Research suitable large language models.
- Evaluate local model requirements.
- Develop the Creative LLM component.
- Develop the Target LLM component.
- Implement verified feedback collection.
- Develop the adaptive model retraining mechanism.
- Conduct independent final evaluation.

## 13. Session Status

Full-scale machine learning baseline: Completed.

Initial spam detection component: Completed.

Software functionality testing: Completed.

Experimental documentation: Completed.

Development logbook: Completed upon saving and verification.

GitHub synchronization: Pending.

Independent final evaluation: Reserved for a later development stage.