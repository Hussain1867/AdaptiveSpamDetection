# Purpose: Provide consistent evaluation metrics for all spam detection models.
# Spam is treated as the positive classification class.

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_predictions(actual, predicted):

    # Extract confusion matrix counts in ham-spam order
    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=["ham", "spam"]
    ).ravel()

    # Return metrics with spam as the positive class
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, pos_label="spam",
            zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, pos_label="spam",
            zero_division=0
        ),
        "f1_score": f1_score(
            actual, predicted, pos_label="spam",
            zero_division=0
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }