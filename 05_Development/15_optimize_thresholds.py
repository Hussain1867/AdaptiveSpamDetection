# Purpose: Investigate classification thresholds for the three trained machine learning models.
# Rank validation configurations by spam F1-score and assess a proposed 1% false-positive limit.
# The reserved final testing dataset is excluded.

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import runpy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load validation data only
val = pd.read_csv(
    DATA / "full_validation.csv",
    keep_default_na=False
)

# Load the three trained models
models = {
    "Naive Bayes": joblib.load(
        DATA / "full_naive_bayes.joblib"
    ),
    "Logistic Regression": joblib.load(
        DATA / "full_logistic_regression.joblib"
    ),
    "Weighted Logistic Regression": joblib.load(
        DATA / "full_weighted_logistic_regression.joblib"
    )
}

# Reuse the evaluation function
evaluate = runpy.run_path(
    str(ROOT / "05_Development" / "08_evaluate_model.py")
)["evaluate_predictions"]

# Test thresholds from 0.05 to 0.95
thresholds = [i / 100 for i in range(5, 100, 5)]

rows = []

for name, model in models.items():

    # Find the spam probability column
    spam_index = list(model.classes_).index("spam")

    probabilities = model.predict_proba(
        val["message"]
    )[:, spam_index]

    for threshold in thresholds:

        predicted = np.where(
            probabilities >= threshold,
            "spam",
            "ham"
        )

        metrics = evaluate(val["label"], predicted)

        fp = metrics["false_positives"]
        tn = metrics["true_negatives"]

        rows.append({
            "model": name,
            "threshold": threshold,
            **metrics,
            "false_positive_rate": fp / (fp + tn)
        })

results = pd.DataFrame(rows)

# Rank by F1-score, then fewer false positives and higher threshold
ranked = results.sort_values(
    ["f1_score", "false_positives", "threshold"],
    ascending=[False, True, False]
)

print("Total configurations tested:", len(results))

print("\nBest F1 configuration per model:")
print(
    ranked.groupby("model", sort=False)
    .head(1).round(4).to_string(index=False)
)

# Apply the proposed validation false-positive constraint
eligible = ranked[
    ranked["false_positive_rate"] <= 0.01
]

print("\nBest configurations under 1% false-positive rate:")
print(
    eligible.groupby("model", sort=False)
    .head(1).round(4).to_string(index=False)
)

# Preserve experimental results
output = (
    ROOT / "07_Experiments"
    / "Level_3_Threshold_Results.csv"
)

if output.exists():
    print("Results file already exists. No changes made.")
else:
    results.to_csv(output, index=False, mode="x")
    print("Results saved:", output)