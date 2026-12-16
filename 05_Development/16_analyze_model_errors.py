# Purpose: Compare incorrect predictions from the two selected Logistic Regression configurations.
# Identify shared and model-specific validation errors.
# Original SMS contents remain local for privacy protection.

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load validation data
val = pd.read_csv(
    DATA / "full_validation.csv",
    keep_default_na=False
)

# Load both candidate classifiers
candidates = [
    (
        "Original Logistic Regression",
        "full_logistic_regression.joblib",
        0.30
    ),
    (
        "Weighted Logistic Regression",
        "full_weighted_logistic_regression.joblib",
        0.60
    )
]

all_errors = []

for name, filename, threshold in candidates:

    model = joblib.load(DATA / filename)

    spam_index = list(model.classes_).index("spam")

    probabilities = model.predict_proba(
        val["message"]
    )[:, spam_index]

    predicted = np.where(
        probabilities >= threshold,
        "spam",
        "ham"
    )

    # Identify incorrect predictions
    incorrect = predicted != val["label"].to_numpy()

    errors = val.loc[
        incorrect, ["label", "message"]
    ].copy()

    # Record one-based validation row numbers and classification details
    errors["validation_row"] = errors.index + 1
    errors["model"] = name
    errors["prediction"] = predicted[incorrect]
    errors["spam_probability"] = probabilities[incorrect]
    errors["threshold"] = threshold

    errors["error_type"] = np.where(
        errors["label"] == "ham",
        "False Positive",
        "False Negative"
    )

    all_errors.append(errors)

# Combine both models' incorrect predictions
results = pd.concat(all_errors, ignore_index=True)

print("Incorrect prediction analysis")
print(pd.crosstab(
    results["model"],
    results["error_type"]
))

# Count messages incorrectly classified by both models
first_errors = set(all_errors[0]["validation_row"])
second_errors = set(all_errors[1]["validation_row"])

print("Shared incorrect messages:",
      len(first_errors & second_errors))

print("Total error records:", len(results))

# Keep original SMS error records in the Git-ignored dataset directory
output = DATA / "Level_3_Validation_Error_Analysis.csv"

if output.exists():
    print("Error analysis file already exists.")
else:
    results.to_csv(output, index=False, mode="x")
    print("Error analysis saved:", output)