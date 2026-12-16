# Purpose: Investigate the effect of balanced class weights on Logistic Regression.
# Evaluate both configurations using identical validation messages and evaluation metrics.

from pathlib import Path
import pandas as pd
import joblib
import runpy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the same validation dataset for both models
val = pd.read_csv(
    DATA / "full_validation.csv",
    keep_default_na=False
)

# Load the original and weighted classifiers
models = {
    "Original Logistic Regression": joblib.load(
        DATA / "full_logistic_regression.joblib"
    ),

    "Weighted Logistic Regression": joblib.load(
        DATA / "full_weighted_logistic_regression.joblib"
    )
}

# Reuse the verified evaluation function
evaluate = runpy.run_path(
    str(ROOT / "05_Development" / "08_evaluate_model.py")
)["evaluate_predictions"]

rows = []

# Evaluate both models under identical conditions
for name, model in models.items():

    predicted = model.predict(val["message"])

    metrics = evaluate(val["label"], predicted)

    rows.append({
        "model": name,
        **metrics
    })

# Display experimental findings
results = pd.DataFrame(rows)

print("Class weighting comparison")
print("Validation messages:", len(val))
print(results.round(4).to_string(index=False))

# Save results without overwriting previous evidence
output = (
    ROOT / "07_Experiments"
    / "Level_3_Class_Weight_Results.csv"
)

if output.exists():
    print("Results file already exists. No changes made.")
else:
    results.to_csv(output, index=False, mode="x")
    print("Results saved:", output)