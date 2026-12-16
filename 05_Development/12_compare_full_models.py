# Purpose: Compare full-scale classifiers against the majority-class benchmark.
# Use the same validation partition and default classification decisions before optimization.

from pathlib import Path
import pandas as pd
import joblib
import runpy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load training and validation data
train = pd.read_csv(
    DATA / "full_train.csv",
    keep_default_na=False
)

val = pd.read_csv(
    DATA / "full_validation.csv",
    keep_default_na=False
)

# Load previously trained models
nb = joblib.load(DATA / "full_naive_bayes.joblib")

lr = joblib.load(
    DATA / "full_logistic_regression.joblib"
)

# Generate comparable predictions without threshold optimization
majority_label = train["label"].mode().iloc[0]

predictions = {
    "Majority Baseline": [majority_label] * len(val),
    "Naive Bayes": nb.predict(val["message"]),
    "Logistic Regression": lr.predict(val["message"])
}

# Reuse the evaluation function
evaluate = runpy.run_path(
    str(ROOT / "05_Development" / "08_evaluate_model.py")
)["evaluate_predictions"]

# Calculate results for each model
rows = []

for name, predicted in predictions.items():

    metrics = evaluate(val["label"], predicted)

    rows.append({
        "model": name,
        **metrics
    })

# Create comparison table
results = pd.DataFrame(rows)

print("Full-scale model comparison")
print("Validation messages:", len(val))
print(results.round(4).to_string(index=False))

# Save experimental evidence
output = (
    ROOT / "07_Experiments"
    / "Level_3_Default_Model_Results.csv"
)

# Save new results without replacing previous evidence
try:
    results.to_csv(output, index=False, mode="x")

except FileExistsError:
    print("Results file already exists. No changes made.")

else:
    print("Results saved:", output)