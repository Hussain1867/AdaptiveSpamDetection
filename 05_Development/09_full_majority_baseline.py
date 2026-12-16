# Purpose: Establish a majority-class benchmark for full-scale spam detection.
# This classifier predicts the most frequent training label without learning text patterns.

from pathlib import Path
import pandas as pd
import runpy
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load separate training and validation partitions
train = pd.read_csv(
    DATA / "full_train.csv",
    keep_default_na=False
)

val = pd.read_csv(
    DATA / "full_validation.csv",
    keep_default_na=False
)

# Create a classifier that predicts the majority training label
model = DummyClassifier(strategy="most_frequent")

model.fit(train[["message"]], train["label"])

# Generate predictions on the separate validation partition
predicted = model.predict(val[["message"]])

# Reuse the common evaluation function for consistent metrics
evaluate = runpy.run_path(
    str(ROOT / "05_Development" / "08_evaluate_model.py")
)["evaluate_predictions"]

results = evaluate(val["label"], predicted)

print("Majority-class baseline")
print("Training messages:", len(train))
print("Validation messages:", len(val))

for name, value in results.items():
    print(name, ":", round(value, 4))