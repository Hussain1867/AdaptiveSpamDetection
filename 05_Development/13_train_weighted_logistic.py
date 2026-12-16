# Purpose: Investigate the effect of balanced class weights on Logistic Regression.
# Use the same training data and TF-IDF configuration as the original Logistic Regression model.
# Class weighting addresses imbalance without adding or removing training messages.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Reuse the original training partition for a controlled experiment
train = pd.read_csv(
    DATA / "full_train.csv",
    keep_default_na=False
)

X_train = train["message"]
y_train = train["label"]

assert len(train) == 3623

# Increase the relative training weight of the minority class
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Save the weighted model separately for comparison
output = DATA / "full_weighted_logistic_regression.joblib"

if output.exists():
    raise FileExistsError(output)

# Fit and serialize the class-weighted pipeline
model.fit(X_train, y_train)
joblib.dump(model, output)

print("Weighted Logistic Regression training completed.")
print("Training messages:", len(train))
print("Class weighting:", model.named_steps["classifier"].class_weight)
print("Learned classes:", model.classes_)
print("Model saved:", output)