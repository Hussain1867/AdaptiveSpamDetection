# Purpose: Train the full-scale Logistic Regression classifier using the same training partition.
# Keep feature extraction consistent with Naive Bayes for a fair comparison.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the full training partition only
train = pd.read_csv(
    DATA / "full_train.csv",
    keep_default_na=False
)

# Separate input messages and target labels
X_train = train["message"]
y_train = train["label"]

assert len(train) == 3623

# Convert text into numerical features and train Logistic Regression
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Prevent accidental model overwriting
output = DATA / "full_logistic_regression.joblib"

if output.exists():
    raise FileExistsError(output)

# Fit and serialize the original Logistic Regression pipeline
model.fit(X_train, y_train)
joblib.dump(model, output)

# Report training completion and learned vocabulary information
print("Full Logistic Regression training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(
    model.named_steps["tfidf"].vocabulary_
))
print("Model saved:", output)