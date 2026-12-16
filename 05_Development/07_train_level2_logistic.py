# Purpose: Train a Logistic Regression classifier using the same 400 real SMS training messages.
# This supports comparison with the Level 2 Naive Bayes model.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the Level 2 training partition only
train = pd.read_csv(
    DATA / "level2_train.csv",
    keep_default_na=False
)

X_train = train["message"]
y_train = train["label"]

assert len(train) == 400

# Combine TF-IDF feature extraction with Logistic Regression
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Prevent accidental replacement of the existing model
output = DATA / "level2_logistic_regression.joblib"

if output.exists():
    raise FileExistsError(output)

# Fit the classifier and serialize the trained pipeline
model.fit(X_train, y_train)
joblib.dump(model, output)

print("Level 2 Logistic Regression training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
print("Model saved:", output)
