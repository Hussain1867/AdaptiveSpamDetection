# Purpose: Train the Level 1 Logistic Regression classifier for comparison with Naive Bayes.
# Use the same miniature training partition for a consistent comparison.
# Rerunning this script replaces its saved model.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]

# Load the miniature training partition only
train = pd.read_csv(ROOT / "06_Datasets" / "mini_train.csv")

# Separate input features from classification labels
X_train = train["message"]
y_train = train["label"]

# Combine TF-IDF feature extraction with Logistic Regression
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Learn text features and classification parameters from training data
model.fit(X_train, y_train)

# Serialize the trained pipeline for later prediction and evaluation
output = ROOT / "06_Datasets" / "mini_logistic_regression.joblib"
joblib.dump(model, output)

print("Logistic Regression training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Model saved:", output)
