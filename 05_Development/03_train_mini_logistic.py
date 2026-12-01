from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]

# Load training data
train = pd.read_csv(ROOT / "06_Datasets" / "mini_train.csv")

# Separate messages and labels
X_train = train["message"]
y_train = train["label"]

# Build the model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
model.fit(X_train, y_train)

# Save the trained model
output = ROOT / "06_Datasets" / "mini_logistic_regression.joblib"
joblib.dump(model, output)

print("Logistic Regression training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Model saved:", output)
