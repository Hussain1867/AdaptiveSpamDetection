# Purpose: Train the Level 1 Multinomial Naive Bayes classifier using the miniature fictional dataset.
# This is a learning experiment, not evidence of real-world model performance.
# Rerunning this script replaces its saved model.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]

# Load the miniature training partition only
train = pd.read_csv(ROOT / "06_Datasets" / "mini_train.csv")

# Separate input messages from verified target labels
X_train = train["message"]
y_train = train["label"]

# Combine TF-IDF feature extraction with Naive Bayes
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Learn text features and classification parameters from training data
model.fit(X_train, y_train)

# Serialize the trained pipeline for later prediction and evaluation
output = ROOT / "06_Datasets" / "mini_naive_bayes.joblib"
joblib.dump(model, output)

# Report training completion and learned model information
print("Training completed successfully.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
print("Model saved:", output)
