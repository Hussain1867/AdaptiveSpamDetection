# Purpose: Train Multinomial Naive Bayes using the full 3623-message training partition.
# Validation and final testing records are excluded from model fitting.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the full training partition only
train = pd.read_csv(
    DATA / "full_train.csv",
    keep_default_na=False
)

# Separate input messages from their target labels
X_train = train["message"]
y_train = train["label"]

assert len(train) == 3623

# Combine TF-IDF text features with Multinomial Naive Bayes
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Prevent accidental overwriting of the saved Naive Bayes model
output = DATA / "full_naive_bayes.joblib"

if output.exists():
    raise FileExistsError(output)

# Learn model parameters from the training partition
model.fit(X_train, y_train)

# Serialize the complete fitted pipeline
joblib.dump(model, output)

# Report training completion and learned vocabulary information
print("Full Naive Bayes training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(
    model.named_steps["tfidf"].vocabulary_
))
print("Model saved:", output)