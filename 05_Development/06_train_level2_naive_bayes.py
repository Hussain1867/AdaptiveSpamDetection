# Purpose: Train a Multinomial Naive Bayes classifier using 400 real SMS training messages.
# Validation and final testing data are excluded from model training.

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the Level 2 real SMS training partition
train = pd.read_csv(
    DATA / "level2_train.csv",
    keep_default_na=False
)

# Separate input messages from verified target labels
X_train = train["message"]
y_train = train["label"]

assert len(train) == 400

# Combine TF-IDF feature extraction with Naive Bayes
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Prevent accidental replacement of the existing model
output = DATA / "level2_naive_bayes.joblib"

if output.exists():
    raise FileExistsError(output)

# Learn text features and classification parameters from training data
model.fit(X_train, y_train)

# Serialize the trained pipeline for later prediction and evaluation
joblib.dump(model, output)

print("Level 2 Naive Bayes training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
print("Model saved:", output)
