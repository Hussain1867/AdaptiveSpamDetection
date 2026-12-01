from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load real training messages
train = pd.read_csv(
    DATA / "level2_train.csv",
    keep_default_na=False
)

# Separate messages and correct answers
X_train = train["message"]
y_train = train["label"]

assert len(train) == 400

# Build the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Protect existing trained models
output = DATA / "level2_naive_bayes.joblib"

if output.exists():
    raise FileExistsError(output)

# Train the model
model.fit(X_train, y_train)

# Save the trained model
joblib.dump(model, output)

print("Level 2 Naive Bayes training completed.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
print("Model saved:", output)
