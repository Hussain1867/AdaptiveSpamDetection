from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parents[1]

# Load training data
train = pd.read_csv(ROOT / "06_Datasets" / "mini_train.csv")

# Separate messages and correct answers
X_train = train["message"]
y_train = train["label"]

# Build the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train the model
model.fit(X_train, y_train)

# Save the trained model
output = ROOT / "06_Datasets" / "mini_naive_bayes.joblib"
joblib.dump(model, output)

# Display training information
print("Training completed successfully.")
print("Training messages:", len(train))
print("Learned classes:", model.classes_)
print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
print("Model saved:", output)
