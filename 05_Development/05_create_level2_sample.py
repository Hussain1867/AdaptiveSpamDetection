from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load training and validation data
train = pd.read_csv(DATA / "full_train.csv", keep_default_na=False)
val = pd.read_csv(DATA / "full_validation.csv", keep_default_na=False)

# Select 400 training messages
sample_train, _ = train_test_split(
    train,
    train_size=400,
    random_state=42,
    stratify=train["label"]
)

# Select 100 validation messages
sample_val, _ = train_test_split(
    val,
    train_size=100,
    random_state=42,
    stratify=val["label"]
)

# Combine and identify both groups
sample = pd.concat([
    sample_train.assign(split="Training"),
    sample_val.assign(split="Validation")
], ignore_index=True)

assert len(sample) == 500

# Save without overwriting existing data
sample.to_csv(
    DATA / "level2_sample.csv",
    index=False,
    mode="x"
)

print("Level 2 dataset created successfully.")
print("Total messages:", len(sample))
print(pd.crosstab(sample["split"], sample["label"]))
