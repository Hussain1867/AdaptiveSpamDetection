from pathlib import Path
import csv
import pandas as pd

# Locate the project folders
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "06_Datasets" / "SMSSpamCollection"
OUTPUT_FILE = ROOT / "06_Datasets" / "sms_spam_cleaned.csv"

# Load the original dataset
df = pd.read_csv(
    INPUT_FILE,
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
    keep_default_na=False,
    encoding="utf-8"
)

print("Original records:", len(df))

# Validate dataset quality
if not df["label"].isin(["ham", "spam"]).all():
    raise ValueError("Invalid labels detected")

if df["message"].str.strip().eq("").any():
    raise ValueError("Empty messages detected")

if (df.groupby("message")["label"].nunique() > 1).any():
    raise ValueError("Conflicting labels detected")

# Remove exact duplicate records
cleaned = df.drop_duplicates().reset_index(drop=True)

print("Duplicates removed:", len(df) - len(cleaned))
print("Cleaned records:", len(cleaned))

# Verify cleaned data
if cleaned.duplicated().any():
    raise ValueError("Duplicate records remain")

print("\nCleaned class distribution:")
print(cleaned["label"].value_counts())

# Save the cleaned dataset
cleaned.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\nCleaned dataset saved successfully.")
print("Location:", OUTPUT_FILE)
