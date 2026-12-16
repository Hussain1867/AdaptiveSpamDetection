# Purpose: Prepare the UCI SMS Spam Collection for machine
# learning by validating records and removing exact duplicates.
# The original dataset is preserved.

from pathlib import Path
import csv
import pandas as pd

# Locate the project root independently of the working directory
ROOT = Path(__file__).resolve().parents[1]

# Define the original input and cleaned output files
INPUT_FILE = ROOT / "06_Datasets" / "SMSSpamCollection"
OUTPUT_FILE = ROOT / "06_Datasets" / "sms_spam_cleaned.csv"

# Load the tab-separated dataset with its two labelled columns.
# Disable quote interpretation to prevent records being
# combined incorrectly during CSV parsing.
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

# Ensure every classification label is either ham or spam
if not df["label"].isin(["ham", "spam"]).all():
    raise ValueError("Invalid labels detected")

# Reject empty or whitespace-only messages
if df["message"].str.strip().eq("").any():
    raise ValueError("Empty messages detected")

# Check that identical messages do not have conflicting labels
if (df.groupby("message")["label"].nunique() > 1).any():
    raise ValueError("Conflicting labels detected")

# Remove exact duplicate records and reset row numbering.
# This reduces the risk of identical records appearing
# across the training and evaluation datasets.
cleaned = df.drop_duplicates().reset_index(drop=True)

print("Duplicates removed:", len(df) - len(cleaned))
print("Cleaned records:", len(cleaned))

# Confirm that no exact duplicate records remain
if cleaned.duplicated().any():
    raise ValueError("Duplicate records remain")

# Report the cleaned dataset's class distribution
print("\nCleaned class distribution:")
print(cleaned["label"].value_counts())

# Export the cleaned dataset without saving the pandas index.
# The raw input file remains unchanged, but rerunning this
# script replaces the existing cleaned CSV.
cleaned.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\nCleaned dataset saved successfully.")
print("Location:", OUTPUT_FILE)