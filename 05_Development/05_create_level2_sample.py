# Purpose: Create a smaller real SMS dataset for the
# Level 2 machine learning experiment.
#
# Select 400 training and 100 validation messages without
# using the reserved final testing dataset.

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Locate the project root and dataset directory
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the existing training and validation partitions only
train = pd.read_csv(DATA / "full_train.csv", keep_default_na=False)
val = pd.read_csv(DATA / "full_validation.csv", keep_default_na=False)

# Select 400 training messages using stratified sampling.
# Preserve approximately the original ham and spam proportions.
# Use a fixed seed for reproducible sampling.
sample_train, _ = train_test_split(
    train,
    train_size=400,
    random_state=42,
    stratify=train["label"]
)

# Select 100 validation messages independently from
# the original validation partition.
sample_val, _ = train_test_split(
    val,
    train_size=100,
    random_state=42,
    stratify=val["label"]
)

# Combine both samples while retaining their partition labels.
# Reset the row index in the combined dataset.
sample = pd.concat([
    sample_train.assign(split="Training"),
    sample_val.assign(split="Validation")
], ignore_index=True)

# Confirm that the experimental dataset contains 500 records
assert len(sample) == 500

# Save the sample without overwriting an existing experiment.
# Exclusive creation preserves previously generated evidence.
sample.to_csv(
    DATA / "level2_sample.csv",
    index=False,
    mode="x"
)

# Report the sample size and class distribution by partition
print("Level 2 dataset created successfully.")
print("Total messages:", len(sample))
print(pd.crosstab(sample["split"], sample["label"]))