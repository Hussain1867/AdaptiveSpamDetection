# Purpose: Divide the cleaned SMS dataset into training,
# validation and final testing partitions.
#
# Equivalent normalized messages are kept together to
# reduce the risk of data leakage between partitions.

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Locate the project root and dataset directory
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load the previously cleaned dataset
df = pd.read_csv(
    DATA / "sms_spam_cleaned.csv",
    keep_default_na=False
)

# Create a normalized grouping key by standardizing case,
# punctuation and whitespace.
# Preserve the original message text for model training.
df["group"] = (
    df["message"].str.lower()
    .str.replace(r"[^\w\s]", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Identify the distinct normalized message groups
groups = df[["group", "label"]].drop_duplicates()

# Allocate 70% of groups to training and 30% to holdout.
# Stratification approximately preserves class proportions.
# A fixed random seed makes the split reproducible.
train, hold = train_test_split(
    groups, test_size=0.30,
    random_state=42, stratify=groups["label"]
)

# Divide the holdout groups equally between validation
# and independent final testing.
val, final = train_test_split(
    hold, test_size=0.50,
    random_state=42, stratify=hold["label"]
)

# Record the partition assigned to each normalized group
assignment = pd.concat([
    train.assign(split="Training"),
    val.assign(split="Validation"),
    final.assign(split="Final Test")
])

# Restore the partition assignments to the original messages.
# Each message can match only one group assignment.
result = df.merge(
    assignment,
    on=["group", "label"],
    validate="many_to_one"
)

# Verify that all cleaned records have been retained
# and no normalized group has multiple assignments.
assert len(result) == 5171
assert not assignment["group"].duplicated().any()

# Define a separate output file for each partition
files = {
    "Training": "full_train.csv",
    "Validation": "full_validation.csv",
    "Final Test": "final_test.csv"
}

# Protect existing partitions against accidental overwriting
for filename in files.values():
    if (DATA / filename).exists():
        raise FileExistsError(filename)

# Export only the original message text and correct labels.
# The temporary normalized grouping key is not exported.
for split, filename in files.items():
    subset = result.loc[
        result["split"] == split,
        ["label", "message"]
    ]
    subset.to_csv(DATA / filename, index=False)
    print(filename, ":", len(subset), "messages")

print("Dataset separation completed successfully.")