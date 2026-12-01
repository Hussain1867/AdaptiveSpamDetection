from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "06_Datasets"

# Load cleaned messages
df = pd.read_csv(
    DATA / "sms_spam_cleaned.csv",
    keep_default_na=False
)

# Group equivalent messages
df["group"] = (
    df["message"].str.lower()
    .str.replace(r"[^\w\s]", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

groups = df[["group", "label"]].drop_duplicates()

# Separate training and remaining groups
train, hold = train_test_split(
    groups, test_size=0.30,
    random_state=42, stratify=groups["label"]
)

# Separate validation and final testing
val, final = train_test_split(
    hold, test_size=0.50,
    random_state=42, stratify=hold["label"]
)

assignment = pd.concat([
    train.assign(split="Training"),
    val.assign(split="Validation"),
    final.assign(split="Final Test")
])

result = df.merge(
    assignment,
    on=["group", "label"],
    validate="many_to_one"
)

# Verify separation
assert len(result) == 5171
assert not assignment["group"].duplicated().any()

files = {
    "Training": "full_train.csv",
    "Validation": "full_validation.csv",
    "Final Test": "final_test.csv"
}

# Prevent accidental overwriting
for filename in files.values():
    if (DATA / filename).exists():
        raise FileExistsError(filename)

# Save each dataset
for split, filename in files.items():
    subset = result.loc[
        result["split"] == split,
        ["label", "message"]
    ]
    subset.to_csv(DATA / filename, index=False)
    print(filename, ":", len(subset), "messages")

print("Dataset separation completed successfully.")
