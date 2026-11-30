# Dataset Quality Assessment Report

Date: 30 November 2026
Dataset: UCI SMS Spam Collection
Stage: Exploratory Data Analysis

## Original Dataset

Total messages: 5574
Ham messages: 4827
Spam messages: 747
Columns: 2

## Data Quality Results

Duplicate rows: 403
Duplicate ham rows: 309
Duplicate spam rows: 94
Unique rows: 5171
Empty messages: 0
Invalid labels: 0
Conflicting labels: 0

## Message Length Analysis

Ham:
Minimum: 2
Maximum: 910
Mean: 71.47
Median: 52

Spam:
Minimum: 13
Maximum: 223
Mean: 138.68
Median: 149

## ISSUE-005 - Dataset Loading

Problem:
Initial Pandas loading returned 5572 records
instead of 5574.

Solution:
Disabled quotation processing using
csv.QUOTE_NONE.

Result:
All 5574 messages successfully loaded.

Status: Resolved.

## ISSUE-006 - Duplicate Records

Problem:
403 duplicate rows identified.

Proposed solution:
Remove exact duplicate rows before splitting
the dataset to reduce data leakage risk.

Status: Pending cleaning.

## Expected Cleaned Dataset

Total messages: 5171
Ham: 4518
Spam: 653

## Research Findings

Spam messages are generally longer in this dataset.
Message length may be a useful additional feature.

The dataset is imbalanced and requires evaluation
using precision, recall and F1-score alongside accuracy.

## Data Protection

Preserve the original dataset unchanged.
Save cleaned data as a separate file.

## Source

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Dataset Cleaning Completion

Program: 05_Development/01_clean_dataset.py

Original records: 5574
Duplicates removed: 403
Cleaned records: 5171
Ham: 4518
Spam: 653

## Independent Verification

Duplicate records: 0
Missing values: 0
Empty messages: 0
Invalid labels: 0

All performed verification checks passed.

Output: 06_Datasets/sms_spam_cleaned.csv

ISSUE-006: Resolved.

The original dataset remains unchanged.
Near-duplicate messages require further investigation.
