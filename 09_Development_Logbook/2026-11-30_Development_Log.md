# Development Logbook

Date: 30 November 2026
Stage: Infrastructure and Development Environment

## Objectives
- Assess available hardware and software.
- Establish an organized project workspace.
- Create an isolated Python environment.
- Install and test core machine learning libraries.

## Work Completed
- Identified CPU, RAM, GPU and SSD specifications.
- Updated NVIDIA driver from 512.74 to 621.40.
- Verified 6GB dedicated GPU memory.
- Confirmed Windows 11 Home, 64-bit.
- Completed software inventory.
- Created 12 project management folders.
- Created and verified Python virtual environment.
- Installed core Python libraries.
- Completed dependency compatibility checks.
- Completed eight automated functionality tests.

## Testing Results
Tests passed: 8/8
Tests failed: 0
Execution time: 6.18 seconds

## Problems and Solutions
Problem: Outdated NVIDIA graphics driver.
Solution: Updated and verified using nvidia-smi.
Status: Resolved.

Problem: External hard drive not detected.
Solution: Postponed because internal storage is sufficient.
Status: Deferred.

## Knowledge Gained
- Hardware resource assessment.
- PowerShell commands and automation.
- Python dependency isolation.
- Package installation and compatibility.
- Basic supervised machine learning.
- Model saving and loading.
- Automated software testing.

## Limitations
The miniature classifier is a functionality test,
not an evaluation of final model accuracy.

## Next Steps
- Verify requirements.txt.
- Configure GitHub version control.
- Complete technology selection research.
- Prepare miniature labelled dataset.
- Begin machine learning development.

## Deferred Tasks
- Ollama installation.
- Local LLM selection.
- GPU acceleration testing.
- External hard drive configuration.

## Session 2 - Research and Data Preparation

Date: 30 November 2026

### Work completed

* Created six research subfolders.
* Collected two academic research papers.
* Created preliminary research notes.
* Downloaded the UCI SMS Spam Collection.
* Conducted exploratory data analysis.
* Investigated dataset loading discrepancies.
* Developed a reusable data-cleaning program.
* Removed 403 exact duplicate records.
* Independently verified the cleaned dataset.
* Created and updated the dataset quality report.
* Configured and verified GitHub file exclusions.

### Verified results

Original dataset: 5574 messages
Cleaned dataset: 5171 messages
Ham: 4518
Spam: 653
Remaining exact duplicates: 0
Invalid labels: 0
Empty messages: 0

### Technical issues resolved

ISSUE-005: Incorrect dataset loading.
ISSUE-006: Exact duplicate records.

### Learning outcomes

* Pandas data analysis
* Data parsing and validation
* Dataset cleaning
* Data leakage prevention
* Reusable Python programming
* Git repository protection

### Limitations

The dataset is historical and imbalanced.
Near-duplicate messages require investigation.
Academic research notes require personal review.
No production classifier has been trained yet.

AI assistance was used for code drafting,
technical guidance and preliminary research notes.

### Next steps

* Synchronize eligible files with GitHub.
* Create a miniature learning dataset.
* Understand text preprocessing.
* Implement TF-IDF feature extraction.
* Develop a Naive Bayes classifier.
* Continue academic research.

