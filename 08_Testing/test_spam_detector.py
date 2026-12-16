# Purpose: Verify the selected v1 detector's configuration, predictions and input validation.
# Check model reloading consistency and reproduce the recorded validation confusion matrix.
# These regression tests are not independent final performance evaluation.

from pathlib import Path
import sys
import pytest
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]

# Make the development module available to the tests
sys.path.insert(0, str(ROOT / "05_Development"))

from spam_detector import SpamDetector


@pytest.fixture(scope="module")
def detector():
    """Load the detector once for the test session."""
    return SpamDetector()


# Test 1: Configuration loading
def test_configuration(detector):

    assert detector.version == "v1"
    assert detector.threshold == 0.60


# Test 2: Spam demonstration
def test_spam_prediction(detector):

    result = detector.predict(
        "Congratulations, you won a free prize"
    )

    assert result["label"] == "spam"


# Test 3: Ham demonstration
def test_ham_prediction(detector):

    result = detector.predict(
        "See you at university tomorrow"
    )

    assert result["label"] == "ham"


# Test 4: Probability and threshold consistency
def test_threshold_logic(detector):

    result = detector.predict("Thank you for your message")

    probability = result["spam_probability"]

    assert 0 <= probability <= 1

    expected = (
        "spam" if probability >= detector.threshold
        else "ham"
    )

    assert result["label"] == expected


# Tests 5-8: Invalid input handling
@pytest.mark.parametrize(
    "message", ["", "   ", None, 123]
)
def test_invalid_input(detector, message):

    with pytest.raises(ValueError):
        detector.predict(message)


# Test 9: Model reloading consistency
def test_model_reload(detector):

    message = "See you at university tomorrow"

    before = detector.predict(message)

    restored = SpamDetector()
    after = restored.predict(message)

    assert before["label"] == after["label"]

    assert before["spam_probability"] == pytest.approx(
        after["spam_probability"]
    )


# Test 10: Reproduce selected model validation results
def test_validation_results(detector):

    val = pd.read_csv(
        ROOT / "06_Datasets" / "full_validation.csv",
        keep_default_na=False
    )

    predicted = [
        detector.predict(message)["label"]
        for message in val["message"]
    ]

    matrix = confusion_matrix(
        val["label"],
        predicted,
        labels=["ham", "spam"]
    )

    assert matrix.tolist() == [
        [672, 5],
        [10, 88]
    ]