# Purpose: Provide a reusable prediction component for the adaptive spam detection system.
# Load the selected classifier and threshold from the saved configuration.
# Reuse the loaded model for multiple predictions.

from pathlib import Path
import json
import joblib

ROOT = Path(__file__).resolve().parents[1]


class SpamDetector:
    """Classify messages using the selected ML model."""

    def __init__(self):

        # Load the saved model configuration
        config_path = (
            ROOT / "05_Development"
            / "initial_model_config.json"
        )

        with config_path.open(
            "r", encoding="utf-8-sig"
        ) as file:
            self.config = json.load(file)

        # Retrieve model settings
        self.threshold = float(self.config["threshold"])
        self.version = self.config["model_version"]

        self.positive_label = self.config["positive_label"]
        self.negative_label = self.config["negative_label"]

        # Validate the configured threshold
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid classification threshold")

        # Load the trusted locally trained model artifact
        model_path = ROOT / self.config["model_path"]
        self.model = joblib.load(model_path)

        # Identify the probability column for spam
        self.spam_index = list(
            self.model.classes_
        ).index(self.positive_label)

    def predict(self, message):
        """Return the classification and model information."""

        # Reject empty or invalid input
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message must contain text")

        # Calculate the estimated spam probability
        probability = float(
            self.model.predict_proba([message])[
                0, self.spam_index
            ]
        )

        # Apply our selected threshold
        if probability >= self.threshold:
            label = self.positive_label
        else:
            label = self.negative_label

        return {
            "label": label,
            "spam_probability": probability,
            "threshold": self.threshold,
            "model_version": self.version
        }


# Run the demonstration only during direct execution, not module import
if __name__ == "__main__":

    detector = SpamDetector()

    examples = [
        "Congratulations, you won a free prize",
        "See you at university tomorrow"
    ]

    for message in examples:
        print("\nMessage:", message)
        print("Result:", detector.predict(message))