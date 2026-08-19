import json
import os
import pickle
import logging
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s: %(levelname)s: %(module)s]: %(message)s"
)
logger = logging.getLogger(__name__)


# Log File Handling
file_handler = logging.FileHandler(os.path.join("logs", "model_evaluation.log"))
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)


def load_model(model_path: str) -> Any:
    """Load trained model from pickle file."""
    try:
        logger.info(f"Loading model from {model_path}")
        with open(model_path, "rb") as file:
            model = pickle.load(file)
        logger.info("Model loaded successfully")
        return model
    except FileNotFoundError:
        logger.error(f"Model file not found at {model_path}")
        raise
    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {e}")
        raise


def load_data(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load test data and separate features and target labels."""
    try:
        logger.info(f"Loading test data from {file_path}")
        test_data = pd.read_csv(file_path)
        X_test = test_data.iloc[:, 0:-1].values
        y_test = test_data.iloc[:, -1].values
        logger.info(f"Loaded test data. Features shape: {X_test.shape}, Labels shape: {y_test.shape}")
        return X_test, y_test
    except FileNotFoundError:
        logger.error(f"Test data file not found at {file_path}")
        raise
    except Exception as e:
        logger.error(f"Failed to load test data from {file_path}: {e}")
        raise


def evaluate_model(
    model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    """Evaluate model performance and calculate metrics."""
    try:
        logger.info("Generating model predictions and probabilities on test dataset")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)

        accuracy = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        auc = float(roc_auc_score(y_test, y_pred_proba, multi_class="ovr", average="weighted"))

        metrics_dict = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "auc": auc,
        }
        logger.info(f"Evaluation metrics calculated: {metrics_dict}")
        return metrics_dict
    except Exception as e:
        logger.error(f"Error during model evaluation: {e}")
        raise


def save_metrics(metrics: dict[str, float], output_path: str) -> None:
    """Save evaluation metrics dictionary to a JSON file."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as file:
            json.dump(metrics, file, indent=4)
        logger.info(f"Saved evaluation metrics to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save metrics to {output_path}: {e}")
        raise


def main() -> None:
    try:
        logger.info("=== Starting Model Evaluation Stage ===")
        model_path = "model/model.pkl"
        test_data_path = "data/processed/test_processed.csv"
        metrics_output_path = "reports/metrics.json"

        clf = load_model(model_path)
        X_test, y_test = load_data(test_data_path)
        metrics_dict = evaluate_model(clf, X_test, y_test)
        save_metrics(metrics_dict, metrics_output_path)
        logger.info("=== Model Evaluation Stage Completed Successfully ===")
    except Exception as e:
        logger.critical(f"Model Evaluation pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()