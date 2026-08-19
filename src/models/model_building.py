import os
import pickle
import logging
from typing import Any
import yaml
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s: %(levelname)s: %(module)s]: %(message)s"
)
logger = logging.getLogger(__name__)

# Log File Handling
file_handler = logging.FileHandler(os.path.join("logs", "model_building.log"))
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)


def load_params(params_path: str) -> dict[str, Any]:
    """Load model building hyperparameters from YAML configuration file."""
    try:
        with open(params_path, "r") as file:
            params = yaml.safe_load(file)
        model_params = params["model_building"]
        logger.info(f"Loaded model building parameters from {params_path}: {model_params}")
        return model_params
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {params_path}")
        raise
    except KeyError:
        logger.error(f"'model_building' section missing from {params_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading parameters from {params_path}: {e}")
        raise


def load_data(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load processed training data and separate features and target labels."""
    try:
        logger.info(f"Loading training data from {file_path}")
        train_data = pd.read_csv(file_path)
        X_train = train_data.iloc[:, 0:-1].values
        y_train = train_data.iloc[:, -1].values
        logger.info(f"Loaded training data. Features shape: {X_train.shape}, Labels shape: {y_train.shape}")
        return X_train, y_train
    except FileNotFoundError:
        logger.error(f"Data file not found at {file_path}")
        raise
    except Exception as e:
        logger.error(f"Failed to load training data from {file_path}: {e}")
        raise


def train_model(
    X_train: np.ndarray, y_train: np.ndarray, n_estimators: int, learning_rate: float
) -> GradientBoostingClassifier:
    """Train a GradientBoostingClassifier model."""
    try:
        logger.info(
            f"Training GradientBoostingClassifier with n_estimators={n_estimators}, "
            f"learning_rate={learning_rate}"
        )
        clf = GradientBoostingClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate
        )
        clf.fit(X_train, y_train)
        logger.info("Model training completed successfully")
        return clf
    except Exception as e:
        logger.error(f"Error occurred during model training: {e}")
        raise


def save_model(model: GradientBoostingClassifier, output_path: str) -> None:
    """Save the trained model to a pickle file."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as file:
            pickle.dump(model, file)
        logger.info(f"Saved trained model to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save model to {output_path}: {e}")
        raise


def main() -> None:
    try:
        logger.info("=== Starting Model Building Stage ===")
        params_path = "params.yaml"
        train_data_path = "data/processed/train_processed.csv"
        model_output_path = "model/model.pkl"

        params = load_params(params_path)
        n_estimators = int(params["n_estimators"])
        learning_rate = float(params["learning_rate"])

        X_train, y_train = load_data(train_data_path)
        clf = train_model(
            X_train, y_train, n_estimators=n_estimators, learning_rate=learning_rate
        )
        save_model(clf, model_output_path)
        logger.info("=== Model Building Stage Completed Successfully ===")
    except Exception as e:
        logger.critical(f"Model Building pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
