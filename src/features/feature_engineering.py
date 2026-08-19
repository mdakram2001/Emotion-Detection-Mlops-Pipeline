import os
import logging
import yaml
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s: %(levelname)s: %(module)s]: %(message)s"
)
logger = logging.getLogger(__name__)

# Log File Handling
file_handler = logging.FileHandler(os.path.join("logs", "feature_engineering.log"))
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)


def load_params(params_path: str) -> int:
    """Load feature engineering parameters from YAML file."""
    try:
        with open(params_path, "r") as file:
            params = yaml.safe_load(file)
        max_features = int(params["feature_engineering"]["max_features"])
        logger.info(f"Loaded max_features={max_features} from {params_path}")
        return max_features
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {params_path}")
        raise
    except KeyError as e:
        logger.error(f"Missing key in {params_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading parameters from {params_path}: {e}")
        raise


def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test interim datasets and fill missing values."""
    try:
        logger.info(f"Loading interim data from {train_path} and {test_path}")
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
        train_data.fillna("", inplace=True)
        test_data.fillna("", inplace=True)
        logger.info(f"Loaded train shape: {train_data.shape}, test shape: {test_data.shape}")
        return train_data, test_data
    except FileNotFoundError as e:
        logger.error(f"File not found: {e.filename}")
        raise
    except Exception as e:
        logger.error(f"Failed to load interim data: {e}")
        raise


def encode_labels(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_column: str = "sentiment"
) -> tuple[pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """Encode target labels using LabelEncoder."""
    try:
        logger.info(f"Encoding target column '{target_column}'")
        encoder = LabelEncoder()
        train_df[target_column] = encoder.fit_transform(train_df[target_column])
        test_df[target_column] = encoder.transform(test_df[target_column])
        logger.info(f"Encoded {len(encoder.classes_)} unique classes: {encoder.classes_}")
        return train_df, test_df, encoder
    except KeyError:
        logger.error(f"Target column '{target_column}' not found in DataFrame")
        raise
    except Exception as e:
        logger.error(f"Error during label encoding: {e}")
        raise


def apply_tfidf(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_features: int,
    text_column: str = "content",
    label_column: str = "sentiment",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply TfIdf (TfidfVectorizer) feature extraction."""
    try:
        logger.info(f"Applying TfIdf with max_features={max_features}")
        X_train = train_df[text_column].values
        y_train = train_df[label_column].values

        X_test = test_df[text_column].values
        y_test = test_df[label_column].values

        vectorizer = TfidfVectorizer(max_features=max_features)
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        train_processed_df = pd.DataFrame(X_train_tfidf.toarray())
        train_processed_df["label"] = y_train

        test_processed_df = pd.DataFrame(X_test_tfidf.toarray())
        test_processed_df["label"] = y_test

        logger.info(
            f"tfidf feature extraction complete. Train features shape: {train_processed_df.shape}, "
            f"Test features shape: {test_processed_df.shape}"
        )
        return train_processed_df, test_processed_df
    except KeyError as e:
        logger.error(f"Missing column in DataFrame: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during tfidf feature extraction: {e}")
        raise


def save_data(
    train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str
) -> None:
    """Save processed feature datasets to CSV files."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        train_path = os.path.join(output_dir, "train_processed.csv")
        test_path = os.path.join(output_dir, "test_processed.csv")
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        logger.info(f"Saved processed datasets to {train_path} and {test_path}")
    except Exception as e:
        logger.error(f"Failed to save processed data to {output_dir}: {e}")
        raise


def main() -> None:
    try:
        logger.info("=== Starting Feature Engineering Stage ===")
        params_path = "params.yaml"
        train_path = "data/interim/train_interim.csv"
        test_path = "data/interim/test_interim.csv"
        output_dir = "data/processed"

        max_features = load_params(params_path)
        train_data, test_data = load_data(train_path, test_path)
        train_data, test_data, _ = encode_labels(train_data, test_data)
        train_df, test_df = apply_tfidf(train_data, test_data, max_features=max_features)
        save_data(train_df, test_df, output_dir)
        logger.info("=== Feature Engineering Stage Completed Successfully ===")
    except Exception as e:
        logger.critical(f"Feature Engineering pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
