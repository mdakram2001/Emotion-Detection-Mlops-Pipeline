import os
import logging
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s: %(levelname)s: %(module)s]: %(message)s"
)
logger = logging.getLogger(__name__)

# Log File Handling
file_handler = logging.FileHandler(os.path.join("logs", f"data_ingestion.log"))
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)

def load_params(params_path: str) -> float:
    """Load data ingestion parameters from YAML configuration file."""
    try:
        with open(params_path, "r") as file:
            params = yaml.safe_load(file)
        test_size = float(params["data_ingestion"]["test_size"])
        logger.info(f"Loaded test_size={test_size} from {params_path}")
        return test_size
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {params_path}")
        raise
    except KeyError as e:
        logger.error(f"Missing expected key in {params_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading parameters from {params_path}: {e}")
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load raw dataset from CSV file and drop unnecessary columns."""
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        if "tweet_id" in df.columns:
            df.drop(columns=["tweet_id"], inplace=True)
            logger.info("Dropped 'tweet_id' column")
        logger.info(f"Data loaded successfully with shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"Data file not found at {file_path}")
        raise
    except pd.errors.EmptyDataError:
        logger.error(f"Data file at {file_path} is empty")
        raise
    except Exception as e:
        logger.error(f"Failed to load data from {file_path}: {e}")
        raise


def split_data(
    df: pd.DataFrame, test_size: float, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset into training and testing subsets."""
    try:
        logger.info(f"Splitting data with test_size={test_size}, random_state={random_state}")
        train_data, test_data = train_test_split(
            df, test_size=test_size, random_state=random_state
        )
        logger.info(f"Train data shape: {train_data.shape}, Test data shape: {test_data.shape}")
        return train_data, test_data
    except Exception as e:
        logger.error(f"Error during data split: {e}")
        raise


def save_data(
    train_data: pd.DataFrame, test_data: pd.DataFrame, output_dir: str
) -> None:
    """Save train and test splits to CSV files in the target directory."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        train_path = os.path.join(output_dir, "train.csv")
        test_path = os.path.join(output_dir, "test.csv")
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        logger.info(f"Saved train data to {train_path} and test data to {test_path}")
    except Exception as e:
        logger.error(f"Failed to save split data to {output_dir}: {e}")
        raise


def main() -> None:
    try:
        logger.info("=== Starting Data Ingestion Stage ===")
        params_path = "params.yaml"
        data_path = "data/external/tweet_emotions.csv"
        output_dir = "data/raw"

        test_size = load_params(params_path)
        df = load_data(data_path)
        train_data, test_data = split_data(df, test_size=test_size)
        save_data(train_data, test_data, output_dir)
        logger.info("=== Data Ingestion Stage Completed Successfully ===")
    except Exception as e:
        logger.critical(f"Data Ingestion pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
