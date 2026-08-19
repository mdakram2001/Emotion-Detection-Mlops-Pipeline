import os
import re
import string
import logging
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s: %(levelname)s: %(module)s]: %(message)s"
)
logger = logging.getLogger(__name__)

# Log File Handling
file_handler = logging.FileHandler(os.path.join("logs", f"data_preprocessing.log"))
file_handler.setLevel(logging.INFO)
logger.addHandler(file_handler)


def download_nltk_resources() -> None:
    """Download required NLTK resources."""
    try:
        nltk.download("wordnet", quiet=True)
        nltk.download("stopwords", quiet=True)
        logger.info("Downloaded/verified NLTK resources ('wordnet', 'stopwords')")
    except Exception as e:
        logger.warning(f"Could not download NLTK resources: {e}")


def lemmatization(text: str) -> str:
    """Lemmatize words in the input text."""
    try:
        lemmatizer = WordNetLemmatizer()
        words = str(text).split()
        lemmatized = [lemmatizer.lemmatize(word) for word in words]
        return " ".join(lemmatized)
    except Exception as e:
        logger.error(f"Error in lemmatization: {e}")
        return str(text)


def remove_stop_words(text: str) -> str:
    """Remove English stopwords from text."""
    try:
        stop_words = set(stopwords.words("english"))
        words = [word for word in str(text).split() if word not in stop_words]
        return " ".join(words)
    except Exception as e:
        logger.error(f"Error in remove_stop_words: {e}")
        return str(text)


def removing_numbers(text: str) -> str:
    """Remove digits from text."""
    try:
        return "".join([char for char in str(text) if not char.isdigit()])
    except Exception as e:
        logger.error(f"Error in removing_numbers: {e}")
        return str(text)


def lower_case(text: str) -> str:
    """Convert text to lowercase."""
    try:
        words = str(text).split()
        lowered = [word.lower() for word in words]
        return " ".join(lowered)
    except Exception as e:
        logger.error(f"Error in lower_case: {e}")
        return str(text)


def removing_punctuations(text: str) -> str:
    """Remove punctuation and extra whitespace from text."""
    try:
        punctuation_pattern = r"""!"#$%&'()*+,،-./:;<=>؟?@[\]^_`{|}~"""
        text = re.sub(r"[%s]" % re.escape(punctuation_pattern), " ", str(text))
        text = text.replace("؛", "")
        text = re.sub(r"\s+", " ", text)
        return " ".join(text.split()).strip()
    except Exception as e:
        logger.error(f"Error in removing_punctuations: {e}")
        return str(text)


def removing_urls(text: str) -> str:
    """Remove URL patterns from text."""
    try:
        url_pattern = re.compile(r"https?://\S+|www\.\S+")
        return url_pattern.sub(r"", str(text))
    except Exception as e:
        logger.error(f"Error in removing_urls: {e}")
        return str(text)


def remove_small_sentences(df: pd.DataFrame) -> pd.DataFrame:
    """Mark sentences with fewer than 3 words as NaN in the text column."""
    try:
        for i in range(len(df)):
            if "text" in df.columns and len(str(df.text.iloc[i]).split()) < 3:
                df.text.iloc[i] = np.nan
        return df
    except Exception as e:
        logger.error(f"Error in remove_small_sentences: {e}")
        return df


def normalize_text(df: pd.DataFrame, text_column: str = "content") -> pd.DataFrame:
    """Apply the full text normalization pipeline on the specified DataFrame column."""
    try:
        logger.info(f"Normalizing column '{text_column}' on dataframe with {len(df)} rows")
        df_copy = df.copy()
        df_copy[text_column] = df_copy[text_column].apply(lower_case)
        df_copy[text_column] = df_copy[text_column].apply(remove_stop_words)
        df_copy[text_column] = df_copy[text_column].apply(removing_numbers)
        df_copy[text_column] = df_copy[text_column].apply(removing_punctuations)
        df_copy[text_column] = df_copy[text_column].apply(removing_urls)
        df_copy[text_column] = df_copy[text_column].apply(lemmatization)
        logger.info("Text normalization completed successfully")
        return df_copy
    except KeyError:
        logger.error(f"Column '{text_column}' not found in DataFrame")
        raise
    except Exception as e:
        logger.error(f"Error during text normalization: {e}")
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load dataset from a CSV file."""
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Loaded data from {file_path} with shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"Data file not found at {file_path}")
        raise
    except Exception as e:
        logger.error(f"Failed to load data from {file_path}: {e}")
        raise


def save_data(
    train_data: pd.DataFrame, test_data: pd.DataFrame, output_dir: str
) -> None:
    """Save processed interim datasets to CSV files."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        train_path = os.path.join(output_dir, "train_interim.csv")
        test_path = os.path.join(output_dir, "test_interim.csv")
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        logger.info(f"Saved interim datasets to {train_path} and {test_path}")
    except Exception as e:
        logger.error(f"Failed to save interim data to {output_dir}: {e}")
        raise


def main() -> None:
    try:
        logger.info("=== Starting Data Preprocessing Stage ===")
        download_nltk_resources()

        train_data_path = "data/raw/train.csv"
        test_data_path = "data/raw/test.csv"
        output_dir = "data/interim"

        train_data = load_data(train_data_path)
        test_data = load_data(test_data_path)

        train_processed_data = normalize_text(train_data)
        test_processed_data = normalize_text(test_data)

        save_data(train_processed_data, test_processed_data, output_dir)
        logger.info("=== Data Preprocessing Stage Completed Successfully ===")
    except Exception as e:
        logger.critical(f"Data Preprocessing pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()