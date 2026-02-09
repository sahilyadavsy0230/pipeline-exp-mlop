import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml

# ------------------ Logging Setup ------------------

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("data_ingestion")
logger.setLevel(logging.DEBUG)

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
console_handler.setFormatter(formatter)

# File handler
file_handler = logging.FileHandler(os.path.join(LOG_DIR, "data_ingestion.log"))
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(formatter)

# Avoid duplicate logs
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

# ------------------ Functions ------------------

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise

def load_data(data_url: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(data_url, encoding="latin-1")
        logger.info("Data loaded successfully from %s", data_url)
        return df
    except Exception as e:
        logger.error("Failed to load data: %s", e)
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the dataset."""
    try:
        df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
        df = df.rename(columns={"v1": "target", "v2": "text"})
        logger.info("Data preprocessing completed")
        return df
    except Exception as e:
        logger.error("Error during preprocessing: %s", e)
        raise

def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, base_path: str) -> None:
    """Save train and test datasets."""
    try:
        raw_path = os.path.join(base_path, "raw")
        os.makedirs(raw_path, exist_ok=True)

        train_df.to_csv(os.path.join(raw_path, "train.csv"), index=False)
        test_df.to_csv(os.path.join(raw_path, "test.csv"), index=False)

        logger.info("Train and test data saved at %s", raw_path)
    except Exception as e:
        logger.error("Failed to save data: %s", e)
        raise

# ------------------ Main Pipeline ------------------

def main():
    try:
        DATA_URL = "https://raw.githubusercontent.com/vikashishere/Datasets/main/spam.csv"
        params = load_params(params_path='params.yaml')
        test_size = params['data_ingestion']['test_size']
        
        DATA_DIR = "data"

        logger.info("Starting data ingestion process")

        df = load_data(DATA_URL)
        df = preprocess_data(df)

        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=42
        )

        save_data(train_df, test_df, DATA_DIR)

        logger.info("Data ingestion completed successfully")

    except Exception as e:
        logger.exception("Data ingestion failed: %s", e)
        print(f"Error: {e}")

# ------------------ Entry Point ------------------

if __name__ == "__main__":
    main()
