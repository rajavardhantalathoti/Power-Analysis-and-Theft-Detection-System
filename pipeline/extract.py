
import pandas as pd
import config

def load_raw_data(nrows=None):
    """
    Loads the raw dataset from the CSV file.
    Args:
        nrows (int, optional): Number of rows to read. Useful for testing.
    Returns:
        pd.DataFrame: The loaded dataframe.
    """
    print(f"Loading raw data from {config.RAW_DATA_PATH}...")
    try:
        if nrows:
            df = pd.read_csv(config.RAW_DATA_PATH, nrows=nrows)
        else:
            # The dataset is huge, so we might need chunking in a real scenario,
            # but for now we'll try loading it all if memory permits, or users can restrict rows.
            # Using low_memory=False to avoid mixed type warnings if any.
            df = pd.read_csv(config.RAW_DATA_PATH)
        
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {config.RAW_DATA_PATH}")
        return None

if __name__ == "__main__":
    df = load_raw_data(nrows=5)
    print(df.head())
