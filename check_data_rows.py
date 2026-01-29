
import os
import pandas as pd
import numpy as np
import config

def count_rows():
    print("Counting rows in datasets...")
    
    # Check data.csv
    if os.path.exists(config.RAW_DATA_PATH):
        try:
            # Read first chunk to get an idea or just count lines for speed if huge? 
            # 175MB is small enough for pandas read_csv usually, but let's be safe with counting lines if strict.
            # actually pandas is fine.
            df = pd.read_csv(config.RAW_DATA_PATH)
            print(f"data.csv: {len(df)} rows")
        except Exception as e:
            print(f"Error reading data.csv: {e}")
    else:
        print("data.csv not found")

    # Check Processed Spark Data
    spark_path = os.path.join(config.DATA_DIR, "processed_data_spark")
    if os.path.exists(spark_path):
        try:
            df = pd.read_parquet(spark_path)
            print(f"processed_data_spark (Parquet): {len(df)} rows")
        except Exception as e:
            print(f"Error reading processed_data_spark: {e}")
            # Fallback for checking if it's a directory of parquet files
            if os.path.isdir(spark_path):
                print(f"processed_data_spark is a directory. Attempting to read as partitioned parquet.")
                try:
                    df = pd.read_parquet(spark_path, engine='pyarrow') # or fastparquet
                    print(f"processed_data_spark (Parquet Partitioned): {len(df)} rows")
                except Exception as e2:
                    print(f"Could not read parquet dir: {e2}")

    # Check .npy files
    npy_files = {
        "DL Train X": config.DL_TRAIN_X,
        "DL Train Y": config.DL_TRAIN_Y,
        "DL Test X": config.DL_TEST_X,
        "DL Test Y": config.DL_TEST_Y,
        "Theft Train X": config.THEFT_TRAIN_X,
        "Theft Train Y": config.THEFT_TRAIN_Y,
        "Theft Test X": config.THEFT_TEST_X, # This one was in the ls output
        "Theft Test Y": config.THEFT_TEST_Y  # This one was in the ls output
    }

    for name, path in npy_files.items():
        if os.path.exists(path):
            try:
                arr = np.load(path, allow_pickle=True)
                print(f"{name}: {arr.shape[0]} rows (Shape: {arr.shape})")
            except Exception as e:
                print(f"Error reading {name}: {e}")
        else:
             print(f"{name} not found")

if __name__ == "__main__":
    count_rows()
