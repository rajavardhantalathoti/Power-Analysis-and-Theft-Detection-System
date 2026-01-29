
import pandas as pd
import os
import config

def load_processed_data():
    """
    Loads processed data. Takes priority on Spark Parquet output if it exists.
    """
    spark_output = os.path.join(config.DATA_DIR, "processed_data_spark")
    
    if os.path.exists(spark_output) and os.path.isdir(spark_output) and len(os.listdir(spark_output)) > 0:
        print(f"Loading processed data from Spark output at {spark_output}...")
        try:
            # Pandas can read parquet directory
            df = pd.read_parquet(spark_output)
            if df.empty:
               print("Spark output is empty. Falling back...")
               raise ValueError("Empty dataframe")
            print("Loaded Parquet data successfully.")
            return df
        except Exception as e:
            print(f"Failed to load Parquet or data empty: {e}")
            print("Falling back to standard loading...")
            
    else:
         print("Spark output not found or empty. Falling back to standard loading...")
    
    # Fallback to in-memory transformation if file doesn't exist
    from pipeline.extract import load_raw_data
    from pipeline.transform import clean_and_transform
    
    df_raw = load_raw_data()
    if df_raw is not None:
        return clean_and_transform(df_raw)
    return None
