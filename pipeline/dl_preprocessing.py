
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import config
import config_dl

def create_sequences(data, window_size=30, horizon=1):
    """
    Creates sequences for time-series forecasting.
    X: (Samples, Window_Size, Features)
    y: (Samples, Horizon)
    """
    X, y = [], []
    # Data is expected to be a 2D array: (Timesteps, Features)
    # where the first feature is the Consumption Value we want to predict.
    
    if len(data) < window_size + horizon:
        return np.array([]), np.array([])
        
    for i in range(len(data) - window_size - horizon + 1):
        # Input: i to i+window_size
        X.append(data[i:(i + window_size)])
        # Target: i+window_size to i+window_size+horizon (just the 1st feature usually)
        y.append(data[(i + window_size):(i + window_size + horizon), 0])
        
    return np.array(X), np.array(y)

def prepare_dl_data(df_long):
    """
    Prepares the data for DL training.
    1. Splits by consumer.
    2. Scales the data.
    3. Creates sliding windows.
    4. Concatenates into big X and y arrays.
    """
    print(f"Loaded data shape: {df_long.shape}")
    print(f"Columns: {df_long.columns.tolist()}")
    
    # Handle potential casing issues from Spark (which often lowercases)
    if 'cons_no' in df_long.columns and 'CONS_NO' not in df_long.columns:
        print("Renaming 'cons_no' to 'CONS_NO'...")
        df_long = df_long.rename(columns={'cons_no': 'CONS_NO', 'consumption': 'Consumption', 'date': 'Date', 'flag': 'FLAG'})
    
    # Check if necessary columns exist
    required_cols = ['CONS_NO', 'Consumption', 'Date']
    missing_cols = [c for c in required_cols if c not in df_long.columns]
    if missing_cols:
        print(f"ERROR: Missing columns: {missing_cols}")
        print("Trying to infer from available columns...")
        # Simple heuristic mapping if needed
        return None, None, None

    print("Preparing data for Deep Learning models...")
    
    # We will just take the 'Consumption' column for univariate forecasting for now
    # Check if we have enough data
    consumpers = df_long['CONS_NO'].unique()
    
    # LIMIT CONSUMERS for DL Training to avoid Memory Error
    MAX_DL_CONSUMERS = 1000
    if len(consumpers) > MAX_DL_CONSUMERS:
        print(f"Too many consumers ({len(consumpers)}). Sampling {MAX_DL_CONSUMERS} for DL training...")
        np.random.seed(42)
        consumpers = np.random.choice(consumpers, size=MAX_DL_CONSUMERS, replace=False)

    
    X_all = []
    y_all = []
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Fit scaler on the whole dataset (or just train, but for simplicity here whole)


    # Filter dataframe once for speed
    print(f"Filtering data for {len(consumpers)} consumers...")
    df_filtered = df_long[df_long['CONS_NO'].isin(consumpers)].copy()
    
    # Fit scaler on the filtered dataset
    print("Fitting scaler...")
    all_consumption = df_filtered['Consumption'].values.reshape(-1, 1)
    scaler.fit(all_consumption)
    
    print(f"Processing {len(consumpers)} consumers using groupby...")
    
    for cons, cons_df in df_filtered.groupby('CONS_NO'):
        # cons_df is already the subset for this consumer
        # Sort just in case (though groupby usually preserves order if present, but specific explicit sort is safer for time series)
        cons_df = cons_df.sort_values('Date')
        
        values = cons_df['Consumption'].values.reshape(-1, 1)
        
        # Scale
        scaled_values = scaler.transform(values)
        
        # Create Windows
        X, y = create_sequences(scaled_values, config_dl.WINDOW_SIZE, config_dl.FORECAST_HORIZON)
        
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)
    
    # Concatenate all consumers
    if len(X_all) > 0:
        X_final = np.concatenate(X_all, axis=0)
        y_final = np.concatenate(y_all, axis=0)
        
        print(f"Final Data Shape: X={X_final.shape}, y={y_final.shape}")
        return X_final, y_final, scaler
    else:
        print("Not enough data to create sequences.")
        return None, None, None

def save_dl_data(X, y):
    print(f"Saving DL data to {config.DL_TRAIN_X}...")
    np.save(config.DL_TRAIN_X, X)
    np.save(config.DL_TRAIN_Y, y)

if __name__ == "__main__":
    from pipeline.load import load_processed_data
    
    # Test on a small chunk
    # In real usage, load_processed_data checks for parquet files
    df_long = load_processed_data() 
    if df_long is not None:
        X, y, scaler = prepare_dl_data(df_long)
        if X is not None:
            save_dl_data(X, y)
