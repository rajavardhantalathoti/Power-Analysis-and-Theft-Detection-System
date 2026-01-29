
import pandas as pd
import numpy as np
import os
import config

def load_energy_production():
    """
    Load Energy Production dataset from archive (3)
    Returns: DataFrame with columns: Date, Start_Hour, End_Hour, Source, Production, etc.
    """
    print("Loading Energy Production dataset...")
    try:
        df = pd.read_csv(config.ENERGY_PROD_PATH)
        print(f"Energy Production: {df.shape[0]} records loaded")
        return df
    except Exception as e:
        print(f"Error loading Energy Production: {e}")
        return None

def load_smart_meter_data():
    """
    Load Smart Meter dataset from archive (5)
    Returns: Dictionary with daily consumption, household info, and weather data
    """
    print("Loading Smart Meter dataset...")
    data = {}
    
    try:
        # Load daily consumption data (352MB)
        print("  Loading daily consumption data...")
        data['daily'] = pd.read_csv(config.SMART_METER_DAILY)
        print(f"  Daily data: {data['daily'].shape[0]} records")
        
        # Load household information
        print("  Loading household info...")
        data['households'] = pd.read_csv(config.HOUSEHOLD_INFO)
        print(f"  Household info: {data['households'].shape[0]} households")
        
        # Load weather data
        print("  Loading weather data...")
        data['weather'] = pd.read_csv(config.WEATHER_DATA)
        print(f"  Weather data: {data['weather'].shape[0]} records")
        
        return data
    except Exception as e:
        print(f"Error loading Smart Meter data: {e}")
        return None

def load_consumption_with_flags():
    """
    Load Power Consumption dataset with theft FLAG from archive (6)
    Returns: DataFrame with CONS_NO, FLAG, and date columns
    """
    print("Loading Power Consumption dataset with theft FLAGS...")
    try:
        # Load with limited rows first to check structure
        df = pd.read_csv(config.RAW_DATA_PATH)
        print(f"Power Consumption: {df.shape[0]} consumers, {df.shape[1]} columns")
        
        # Sampling if dataset is too large (to avoid MemoryError)
        MAX_CONSUMERS = 5000
        if df.shape[0] > MAX_CONSUMERS:
            print(f"Dataset too large ({df.shape[0]} consumers). Sampling {MAX_CONSUMERS} for training...")
            
            # Ensure we keep all theft cases if possible, or stratify
            theft_indices = df[df['FLAG'] == 1].index
            normal_indices = df[df['FLAG'] == 0].index
            
            if len(theft_indices) > 0:
                # Keep all theft cases if reasonably small, else sample
                n_theft_keep = min(len(theft_indices), MAX_CONSUMERS // 2) # keep up to half capacity
                # If theft cases are few, keep all
                if len(theft_indices) < 2000:
                    selected_theft = theft_indices
                    n_normal_keep = MAX_CONSUMERS - len(selected_theft)
                else:
                    selected_theft = np.random.choice(theft_indices, n_theft_keep, replace=False)
                    n_normal_keep = MAX_CONSUMERS - len(selected_theft)
                
                selected_normal = np.random.choice(normal_indices, n_normal_keep, replace=False)
                
                selected_indices = np.concatenate([selected_theft, selected_normal])
                df = df.loc[selected_indices].reset_index(drop=True)
                print(f"Sampled dataset: {len(selected_theft)} theft, {len(selected_normal)} normal")
            else:
                df = df.sample(n=MAX_CONSUMERS, random_state=42).reset_index(drop=True)
                
        print(f"  Theft cases (FLAG=1): {df[df['FLAG']==1].shape[0]}")
        print(f"  Normal cases (FLAG=0): {df[df['FLAG']==0].shape[0]}")
        return df
    except Exception as e:
        print(f"Error loading Power Consumption data: {e}")
        return None

def convert_wide_to_long(df_wide):
    """
    Convert wide-format consumption data to long format
    Args:
        df_wide: DataFrame with CONS_NO, FLAG, and date columns
    Returns:
        DataFrame with columns: CONS_NO, FLAG, Date, Consumption
    """
    print("Converting wide format to long format...")
    
    # Get ID columns
    id_vars = ['CONS_NO', 'FLAG']
    date_cols = [c for c in df_wide.columns if c not in id_vars]
    
    print(f"  Melting {len(date_cols)} date columns...")
    
    # Melt the DataFrame
    df_long = pd.melt(
        df_wide,
        id_vars=id_vars,
        value_vars=date_cols,
        var_name='Date',
        value_name='Consumption'
    )
    
    # Convert date string to datetime
    df_long['Date'] = pd.to_datetime(df_long['Date'], format='%Y/%m/%d')
    
    # Handle missing values and optimize memory
    df_long['Consumption'] = df_long['Consumption'].fillna(0.0).astype('float32')
    
    # Sort by consumer and date
    df_long = df_long.sort_values(['CONS_NO', 'Date']).reset_index(drop=True)
    
    print(f"  Long format: {df_long.shape[0]} records")
    
    return df_long

def extract_temporal_features(df):
    """
    Extract temporal features from date column
    Args:
        df: DataFrame with 'Date' column
    Returns:
        DataFrame with additional temporal features
    """
    print("Extracting temporal features...")
    
    df = df.copy()
    df['hour'] = df['Date'].dt.hour if 'hour' not in df.columns else df['hour']
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['day_of_month'] = df['Date'].dt.day
    df['month'] = df['Date'].dt.month
    df['quarter'] = df['Date'].dt.quarter
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    return df

def calculate_consumption_features(df_long):
    """
    Calculate statistical features from consumption data per consumer
    Args:
        df_long: Long-format DataFrame with CONS_NO, Date, Consumption
    Returns:
        DataFrame with engineered features per consumer
    """
    print("Calculating consumption features per consumer...")
    
    features = df_long.groupby('CONS_NO').agg({
        'Consumption': [
            'mean', 'median', 'std', 'min', 'max',
            lambda x: x.quantile(0.25),  # Q1
            lambda x: x.quantile(0.75),  # Q3
            'count'
        ]
    }).reset_index()
    
    # Flatten column names
    features.columns = ['CONS_NO', 'mean_consumption', 'median_consumption', 
                        'std_consumption', 'min_consumption', 'max_consumption',
                        'q1_consumption', 'q3_consumption', 'count_records']
    
    # Calculate additional features
    features['consumption_range'] = features['max_consumption'] - features['min_consumption']
    features['coefficient_variation'] = features['std_consumption'] / (features['mean_consumption'] + 1e-6)
    features['iqr'] = features['q3_consumption'] - features['q1_consumption']
    
    print(f"  Generated {features.shape[1]-1} features for {features.shape[0]} consumers")
    
    return features

def merge_datasets_for_theft_detection(df_consumption_long, smart_meter_data=None):
    """
    Merge all datasets for comprehensive theft detection
    Args:
        df_consumption_long: Long-format consumption data with FLAG
        smart_meter_data: Optional dict with smart meter info
    Returns:
        Merged DataFrame ready for theft detection
    """
    print("Merging datasets for theft detection...")
    
    # Extract temporal features
    df_merged = extract_temporal_features(df_consumption_long)
    
    # Calculate consumption statistics per consumer (this is memory-efficient)
    print("  Calculating consumer-level features...")
    consumer_features = calculate_consumption_features(df_consumption_long)
    
    # MEMORY OPTIMIZATION: Instead of merging all at once, use map for consumer features
    # This is more memory efficient for large datasets
    print("  Merging consumer features (memory-optimized)...")
    
    # Create a dictionary for faster lookup
    feature_dict = consumer_features.set_index('CONS_NO').to_dict('index')
    
    # Map features to dataframe without creating copies
    for col in consumer_features.columns:
        if col != 'CONS_NO':
            df_merged[col] = df_merged['CONS_NO'].map(lambda x: feature_dict.get(x, {}).get(col, 0))
    
    # Calculate rolling statistics (for time-series features)
    print("  Calculating rolling statistics...")
    df_merged = df_merged.sort_values(['CONS_NO', 'Date'])
    
    # Use int16 for categorical features to save memory
    df_merged['month'] = df_merged['month'].astype('int8')
    df_merged['day_of_week'] = df_merged['day_of_week'].astype('int8')
    df_merged['quarter'] = df_merged['quarter'].astype('int8')
    df_merged['is_weekend'] = df_merged['is_weekend'].astype('int8')
    df_merged['FLAG'] = df_merged['FLAG'].astype('int8')
    
    # Calculate rolling features in chunks to avoid memory issues
    print("  Processing rolling features in chunks...")
    chunk_size = 1000000  # Process 1M records at a time
    
    df_merged['rolling_mean_7d'] = 0.0
    df_merged['rolling_std_7d'] = 0.0
    
    for i in range(0, len(df_merged), chunk_size):
        chunk_end = min(i + chunk_size, len(df_merged))
        chunk = df_merged.iloc[i:chunk_end]
        
        # Calculate rolling stats for this chunk
        rolling_mean = chunk.groupby('CONS_NO')['Consumption'].transform(
            lambda x: x.rolling(7, min_periods=1).mean()
        )
        rolling_std = chunk.groupby('CONS_NO')['Consumption'].transform(
            lambda x: x.rolling(7, min_periods=1).std().fillna(0)
        )
        
        df_merged.iloc[i:chunk_end, df_merged.columns.get_loc('rolling_mean_7d')] = rolling_mean
        df_merged.iloc[i:chunk_end, df_merged.columns.get_loc('rolling_std_7d')] = rolling_std
        
        if (i // chunk_size) % 10 == 0:
            print(f"    Processed {chunk_end:,} / {len(df_merged):,} records...")
    
    # Consumption deviation from personal average
    df_merged['consumption_deviation'] = (
        df_merged['Consumption'] - df_merged['mean_consumption']
    ) / (df_merged['std_consumption'] + 1e-6)
    
    # Convert to float32 to save memory
    float_cols = df_merged.select_dtypes(include=['float64']).columns
    df_merged[float_cols] = df_merged[float_cols].astype('float32')
    
    print(f"Final merged dataset: {df_merged.shape[0]:,} records, {df_merged.shape[1]} features")
    print(f"Memory usage: {df_merged.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    return df_merged

def prepare_theft_detection_dataset():
    """
    Main function to prepare complete theft detection dataset
    Returns:
        DataFrame ready for theft detection model training
    """
    print("\n=== PREPARING THEFT DETECTION DATASET ===\n")
    
    # Load main consumption data with theft flags
    df_consumption = load_consumption_with_flags()
    if df_consumption is None:
        print("Failed to load consumption data. Aborting.")
        return None
    
    # Convert to long format
    df_long = convert_wide_to_long(df_consumption)
    
    # Merge with features
    df_final = merge_datasets_for_theft_detection(df_long)
    
    print("\n=== DATASET PREPARATION COMPLETE ===\n")
    print(f"Total records: {df_final.shape[0]}")
    print(f"Total features: {df_final.shape[1]}")
    print(f"Theft cases: {df_final[df_final['FLAG']==1].shape[0]}")
    print(f"Normal cases: {df_final[df_final['FLAG']==0].shape[0]}")
    
    return df_final

if __name__ == "__main__":
    # Test the loader
    df = prepare_theft_detection_dataset()
    if df is not None:
        print("\nSample data:")
        print(df.head())
        print("\nColumn names:")
        print(df.columns.tolist())
