
import pandas as pd
import numpy as np
import config

def clean_and_transform(df):
    """
    Transforms the wide-format dataframe (dates as columns) to a long format.
    Handles missing values and converts types.
    """
    print("Transforming data...")
    
    # 1. Melt the dataframe
    # ID vars are CONS_NO and FLAG (and possibly others if they exist)
    # The rest are date columns
    id_vars = ['CONS_NO', 'FLAG']
    
    # Filter out columns that are clearly not dates or IDs if any, 
    # but based on dataset inspection, after ID vars, rest are dates.
    date_cols = [c for c in df.columns if c not in id_vars]
    
    print(f"Melting data with {len(date_cols)} date columns...")
    df_long = df.melt(id_vars=id_vars, var_name='Date', value_name='Consumption')
    
    # 2. Convert Date to datetime
    df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')
    
    # 3. Sort by Consumer and Date
    df_long = df_long.sort_values(by=['CONS_NO', 'Date'])
    
    # 4. Handle Missing Values / Formatting errors
    # Convert Consumption to numeric, forcing errors to NaNs
    df_long['Consumption'] = pd.to_numeric(df_long['Consumption'], errors='coerce')
    
    # Drop rows where Date parsing failed
    df_long = df_long.dropna(subset=['Date'])
    
    print("Handling missing consumption values...")
    # Simple interpolation for missing values within a consumer's series
    # or fill with 0 if mostly 0s. 
    # Given electricity data usually has 0s, but NaNs might mean missing reading.
    # We will fill NaNs with 0 for now as a robust baseline.
    df_long['Consumption'] = df_long['Consumption'].fillna(0)
    
    print(f"Transformed data shape: {df_long.shape}")
    return df_long

def feature_engineering(df_long):
    """
    Adds basic time-series features.
    """
    print("Adding features...")
    df_long['Day'] = df_long['Date'].dt.day
    df_long['Month'] = df_long['Date'].dt.month
    df_long['Year'] = df_long['Date'].dt.year
    df_long['Weekday'] = df_long['Date'].dt.weekday
    return df_long

if __name__ == "__main__":
    from pipeline.extract import load_raw_data
    # Load a small sample to test
    df = load_raw_data(nrows=100) 
    df_transformed = clean_and_transform(df)
    df_final = feature_engineering(df_transformed)
    print(df_final.head())
    print(df_final.info())
