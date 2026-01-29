import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, expr, to_date
from pyspark.sql.types import FloatType

# Add project root to path for configs
project_root = os.path.abspath(os.getcwd())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import config
import config_spark

def run_pipeline():
    print("-------------------------------------------------")
    print("Starting Spark Data Processing Pipeline")
    print("-------------------------------------------------")

    # 1. Initialize Spark
    print("Initializing Spark Session...")
    spark = SparkSession.builder \
        .appName("Spark_Processing_Pipeline") \
        .master(config_spark.MASTER) \
        .config("spark.driver.memory", config_spark.MEMORY) \
        .getOrCreate()
    
    # Set legacy policy and other stability settings
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")
    
    print(f"Spark Session Active: {spark.version}")

    try:
        # 2. Load Data
        print(f"Loading raw data from: {config.RAW_DATA_PATH}")
        df_raw = spark.read.option("header", "true").option("inferSchema", "true").csv(config.RAW_DATA_PATH)
        
        # 3. Transformation (Wide to Long)
        id_vars = ['CONS_NO', 'FLAG']
        date_cols = [c for c in df_raw.columns if c not in id_vars]
        stack_expr = f"stack({len(date_cols)}, " + ", ".join([f"'{c}', `{c}`" for c in date_cols]) + ") as (Date, Consumption)"
        
        print("Transforming data format (Wide to Long)...")
        df_long = df_raw.select("CONS_NO", "FLAG", expr(stack_expr))

        # 4. Cleaning and Casting
        print("Cleaning and casting data types...")
        df_final = df_long \
            .withColumn("Date", to_date(col("Date"), "yyyy/M/d")) \
            .withColumn("Consumption", col("Consumption").cast(FloatType())) \
            .na.fill(0.0)

        # 5. Saving (Workaround for Windows/winutils)
        output_path = os.path.join(config.DATA_DIR, "processed_data_spark_demo")
        print(f"Saving to Parquet (via Pandas) at: {output_path}")
        
        # Convert small sample to Pandas to avoid winutils.exe requirement on Windows
        pdf = df_final.limit(1000).toPandas()
        
        # Ensure output directory exists
        if not os.path.exists(output_path):
            os.makedirs(output_path)
            
        # Save as Parquet using pandas (requires pyarrow or fastparquet)
        # Fallback to CSV if parquet fails in pandas
        try:
            parquet_file = os.path.join(output_path, "data.parquet")
            pdf.to_parquet(parquet_file, index=False)
        except Exception as pe:
            print(f"Parquet save failed ({pe}), falling back to CSV...")
            pdf.to_csv(os.path.join(output_path, "data.csv"), index=False)
        
        print("SUCCESS: Processed data is ready for AI Training.")

    except Exception as e:
        print(f"ERROR: {str(e)}")
    finally:
        print("Stopping Spark Session...")
        spark.stop()

if __name__ == "__main__":
    run_pipeline()
