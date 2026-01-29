
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, expr, to_date, lit, when
from pyspark.ml.feature import MinMaxScaler, VectorAssembler
from pyspark.ml import Pipeline
from pyspark.sql.functions import udf
from pyspark.sql.types import FloatType

# ... (inside process_data_spark) ...

    # Handle Nulls
    df_transformed = df_transformed.na.fill(0.0, subset=["Consumption"])

    # --- CLEANING ---
    print("Cleaning data...")
    # Filter out negative values (impossible for consumption)
    # Filter out extreme outliers if necessary (e.g. > 100000) - adjusting based on data analysis
    df_cleaned = df_transformed.filter(col("Consumption") >= 0)
    
    # --- NORMALIZATION ---
    print("Normalizing data (scaling 0-1)...")
    
    # Spark ML requires 'Vector' types for features
    assembler = VectorAssembler(inputCols=["Consumption"], outputCol("consumption_vec"))
    
    # MinMax Scaler
    scaler = MinMaxScaler(inputCol="consumption_vec", outputCol="consumption_scaled")
    
    # Pipeline
    pipeline = Pipeline(stages=[assembler, scaler])
    
    # Fit and Transform
    # Note: Global normalization might be heavy. 
    # For time-series, we often normalize per-consumer or globally. 
    # Here we do global scaling as a standard preprocessing step.
    model = pipeline.fit(df_cleaned)
    df_normalized = model.transform(df_cleaned)
    
    # Extract scaled value back to float for ease of use (optional, but helpful for CSV viewing)
    # The output of MinMaxScaler is a Vector. We need the first element.
    first_element_udf = udf(lambda v: float(v[0]), FloatType())
    df_final = df_normalized.withColumn("Consumption_Scaled", first_element_udf(col("consumption_scaled"))) \
                            .drop("consumption_vec", "consumption_scaled") # Cleanup temp cols

    
    # Sort (Optional, might be expensive in Spark, usually done at collection time or windowing)
    # df_transformed = df_transformed.orderBy("CONS_NO", "Date")
    
    print("Saving processed data...")
    # Save as Parquet for efficiency, or CSV if user wants to inspect easily
    # We use overwrite mode
    output_path = os.path.join(config.DATA_DIR, "processed_data_spark")
    df_transformed.write.mode("overwrite").parquet(output_path)
    
    print(f"Spark processing complete. Data saved to {output_path}")
    spark.stop()

if __name__ == "__main__":
    process_data_spark()
