
import os
import sys

def main():
    print("Starting Power Analysis Demo...")
    
    # 1. Pipeline
    print("\n[Step 1] Running Data Pipeline (Spark)...")
    # Using Spark for transformation
    # os.system("python -m pipeline.spark_transform")
    print("Skipping Spark step (using Pandas fallback)...")
    
    # 2. DL Preprocessing
    print("\n[Step 2] Preparing DL Data...")
    os.system("python -m pipeline.dl_preprocessing")

    # 2.5 Theft Detection Training
    print("\n[Step 2.5] Training Theft Detection Models...")
    os.system("python -m models.theft_detection.train_theft_models")
    
    # 3. Training (Short run)
    print("\n[Step 3] Training Forecasting Models...")
    # Note: Training all might take too long for a 'demo', but this calls the script
    os.system("python -m models.dl.train_all_dl_models")
    
    # 4. Evaluation
    print("\n[Step 4] Generating Report...")
    os.system("python -m evaluation.compare_ml_vs_dl")
    
    # 5. App
    print("\n[Step 5] Pipeline Complete. Ready to start App.")
    print("Run 'python app.py' to start server.")
    # os.system("python app.py")

if __name__ == "__main__":
    main()
