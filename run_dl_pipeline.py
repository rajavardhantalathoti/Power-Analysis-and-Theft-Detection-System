
import os
import subprocess
import time

def run_command(command):
    print(f"\n[Running] {command}")
    start_time = time.time()
    result = subprocess.run(command, shell=True)
    duration = time.time() - start_time
    print(f"[Finished] {command} (Time: {duration:.2f}s)")
    if result.returncode != 0:
        print(f"[ERROR] Command failed with return code {result.returncode}")
        return False
    return True

def main():
    print("="*60)
    print("STARTING DL PIPELINE & EVALUATION")
    print("="*60)
    
    # 1. DL Preprocessing
    if not run_command("python pipeline/dl_preprocessing.py"):
        return
        
    # 2. Train DL Models
    if not run_command("python models/dl/train_all_dl_models.py"):
        return
        
    # 2.5. Train Theft Detection Models
    if not run_command("python models/theft_detection/train_theft_models.py"):
        return
        
    # 3. Evaluation
    if not run_command("python evaluation/compare_ml_vs_dl.py"):
        return
        
    print("\n" + "="*60)
    print("PIPELINE COMPLETE. STARTING APP...")
    print("="*60 + "\n")
    
    # 4. Run App
    run_command("python app.py")

if __name__ == "__main__":
    main()
