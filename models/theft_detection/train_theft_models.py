
"""
Main training script for theft detection models
Orchestrates the complete training pipeline
"""

import numpy as np
import pandas as pd
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import config
from pipeline.multi_dataset_loader import prepare_theft_detection_dataset
from models.theft_detection.supervised_classifier import train_all_theft_classifiers, prepare_features_for_classification
from models.theft_detection.anomaly_detector import train_all_anomaly_detectors
from models.theft_detection.ensemble_theft_model import EnsembleTheftDetector
from sklearn.model_selection import train_test_split

def main():
    """
    Main training pipeline for theft detection
    """
    print("\n" + "="*80)
    print(" "*20 + "THEFT DETECTION TRAINING PIPELINE")
    print("="*80 + "\n")
    
    # Step 1: Prepare dataset
    print("STEP 1: Preparing theft detection dataset...")
    df = prepare_theft_detection_dataset()
    
    if df is None:
        print("ERROR: Failed to prepare dataset. Exiting.")
        return
    
    print(f"\nDataset ready:")
    print(f"  Total records: {df.shape[0]:,}")
    print(f"  Total features: {df.shape[1]}")
    print(f"  Theft cases: {df[df['FLAG']==1].shape[0]:,}")
    print(f"  Normal cases: {df[df['FLAG']==0].shape[0]:,}")
    print(f"  Theft rate: {df['FLAG'].mean()*100:.2f}%")
    
    # Optional: Sample data for faster training (comment out for full training)
    # print("\nSampling data for faster training...")
    # df = df.sample(frac=0.1, random_state=42)
    # print(f"Sampled to {df.shape[0]:,} records")
    
    # Step 2: Train supervised classifiers
    print("\n" + "-"*80)
    print("STEP 2: Training supervised classifiers...")
    print("-"*80 + "\n")
    
    supervised_models = train_all_theft_classifiers(df)
    
    # Step 3: Train anomaly detectors
    print("\n" + "-"*80)
    print("STEP 3: Training anomaly detectors...")
    print("-"*80 + "\n")
    
    # Prepare features for anomaly detection
    X, y, feature_names = prepare_features_for_classification(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Get only normal data for anomaly detector training
    X_train_normal = X_train[y_train == 0]
    
    print(f"Normal training samples for anomaly detection: {X_train_normal.shape[0]:,}")
    
    anomaly_models = train_all_anomaly_detectors(X_train_normal, X_test, y_test)
    
    # Step 4: Create and evaluate ensemble
    print("\n" + "-"*80)
    print("STEP 4: Creating ensemble model...")
    print("-"*80 + "\n")
    
    ensemble = EnsembleTheftDetector()
    
    if ensemble.load_models():
        # Evaluate ensemble
        metrics = ensemble.evaluate(X_test, y_test)
        
        # Save ensemble configuration
        ensemble.save()
        
        print("\n" + "="*80)
        print("TRAINING COMPLETE!")
        print("="*80 + "\n")
        
        print("Trained models:")
        print("  ✓ XGBoost Classifier")
        print("  ✓ Random Forest Classifier")
        print("  ✓ Neural Network Classifier")
        print("  ✓ Isolation Forest (Anomaly Detector)")
        print("  ✓ Autoencoder (Anomaly Detector)")
        print("  ✓ Ensemble Model")
        
        print(f"\nEnsemble Performance:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        print(f"\nModels saved to: {config.THEFT_MODELS_DIR}")
        
    else:
        print("ERROR: Failed to load models for ensemble creation.")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
