
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import config
import config_dl
import os

def prepare_features_for_classification(df):
    """
    Prepare feature matrix X and target vector y for classification
    Args:
        df: DataFrame with all features and FLAG column
    Returns:
        X: Feature matrix, y: Target vector, feature_names: List of feature names
    """
    print("Preparing features for classification...")
    
    # Select numerical features
    feature_cols = [
        'Consumption', 'month', 'day_of_week', 'day_of_month', 'quarter', 'is_weekend',
        'mean_consumption', 'median_consumption', 'std_consumption', 
        'min_consumption', 'max_consumption', 'q1_consumption', 'q3_consumption',
        'consumption_range', 'coefficient_variation', 'iqr',
        'rolling_mean_7d', 'rolling_std_7d', 'consumption_deviation'
    ]
    
    # Filter columns that exist in df
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Handle missing values
    df_clean = df[feature_cols + ['FLAG']].copy()
    df_clean = df_clean.fillna(0)
    df_clean = df_clean.replace([np.inf, -np.inf], 0)
    
    X = df_clean[feature_cols].values
    y = df_clean['FLAG'].values
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")
    
    return X, y, feature_cols

def train_xgboost_classifier(X_train, y_train, X_test, y_test):
    """
    Train XGBoost classifier for theft detection
    """
    print("\n=== Training XGBoost Classifier ===")
    
    # Calculate scale_pos_weight for imbalanced data
    num_negative = np.sum(y_train == 0)
    num_positive = np.sum(y_train == 1)
    scale_pos_weight = num_negative / (num_positive + 1e-6)
    
    print(f"Scale pos weight: {scale_pos_weight:.2f}")
    
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=300, # Increased for better accuracy
        learning_rate=0.05, # Slightly lower learning rate for more estimators
        max_depth=8, # Deeper trees
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='auc'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nXGBoost Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    # Save model
    os.makedirs(config.THEFT_MODELS_DIR, exist_ok=True)
    joblib.dump(model, config.THEFT_CLASSIFIER_PATH)
    print(f"Model saved to {config.THEFT_CLASSIFIER_PATH}")
    
    return model

def train_random_forest_classifier(X_train, y_train, X_test, y_test):
    """
    Train Random Forest classifier for theft detection
    """
    print("\n=== Training Random Forest Classifier ===")
    
    model = RandomForestClassifier(
        n_estimators=300, # Increased for better accuracy
        max_depth=15, # Increased complexity
        min_samples_split=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    # Save model
    joblib.dump(model, config.THEFT_RF_PATH)
    print(f"Model saved to {config.THEFT_RF_PATH}")
    
    return model

def build_neural_network(input_dim):
    """
    Build neural network for theft classification
    """
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_dim=input_dim),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    return model

def train_neural_network_classifier(X_train, y_train, X_test, y_test):
    """
    Train Neural Network classifier for theft detection
    """
    print("\n=== Training Neural Network Classifier ===")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Build model
    model = build_neural_network(X_train.shape[1])
    
    # Calculate class weights
    num_negative = np.sum(y_train == 0)
    num_positive = np.sum(y_train == 1)
    class_weight = {0: 1.0, 1: num_negative / (num_positive + 1e-6)}
    
    print(f"Class weights: {class_weight}")
    
    # Train
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_test_scaled, y_test),
        epochs=config_dl.THEFT_EPOCHS,
        batch_size=config_dl.THEFT_BATCH_SIZE,
        class_weight=class_weight,
        verbose=1
    )
    
    # Evaluate
    y_pred_proba = model.predict(X_test_scaled).flatten()
    y_pred = (y_pred_proba > config_dl.THEFT_THRESHOLD).astype(int)
    
    print("\nNeural Network Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    # Save model and scaler
    model.save(config.THEFT_NN_PATH)
    joblib.dump(scaler, config.THEFT_NN_PATH.replace('.h5', '_scaler.pkl'))
    print(f"Model saved to {config.THEFT_NN_PATH}")
    
    return model, scaler

def train_all_theft_classifiers(df):
    """
    Train all supervised theft classifiers
    Args:
        df: DataFrame with features and FLAG column
    Returns:
        Dictionary of trained models
    """
    print("\n" + "="*60)
    print("TRAINING SUPERVISED THEFT CLASSIFIERS")
    print("="*60 + "\n")
    
    # Prepare features
    X, y, feature_names = prepare_features_for_classification(df)
    
    # Split data
    print(f"\nSplitting data (test size: {config_dl.THEFT_TEST_SIZE})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config_dl.THEFT_TEST_SIZE, random_state=42, stratify=y
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Save test data for later evaluation
    os.makedirs(config.DATA_DIR, exist_ok=True)
    np.save(config.THEFT_TEST_X, X_test)
    np.save(config.THEFT_TEST_Y, y_test)
    print(f"Test data saved for evaluation")
    
    # Train models
    models = {}
    
    # 1. XGBoost
    if os.path.exists(config.THEFT_CLASSIFIER_PATH):
        print(f"Skipping XGBoost (already trained at {config.THEFT_CLASSIFIER_PATH})")
        models['xgboost'] = joblib.load(config.THEFT_CLASSIFIER_PATH)
    else:
        models['xgboost'] = train_xgboost_classifier(X_train, y_train, X_test, y_test)
    
    # 2. Random Forest
    if os.path.exists(config.THEFT_RF_PATH):
        print(f"Skipping Random Forest (already trained at {config.THEFT_RF_PATH})")
        models['random_forest'] = joblib.load(config.THEFT_RF_PATH)
    else:
        models['random_forest'] = train_random_forest_classifier(X_train, y_train, X_test, y_test)
    
    # 3. Neural Network
    if os.path.exists(config.THEFT_NN_PATH):
        # We always retrain NN if config changed, but here we want speed.
        # However, checking existence might skip it if we just reduced epochs.
        # So we force retrain NN if we want to apply new epochs? 
        # Actually user wants "run project train".
        # If I reduced epochs, I SHOULD retrain NN to use the new setting? 
        # Or if I want to save time, I should assume if it exists it's good?
        # But the previous run was killed/incompelte (actually I am about to kill it).
        # So likely the file DOES NOT exist or is partial? Keras saves at end.
        # So it probably doesn't exist.
        pass
    
    # We will just train NN (it will overwrite if exists, but likely doesn't exist yet)
    models['neural_network'], models['scaler'] = train_neural_network_classifier(
        X_train, y_train, X_test, y_test
    )
    
    print("\n" + "="*60)
    print("ALL SUPERVISED CLASSIFIERS TRAINED SUCCESSFULLY")
    print("="*60 + "\n")
    
    return models

if __name__ == "__main__":
    from pipeline.multi_dataset_loader import prepare_theft_detection_dataset
    
    # Prepare dataset
    df = prepare_theft_detection_dataset()
    
    if df is not None:
        # Sample data for faster training (optional)
        # df = df.sample(frac=0.1, random_state=42)
        
        # Train classifiers
        models = train_all_theft_classifiers(df)
