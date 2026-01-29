
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import config
import os

class Autoencoder:
    """
    Autoencoder for anomaly detection using reconstruction error
    """
    def __init__(self, input_dim, encoding_dim=32):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = None
        
    def build_model(self):
        """Build autoencoder architecture"""
        # Encoder
        input_layer = layers.Input(shape=(self.input_dim,))
        encoded = layers.Dense(256, activation='relu')(input_layer)
        encoded = layers.Dropout(0.3)(encoded)
        encoded = layers.Dense(128, activation='relu')(encoded)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(256, activation='relu')(decoded)
        decoded = layers.Dropout(0.3)(decoded)
        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)
        
        # Autoencoder model
        self.model = keras.Model(inputs=input_layer, outputs=decoded)
        self.model.compile(optimizer='adam', loss='mse')
        
        return self.model
    
    def fit(self, X_normal, epochs=30, batch_size=128, validation_split=0.1):
        """
        Train autoencoder on normal data only
        Args:
            X_normal: Normal consumption patterns (FLAG=0)
        """
        print("Training Autoencoder on normal data...")
        
        # Scale data
        X_scaled = self.scaler.fit_transform(X_normal)
        
        # Build and train
        if self.model is None:
            self.build_model()
        
        history = self.model.fit(
            X_scaled, X_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        # Calculate threshold based on reconstruction error
        reconstructed = self.model.predict(X_scaled)
        mse = np.mean(np.square(X_scaled - reconstructed), axis=1)
        self.threshold = np.percentile(mse, 95)  # 95th percentile as threshold
        
        print(f"Anomaly threshold set to: {self.threshold:.6f}")
        
        return history
    
    def predict(self, X):
        """
        Predict anomaly scores (reconstruction error)
        Returns:
            anomaly_scores: Higher scores indicate anomalies
        """
        X_scaled = self.scaler.transform(X)
        reconstructed = self.model.predict(X_scaled)
        mse = np.mean(np.square(X_scaled - reconstructed), axis=1)
        return mse
    
    def predict_binary(self, X):
        """
        Predict binary labels (0=normal, 1=anomaly)
        """
        scores = self.predict(X)
        return (scores > self.threshold).astype(int)
    
    def save(self, filepath):
        """Save autoencoder model and scaler"""
        self.model.save(filepath)
        joblib.dump(self.scaler, filepath.replace('.h5', '_scaler.pkl'))
        joblib.dump(self.threshold, filepath.replace('.h5', '_threshold.pkl'))
    
    def load(self, filepath):
        """Load autoencoder model and scaler"""
        self.model = keras.models.load_model(filepath, compile=False)
        self.scaler = joblib.load(filepath.replace('.h5', '_scaler.pkl'))
        self.threshold = joblib.load(filepath.replace('.h5', '_threshold.pkl'))

def train_isolation_forest(X_normal, contamination=0.1):
    """
    Train Isolation Forest on normal consumption patterns
    Args:
        X_normal: Normal consumption data (FLAG=0)
        contamination: Expected proportion of outliers
    Returns:
        Trained Isolation Forest model
    """
    print("\n=== Training Isolation Forest ===")
    print(f"Training samples: {X_normal.shape[0]}")
    print(f"Contamination rate: {contamination}")
    
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_normal)
    
    # Get anomaly scores
    scores = model.score_samples(X_normal)
    predictions = model.predict(X_normal)
    
    print(f"Anomaly predictions on training: {np.sum(predictions == -1)} out of {len(predictions)}")
    
    # Save model
    os.makedirs(config.THEFT_MODELS_DIR, exist_ok=True)
    joblib.dump(model, config.ANOMALY_MODEL_PATH)
    print(f"Model saved to {config.ANOMALY_MODEL_PATH}")
    
    return model

def train_autoencoder_detector(X_normal, epochs=30):
    """
    Train Autoencoder for anomaly detection
    Args:
        X_normal: Normal consumption data (FLAG=0)
    Returns:
        Trained Autoencoder
    """
    print("\n=== Training Autoencoder ===")
    print(f"Training samples: {X_normal.shape[0]}")
    
    autoencoder = Autoencoder(input_dim=X_normal.shape[1], encoding_dim=32)
    autoencoder.fit(X_normal, epochs=epochs, batch_size=128)
    
    # Save model
    ae_path = os.path.join(config.THEFT_MODELS_DIR, 'autoencoder_anomaly.h5')
    autoencoder.save(ae_path)
    print(f"Autoencoder saved to {ae_path}")
    
    return autoencoder

def evaluate_anomaly_detector(model, X_test, y_test, model_type='isolation_forest'):
    """
    Evaluate anomaly detector on test data
    Args:
        model: Trained anomaly detector
        X_test: Test features
        y_test: Test labels (0=normal, 1=theft)
        model_type: 'isolation_forest' or 'autoencoder'
    """
    print(f"\n=== Evaluating {model_type.upper()} ===")
    
    if model_type == 'isolation_forest':
        # Isolation Forest returns -1 for anomalies, 1 for normal
        predictions = model.predict(X_test)
        y_pred = (predictions == -1).astype(int)  # Convert to 0/1
        scores = -model.score_samples(X_test)  # Negate so higher = more anomalous
    elif model_type == 'autoencoder':
        # Autoencoder returns reconstruction error
        y_pred = model.predict_binary(X_test)
        scores = model.predict(X_test)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC-AUC
    try:
        auc = roc_auc_score(y_test, scores)
        print(f"ROC-AUC Score: {auc:.4f}")
    except:
        print("Could not calculate ROC-AUC (might need binary labels)")
    
    return y_pred, scores

def train_all_anomaly_detectors(df_normal, df_test_X, df_test_y):
    """
    Train all anomaly-based theft detectors
    Args:
        df_normal: DataFrame with normal consumption patterns only
        df_test_X: Test features
        df_test_y: Test labels
    Returns:
        Dictionary of trained models
    """
    print("\n" + "="*60)
    print("TRAINING ANOMALY-BASED THEFT DETECTORS")
    print("="*60 + "\n")
    
    models = {}
    
    # 1. Isolation Forest
    models['isolation_forest'] = train_isolation_forest(df_normal, contamination=0.1)
    
    # Evaluate
    evaluate_anomaly_detector(models['isolation_forest'], df_test_X, df_test_y, 'isolation_forest')
    
    # 2. Autoencoder
    models['autoencoder'] = train_autoencoder_detector(df_normal, epochs=30)
    
    # Evaluate
    evaluate_anomaly_detector(models['autoencoder'], df_test_X, df_test_y, 'autoencoder')
    
    print("\n" + "="*60)
    print("ALL ANOMALY DETECTORS TRAINED SUCCESSFULLY")
    print("="*60 + "\n")
    
    return models

if __name__ == "__main__":
    from pipeline.multi_dataset_loader import prepare_theft_detection_dataset
    from models.theft_detection.supervised_classifier import prepare_features_for_classification
    from sklearn.model_selection import train_test_split
    
    # Prepare dataset
    print("Preparing dataset...")
    df = prepare_theft_detection_dataset()
    
    if df is not None:
        # Prepare features
        X, y, feature_names = prepare_features_for_classification(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Get only normal data for training
        X_train_normal = X_train[y_train == 0]
        
        print(f"Normal training samples: {X_train_normal.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        # Train anomaly detectors
        models = train_all_anomaly_detectors(X_train_normal, X_test, y_test)
