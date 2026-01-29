
import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import config

class EnsembleTheftDetector:
    """
    Ensemble model combining supervised and unsupervised theft detectors
    Uses weighted voting to make final predictions
    """
    def __init__(self):
        self.models = {}
        self.weights = {
            'xgboost': 0.30,
            'random_forest': 0.25,
            'neural_network': 0.25,
            'isolation_forest': 0.10,
            'autoencoder': 0.10
        }
        self.threshold = 0.5
        
    def load_models(self):
        """Load all trained theft detection models"""
        print("Loading theft detection models...")
        
        try:
            # Load supervised models
            self.models['xgboost'] = joblib.load(config.THEFT_CLASSIFIER_PATH)
            print("  ✓ XGBoost loaded")
            
            self.models['random_forest'] = joblib.load(config.THEFT_RF_PATH)
            print("  ✓ Random Forest loaded")
            
            self.models['neural_network'] = tf.keras.models.load_model(config.THEFT_NN_PATH, compile=False)
            self.models['nn_scaler'] = joblib.load(config.THEFT_NN_PATH.replace('.h5', '_scaler.pkl'))
            print("  ✓ Neural Network loaded")
            
            # Load anomaly detectors
            self.models['isolation_forest'] = joblib.load(config.ANOMALY_MODEL_PATH)
            print("  ✓ Isolation Forest loaded")
            
            # Load autoencoder
            from models.theft_detection.anomaly_detector import Autoencoder
            ae_path = config.ANOMALY_MODEL_PATH.replace('anomaly_model.pkl', 'autoencoder_anomaly.h5')
            self.models['autoencoder'] = Autoencoder(input_dim=19)  # Will be loaded
            self.models['autoencoder'].load(ae_path)
            print("  ✓ Autoencoder loaded")
            
            print("All models loaded successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def predict_proba(self, X):
        """
        Predict theft probability using ensemble voting
        Args:
            X: Feature matrix
        Returns:
            Theft probabilities (0-1)
        """
        predictions = {}
        
        # Supervised models - return probabilities
        predictions['xgboost'] = self.models['xgboost'].predict_proba(X)[:, 1]
        predictions['random_forest'] = self.models['random_forest'].predict_proba(X)[:, 1]
        
        # Neural network
        X_scaled = self.models['nn_scaler'].transform(X)
        predictions['neural_network'] = self.models['neural_network'].predict(X_scaled).flatten()
        
        # Isolation Forest - convert anomaly scores to probabilities
        if_scores = -self.models['isolation_forest'].score_samples(X)
        predictions['isolation_forest'] = self._normalize_scores(if_scores)
        
        # Autoencoder - convert reconstruction error to probabilities
        ae_scores = self.models['autoencoder'].predict(X)
        predictions['autoencoder'] = self._normalize_scores(ae_scores)
        
        # Weighted ensemble
        ensemble_proba = np.zeros(len(X))
        for model_name, weight in self.weights.items():
            ensemble_proba += weight * predictions[model_name]
        
        return ensemble_proba, predictions
    
    def predict(self, X):
        """
        Predict binary labels (0=normal, 1=theft)
        Args:
            X: Feature matrix
        Returns:
            Binary predictions
        """
        proba, _ = self.predict_proba(X)
        return (proba > self.threshold).astype(int)
    
    def _normalize_scores(self, scores):
        """Normalize anomaly scores to 0-1 range"""
        min_score = np.min(scores)
        max_score = np.max(scores)
        if max_score - min_score == 0:
            return np.zeros_like(scores)
        return (scores - min_score) / (max_score - min_score)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate ensemble model on test data
        Args:
            X_test: Test features
            y_test: Test labels
        Returns:
            Dictionary with metrics
        """
        print("\n" + "="*60)
        print("EVALUATING ENSEMBLE THEFT DETECTOR")
        print("="*60 + "\n")
        
        # Get predictions
        y_pred_proba, individual_preds = self.predict_proba(X_test)
        y_pred = (y_pred_proba > self.threshold).astype(int)
        
        # Calculate metrics
        print("Ensemble Classification Report:")
        print(classification_report(y_test, y_pred))
        
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {auc:.4f}")
        
        # Individual model performance
        print("\nIndividual Model Contributions:")
        for model_name, preds in individual_preds.items():
            model_binary = (preds > 0.5).astype(int)
            model_acc = accuracy_score(y_test, model_binary)
            print(f"  {model_name:20s}: Accuracy={model_acc:.4f}, Weight={self.weights[model_name]:.2f}")
        
        metrics = {
            'accuracy': accuracy,
            'roc_auc': auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'individual_predictions': individual_preds
        }
        
        return metrics
    
    def save(self, filepath=None):
        """Save ensemble configuration"""
        if filepath is None:
            filepath = config.ENSEMBLE_THEFT_PATH
        
        ensemble_config = {
            'weights': self.weights,
            'threshold': self.threshold
        }
        joblib.dump(ensemble_config, filepath)
        print(f"Ensemble configuration saved to {filepath}")
    
    def load(self, filepath=None):
        """Load ensemble configuration"""
        if filepath is None:
            filepath = config.ENSEMBLE_THEFT_PATH
        
        try:
            ensemble_config = joblib.load(filepath)
            self.weights = ensemble_config['weights']
            self.threshold = ensemble_config['threshold']
            print("Ensemble configuration loaded")
        except:
            print("Using default ensemble configuration")

def detect_theft_for_consumer(consumer_id, consumption_data, ensemble_model):
    """
    Detect theft for a specific consumer
    Args:
        consumer_id: Consumer identifier
        consumption_data: DataFrame or feature vector
        ensemble_model: Trained EnsembleTheftDetector
    Returns:
        Dictionary with theft detection results
    """
    # This will be implemented with the actual pipeline
    # For now, placeholder
    pass

if __name__ == "__main__":
    # Test ensemble model
    import numpy as np
    
    print("Testing Ensemble Theft Detector...")
    
    # Create ensemble
    ensemble = EnsembleTheftDetector()
    
    # Load models
    if ensemble.load_models():
        # Load test data
        try:
            X_test = np.load(config.THEFT_TEST_X)
            y_test = np.load(config.THEFT_TEST_Y)
            
            print(f"\nTest data: {X_test.shape[0]} samples")
            
            # Evaluate
            metrics = ensemble.evaluate(X_test, y_test)
            
            # Save ensemble
            ensemble.save()
            
        except FileNotFoundError:
            print("Test data not found. Please train models first.")
    else:
        print("Failed to load models. Please train models first.")
