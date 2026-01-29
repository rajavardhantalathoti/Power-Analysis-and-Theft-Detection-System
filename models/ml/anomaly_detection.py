
from sklearn.ensemble import IsolationForest
import pickle
import numpy as np
import config

def train_isolation_forest(X_train):
    print("Training Isolation Forest...")
    # contamination is the expected proportion of outliers
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X_train)
    return model

def save_model(model):
    with open(config.ISOLATION_FOREST_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"Isolation Forest model saved to {config.ISOLATION_FOREST_PATH}")
