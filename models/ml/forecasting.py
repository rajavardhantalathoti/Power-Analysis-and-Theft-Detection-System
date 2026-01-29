
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd
import numpy as np
import pickle
import config

def train_xgboost(X_train, y_train):
    print("Training XGBoost Regressor...")
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
    model.fit(X_train, y_train)
    return model

def save_model(model):
    with open(config.ML_MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"XGBoost model saved to {config.ML_MODEL_PATH}")

if __name__ == "__main__":
    # Dummy training for test
    X = np.random.rand(100, 5)
    y = np.random.rand(100)
    model = train_xgboost(X, y)
    save_model(model)
