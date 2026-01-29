
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np
import tensorflow as tf
import config
import config_dl
from models.dl.lstm_forecasting import build_lstm_model
from models.dl.transformer_forecasting import build_transformer_model
from models.dl.tcn_forecasting import build_tcn_model
from models.dl.vae_anomaly import build_vae_model

def train_all():
    print("Loading data...")
    try:
        X = np.load(config.DL_TRAIN_X)
        y = np.load(config.DL_TRAIN_Y)
        input_shape = (X.shape[1], X.shape[2])
    except FileNotFoundError:
        print("Processed DL data not found. Please run pipeline first.")
        return

    print(f"Data shape: {X.shape}")

    # 1. Train LSTM
    print("Training LSTM...")
    lstm = build_lstm_model(input_shape)
    lstm.fit(X, y, epochs=config_dl.EPOCHS, batch_size=config_dl.BATCH_SIZE, validation_split=config_dl.VALIDATION_SPLIT, verbose=config_dl.VERBOSE)
    lstm.save(f"{config.MODELS_DIR}/dl/lstm_model.h5")

    # 2. Train Transformer
    print("Training Transformer...")
    transformer = build_transformer_model(input_shape)
    transformer.fit(X, y, epochs=config_dl.EPOCHS, batch_size=config_dl.BATCH_SIZE, validation_split=config_dl.VALIDATION_SPLIT, verbose=config_dl.VERBOSE)
    transformer.save(f"{config.MODELS_DIR}/dl/transformer_model.h5")

    # 3. Train TCN
    print("Training TCN...")
    tcn = build_tcn_model(input_shape)
    tcn.fit(X, y, epochs=config_dl.EPOCHS, batch_size=config_dl.BATCH_SIZE, validation_split=config_dl.VALIDATION_SPLIT, verbose=config_dl.VERBOSE)
    tcn.save(f"{config.MODELS_DIR}/dl/tcn_model.h5")

    # 4. Train VAE (Anomaly Detection) - unsupervised, trains on X to reconstruct X
    print("Training VAE...")
    # VAE expects X as both input and target (reconstruction) -> actually VAE wrapper handles loss internally
    # We pass X as target just to satisfy keras fit API, but custom loss ignores it or uses it
    vae = build_vae_model(input_shape)
    # Note: VAE custom model requires compile before fit, which is done in build function or here
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config_dl.LEARNING_RATE))
    vae.fit(X, X, epochs=config_dl.EPOCHS, batch_size=config_dl.BATCH_SIZE, verbose=config_dl.VERBOSE) 
    # Saving VAE is a bit trickier due to custom layer, we'll save weights
    vae.save_weights(f"{config.MODELS_DIR}/dl/vae_weights")

    print("All models trained and saved.")

if __name__ == "__main__":
    train_all()
