
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
import config_dl

def build_lstm_model(input_shape):
    """
    Builds a standard LSTM model.
    """
    model = Sequential([
        Input(shape=input_shape),
        LSTM(config_dl.LSTM_UNITS, return_sequences=True),
        Dropout(config_dl.LSTM_DROPOUT),
        LSTM(config_dl.LSTM_UNITS // 2, return_sequences=False),
        Dropout(config_dl.LSTM_DROPOUT),
        Dense(64, activation='relu'),
        Dense(config_dl.FORECAST_HORIZON)
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config_dl.LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model

if __name__ == "__main__":
    model = build_lstm_model((30, 1))
    model.summary()
