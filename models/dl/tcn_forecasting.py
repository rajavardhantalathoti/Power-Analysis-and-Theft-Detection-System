
import tensorflow as tf
from tensorflow.keras import layers, models, Input
import config_dl

def build_tcn_model(input_shape):
    """
    Builds a Temporal Convolutional Network.
    """
    inputs = Input(shape=input_shape)
    x = inputs
    
    for dilation_rate in config_dl.TCN_DILATIONS:
        x = layers.Conv1D(filters=config_dl.TCN_FILTERS,
                          kernel_size=config_dl.TCN_KERNEL_SIZE,
                          dilation_rate=dilation_rate,
                          padding='causal',
                          activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        
    x = layers.GlobalMaxPooling1D()(x)
    outputs = layers.Dense(config_dl.FORECAST_HORIZON)(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config_dl.LEARNING_RATE),
                  loss="mse", metrics=["mae"])
    return model

if __name__ == "__main__":
    model = build_tcn_model((30, 1))
    model.summary()
