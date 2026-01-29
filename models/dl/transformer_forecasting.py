
import tensorflow as tf
from tensorflow.keras import layers, models, Input
import config_dl

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Self Attention
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res

def build_transformer_model(input_shape):
    inputs = Input(shape=input_shape)
    x = inputs
    for _ in range(config_dl.TRANSFORMER_LAYERS):
        x = transformer_encoder(x, config_dl.TRANSFORMER_KEY_DIM, 
                                config_dl.TRANSFORMER_HEADS, 
                                config_dl.TRANSFORMER_FF_DIM, 
                                config_dl.TRANSFORMER_DROPOUT)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    outputs = layers.Dense(config_dl.FORECAST_HORIZON)(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config_dl.LEARNING_RATE),
                  loss="mse", metrics=["mae"])
    return model

if __name__ == "__main__":
    model = build_transformer_model((30, 1))
    model.summary()
