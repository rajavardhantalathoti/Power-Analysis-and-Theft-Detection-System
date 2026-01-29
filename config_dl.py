
# Deep Learning Configuration

# Training Parameters
BATCH_SIZE = 64
EPOCHS = 100  # Increased for better accuracy
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
VERBOSE = 1

# Windowing for Time Series
WINDOW_SIZE = 30  # Past 30 days to predict next
FORECAST_HORIZON = 1

# Model Architecture Parameters
# LSTM
LSTM_UNITS = 256  # Increased from 128
LSTM_DROPOUT = 0.3

# Transformer
TRANSFORMER_HEADS = 8  # Increased from 4
TRANSFORMER_KEY_DIM = 128  # Increased from 64
TRANSFORMER_FF_DIM = 256  # Increased from 128
TRANSFORMER_LAYERS = 4  # Increased from 2
TRANSFORMER_DROPOUT = 0.2

# TCN (Temporal Convolutional Network)
TCN_FILTERS = 128  # Increased from 64
TCN_KERNEL_SIZE = 5  # Increased from 3
TCN_DILATIONS = [1, 2, 4, 8, 16]  # Added deeper dilation

# VAE (Variational Autoencoder)
VAE_LATENT_DIM = 16  # Increased from 8
VAE_INTERMEDIATE_DIM = 128  # Increased from 64


# Theft Detection Configuration
THEFT_EPOCHS = 30  # Increased for better accuracy
THEFT_BATCH_SIZE = 128
THEFT_THRESHOLD = 0.5  # Probability threshold for theft classification
THEFT_CLASS_WEIGHT = {0: 1.0, 1: 5.0}  # Weight for imbalanced classes
THEFT_TEST_SIZE = 0.2

