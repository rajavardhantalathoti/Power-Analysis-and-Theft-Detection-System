
import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'sgcc_theft_data')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'data.csv')

# Additional Dataset Paths
ENERGY_PROD_PATH = os.path.join(BASE_DIR, 'energy_production_data', 'Energy Production Dataset.csv')
SMART_METER_DIR = os.path.join(BASE_DIR, 'london_smart_meter_data')
SMART_METER_DAILY = os.path.join(SMART_METER_DIR, 'daily_dataset.csv')
HOUSEHOLD_INFO = os.path.join(SMART_METER_DIR, 'informations_households.csv')
WEATHER_DATA = os.path.join(SMART_METER_DIR, 'weather_daily_darksky.csv')

# Output Paths
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PIPELINE_DIR = os.path.join(BASE_DIR, 'pipeline')
EVAL_DIR = os.path.join(BASE_DIR, 'evaluation')

# Processed Data
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed_data.csv')
TRAIN_DATA_PATH = os.path.join(DATA_DIR, 'train.csv')
TEST_DATA_PATH = os.path.join(DATA_DIR, 'test.csv')

# Deep Learning specific processed data
DL_TRAIN_X = os.path.join(DATA_DIR, 'dl_train_x.npy')
DL_TRAIN_Y = os.path.join(DATA_DIR, 'dl_train_y.npy')
DL_TEST_X = os.path.join(DATA_DIR, 'dl_test_x.npy')
DL_TEST_Y = os.path.join(DATA_DIR, 'dl_test_y.npy')

# Theft Detection Data
THEFT_TRAIN_X = os.path.join(DATA_DIR, 'theft_train_x.npy')
THEFT_TRAIN_Y = os.path.join(DATA_DIR, 'theft_train_y.npy')
THEFT_TEST_X = os.path.join(DATA_DIR, 'theft_test_x.npy')
THEFT_TEST_Y = os.path.join(DATA_DIR, 'theft_test_y.npy')

# ML Model Configuration
ML_MODEL_PATH = os.path.join(MODELS_DIR, 'ml', 'xgboost_model.pkl')
ISOLATION_FOREST_PATH = os.path.join(MODELS_DIR, 'ml', 'isolation_forest.pkl')

# Theft Detection Model Paths
THEFT_MODELS_DIR = os.path.join(MODELS_DIR, 'theft_detection')
THEFT_CLASSIFIER_PATH = os.path.join(THEFT_MODELS_DIR, 'theft_classifier.pkl')
THEFT_RF_PATH = os.path.join(THEFT_MODELS_DIR, 'theft_rf.pkl')
THEFT_NN_PATH = os.path.join(THEFT_MODELS_DIR, 'theft_nn.h5')
ANOMALY_MODEL_PATH = os.path.join(THEFT_MODELS_DIR, 'anomaly_model.pkl')
ENSEMBLE_THEFT_PATH = os.path.join(THEFT_MODELS_DIR, 'ensemble_theft.pkl')



# Feature Config
DATE_START = '2014-01-01'
DATE_END = '2016-10-31'
