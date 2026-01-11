import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Models
BASELINE_MODEL_PATH = os.path.join(MODELS_DIR, 'baseline_model.pkl')
TRANSFORMER_MODEL_NAME = 'xlm-roberta-base' # Or 'ai4bharat/indic-bert'
TRANSFORMER_SAVE_PATH = os.path.join(MODELS_DIR, 'transformer_model')

# Languages
LANGUAGES = ['en', 'hi', 'te', 'ta']

# Data format
# We expect a CSV with columns: "text", "label", "language"
DATA_FILE = os.path.join(DATA_DIR, 'multilingual_sentiment.csv')
EVAL_RESULTS_FILE = os.path.join(BASE_DIR, 'evaluation_results.json')
