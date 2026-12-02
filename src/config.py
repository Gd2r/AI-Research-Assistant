import os

# Project Root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
INDEX_PATH = os.path.join(BASE_DIR, 'faiss_index.bin')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FINE_TUNED_MODEL_DIR = os.path.join(MODELS_DIR, 'fine_tuned_model')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Model Configuration
MODEL_NAME = 'all-MiniLM-L6-v2'
EMBEDDING_DIMENSION = 384

# Processing Configuration
# all-MiniLM-L6-v2 truncates its input at 256 word-pieces. Measured on the benchmark
# corpus, a 150-word chunk is 222 word-pieces at the median and 80% of chunks fit
# entirely (the old 500-word chunks lost most of their text).
CHUNK_SIZE = 150

# Reproducibility
SEED = 42
