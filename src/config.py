"""Central settings. Change values here (no need to touch the rest of the code)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

KAGGLE_DATASET = "asaniczka/amazon-products-dataset-2023-1-4m-products"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
PRODUCTS_FILE = "amazon_products.csv"
CATEGORIES_FILE = "amazon_categories.csv"

# Spark. If you get "Java heap space", close other programs or lower MAX_PER_CATEGORY.
DRIVER_MEMORY = "4g"
SHUFFLE_PARTITIONS = 16

SEED = 42
# EDA always uses ALL cleaned rows. For model training we cap each category
# so the project runs on a normal laptop and large categories do not dominate.
MAX_PER_CATEGORY = 800
MIN_PER_CATEGORY = 50          # categories with fewer unique titles are not modelled
VOCAB_SIZE = 20000
MIN_DOC_FREQ = 3
NB_SMOOTHING = [0.1, 0.5, 1.0]
LR_MAX_ITER = 20
LR_REG_PARAM = 0.01
