
from pathlib import Path


# Project directories

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

MODEL_DIR = BASE_DIR / "models"

EVALUATION_DIR = BASE_DIR / "evaluation"

ASSETS_DIR = BASE_DIR / "assets"


# Application information

APP_NAME = "EnergyLens"

APP_VERSION = "1.0.0"

MODEL_NAME = "Optimised Random Forest"


# Forecast configuration

FORECAST_HORIZON_HOURS = 1

MIN_HISTORY_HOURS = 24

RECOMMENDED_HISTORY_HOURS = 168

ENERGY_UNIT = "Wh"


# Input configuration

REQUIRED_COLUMNS = [
    "date",
    "Appliances"
]

MAX_FILE_SIZE_MB = 10

MAX_FILE_SIZE_BYTES = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

MAX_CONSUMPTION_WH = 1_000_000_000


# File paths

MODEL_PATH = (
    MODEL_DIR / "random_forest_model.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "metadata.json"
)

FEATURE_NAMES_PATH = (
    MODEL_DIR / "feature_names.joblib"
)

SAMPLE_DATA_PATH = (
    DATA_DIR / "sample_consumption.csv"
)

TRAINING_RANGE_PATH = (
    EVALUATION_DIR / "training_range.json"
)

EVALUATION_SUMMARY_PATH = (
    EVALUATION_DIR / "evaluation_summary.json"
)
