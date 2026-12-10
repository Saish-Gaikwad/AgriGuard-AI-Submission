"""Centralized configuration and backend bootstrap for AgriGuard AI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Directory Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
CACHE_DIR = DATA_DIR / "cache"

MODELS_DIR = BASE_DIR / "models"
MODEL_SAVED_DIR = MODELS_DIR / "saved"
DOCS_DIR = BASE_DIR / "docs"
ASSETS_DIR = BASE_DIR / "assets"

for _dir in (
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    CACHE_DIR,
    CACHE_DIR / "keras",
    CACHE_DIR / "matplotlib",
    MODEL_SAVED_DIR,
    DOCS_DIR,
    ASSETS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# Safe cache environment defaults for Keras & Matplotlib
os.environ.setdefault("KERAS_HOME", str((CACHE_DIR / "keras").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str((CACHE_DIR / "matplotlib").resolve()))


def configure_keras_backend() -> str:
    """Select the Keras 3 backend without hard-failing if TensorFlow is unavailable."""
    configured = os.environ.get("KERAS_BACKEND", "").strip().lower()
    if configured in {"tensorflow", "torch", "jax"}:
        return configured
    # Prefer TensorFlow when installed cleanly on the host; otherwise use PyTorch.
    if importlib.util.find_spec("tensorflow") is not None:
        backend = "tensorflow"
    elif importlib.util.find_spec("torch") is not None:
        backend = "torch"
    else:
        backend = "tensorflow"
    os.environ["KERAS_BACKEND"] = backend
    return backend


ACTIVE_KERAS_BACKEND = configure_keras_backend()

# Saved ML Artifacts — Vision Model
MODEL_PATH = MODEL_SAVED_DIR / "agriguard_mobilenetv2.keras"
CHECKPOINT_PATH = MODEL_SAVED_DIR / "agriguard_checkpoint.keras"
MODEL_METADATA_PATH = MODEL_SAVED_DIR / "model_metadata.json"

# Saved ML Artifacts — LSTM Climate Model
LSTM_MODEL_PATH = MODEL_SAVED_DIR / "agriguard_climate_lstm.keras"
LSTM_METADATA_PATH = MODEL_SAVED_DIR / "lstm_metadata.json"
LSTM_SCALER_PATH = MODEL_SAVED_DIR / "climate_lstm_scaler.json"
LSTM_METRICS_PATH = REPORTS_DIR / "lstm_evaluation_metrics.json"
LSTM_TRAINING_CURVES_PATH = REPORTS_DIR / "lstm_training_curves.png"
LSTM_HISTORICAL_CACHE_PATH = CACHE_DIR / "historical_daily_climate.json"

# Report Paths
DATASET_STATS_PATH = REPORTS_DIR / "dataset_statistics.json"
SPLIT_MANIFEST_PATH = PROCESSED_DATA_DIR / "splits.csv"
PLANTDOC_MANIFEST_PATH = PROCESSED_DATA_DIR / "plantdoc_eval.csv"
EVAL_RESULTS_PATH = REPORTS_DIR / "evaluation_metrics.json"
TRAINING_HISTORY_PATH = REPORTS_DIR / "training_history.json"
CONFUSION_MATRIX_IMG_PATH = REPORTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_IMG_PATH = REPORTS_DIR / "training_curves.png"

# Multi-Crop Taxonomy
CROPS = ["Corn", "Pepper Bell", "Potato", "Tomato"]

CLASS_NAMES = [
    "Corn Common Rust",
    "Corn Healthy",
    "Corn Northern Leaf Blight",
    "Pepper Bell Bacterial Spot",
    "Pepper Bell Healthy",
    "Potato Early Blight",
    "Potato Healthy",
    "Potato Late Blight",
    "Tomato Early Blight",
    "Tomato Healthy",
    "Tomato Late Blight",
]

LEGACY_TOMATO_CLASSES = ["Healthy", "Tomato Early Blight"]

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_TAXONOMY = {
    "Corn Common Rust": {
        "crop": "Corn",
        "condition": "Common Rust",
        "pathogen": "Puccinia sorghi",
        "pathogen_type": "Fungal",
        "is_healthy": False,
        "optimal_temp_c": (16.0, 25.0),
        "critical_rh_pct": 88.0,
        "leaf_wetness_threshold_hours": 6.0,
    },
    "Corn Healthy": {
        "crop": "Corn",
        "condition": "Healthy",
        "pathogen": None,
        "pathogen_type": "None",
        "is_healthy": True,
        "optimal_temp_c": (18.0, 30.0),
        "critical_rh_pct": 60.0,
        "leaf_wetness_threshold_hours": 0.0,
    },
    "Corn Northern Leaf Blight": {
        "crop": "Corn",
        "condition": "Northern Leaf Blight",
        "pathogen": "Exserohilum turcicum",
        "pathogen_type": "Fungal",
        "is_healthy": False,
        "optimal_temp_c": (18.0, 27.0),
        "critical_rh_pct": 85.0,
        "leaf_wetness_threshold_hours": 8.0,
    },
    "Pepper Bell Bacterial Spot": {
        "crop": "Pepper Bell",
        "condition": "Bacterial Spot",
        "pathogen": "Xanthomonas campestris pv. vesicatoria",
        "pathogen_type": "Bacterial",
        "is_healthy": False,
        "optimal_temp_c": (24.0, 30.0),
        "critical_rh_pct": 85.0,
        "leaf_wetness_threshold_hours": 4.0,
    },
    "Pepper Bell Healthy": {
        "crop": "Pepper Bell",
        "condition": "Healthy",
        "pathogen": None,
        "pathogen_type": "None",
        "is_healthy": True,
        "optimal_temp_c": (20.0, 28.0),
        "critical_rh_pct": 60.0,
        "leaf_wetness_threshold_hours": 0.0,
    },
    "Potato Early Blight": {
        "crop": "Potato",
        "condition": "Early Blight",
        "pathogen": "Alternaria solani",
        "pathogen_type": "Fungal",
        "is_healthy": False,
        "optimal_temp_c": (24.0, 29.0),
        "critical_rh_pct": 80.0,
        "leaf_wetness_threshold_hours": 6.0,
    },
    "Potato Healthy": {
        "crop": "Potato",
        "condition": "Healthy",
        "pathogen": None,
        "pathogen_type": "None",
        "is_healthy": True,
        "optimal_temp_c": (15.0, 22.0),
        "critical_rh_pct": 60.0,
        "leaf_wetness_threshold_hours": 0.0,
    },
    "Potato Late Blight": {
        "crop": "Potato",
        "condition": "Late Blight",
        "pathogen": "Phytophthora infestans",
        "pathogen_type": "Oomycete / Fungal",
        "is_healthy": False,
        "optimal_temp_c": (15.0, 21.0),
        "critical_rh_pct": 90.0,
        "leaf_wetness_threshold_hours": 10.0,
    },
    "Tomato Early Blight": {
        "crop": "Tomato",
        "condition": "Early Blight",
        "pathogen": "Alternaria solani",
        "pathogen_type": "Fungal",
        "is_healthy": False,
        "optimal_temp_c": (24.0, 29.0),
        "critical_rh_pct": 80.0,
        "leaf_wetness_threshold_hours": 6.0,
    },
    "Tomato Healthy": {
        "crop": "Tomato",
        "condition": "Healthy",
        "pathogen": None,
        "pathogen_type": "None",
        "is_healthy": True,
        "optimal_temp_c": (20.0, 26.0),
        "critical_rh_pct": 60.0,
        "leaf_wetness_threshold_hours": 0.0,
    },
    "Tomato Late Blight": {
        "crop": "Tomato",
        "condition": "Late Blight",
        "pathogen": "Phytophthora infestans",
        "pathogen_type": "Oomycete / Fungal",
        "is_healthy": False,
        "optimal_temp_c": (15.0, 21.0),
        "critical_rh_pct": 90.0,
        "leaf_wetness_threshold_hours": 10.0,
    },
}

CROP_EPIDEMIOLOGY_PROFILES = {
    "Tomato": {
        "name": "Tomato (Solanum lycopersicum)",
        "diseases": ["Early Blight", "Late Blight"],
        "temp_range": (15.0, 32.0),
        "primary_risks": {
            "Early Blight": {"opt_temp": (24.0, 29.0), "min_rh": 80.0, "fungus": "Alternaria solani"},
            "Late Blight": {"opt_temp": (15.0, 21.0), "min_rh": 90.0, "fungus": "Phytophthora infestans"},
        },
    },
    "Potato": {
        "name": "Potato (Solanum tuberosum)",
        "diseases": ["Early Blight", "Late Blight"],
        "temp_range": (12.0, 28.0),
        "primary_risks": {
            "Early Blight": {"opt_temp": (24.0, 29.0), "min_rh": 80.0, "fungus": "Alternaria solani"},
            "Late Blight": {"opt_temp": (15.0, 20.0), "min_rh": 90.0, "fungus": "Phytophthora infestans"},
        },
    },
    "Pepper Bell": {
        "name": "Bell Pepper (Capsicum annuum)",
        "diseases": ["Bacterial Spot"],
        "temp_range": (18.0, 32.0),
        "primary_risks": {
            "Bacterial Spot": {"opt_temp": (24.0, 30.0), "min_rh": 85.0, "fungus": "Xanthomonas campestris"},
        },
    },
    "Corn": {
        "name": "Corn / Maize (Zea mays)",
        "diseases": ["Common Rust", "Northern Leaf Blight"],
        "temp_range": (16.0, 34.0),
        "primary_risks": {
            "Common Rust": {"opt_temp": (16.0, 25.0), "min_rh": 90.0, "fungus": "Puccinia sorghi"},
            "Northern Leaf Blight": {"opt_temp": (18.0, 27.0), "min_rh": 85.0, "fungus": "Exserohilum turcicum"},
        },
    },
}

# Model Hyperparameters & Preprocessing
IMAGE_SIZE = (224, 224)
RANDOM_SEED = 42
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

DEFAULT_BATCH_SIZE = 32
DEFAULT_HEAD_EPOCHS = 6
DEFAULT_FINETUNE_EPOCHS = 6
DEFAULT_HEAD_LR = 1e-3
DEFAULT_FINETUNE_LR = 5e-5
FINETUNE_UNFREEZE_LAYERS = 25
DROPOUT_RATE = 0.30

# LSTM Climate Forecasting Hyperparameters
LSTM_SEQ_LENGTH = 30
LSTM_FORECAST_HORIZON = 7
LSTM_FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "dew_point_depression",
    "roni_anomaly",
    "oni_anomaly",
]
LSTM_TARGETS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
]
LSTM_HIDDEN_UNITS_1 = 64
LSTM_HIDDEN_UNITS_2 = 32
LSTM_EPOCHS = 25
LSTM_BATCH_SIZE = 32
LSTM_LEARNING_RATE = 1e-3

# Inference Guardrails
CONFIDENCE_THRESHOLD = 0.65
STRONG_CONFIDENCE_THRESHOLD = 0.85
MIN_IMAGE_DIMENSION = 64
MAX_UPLOAD_SIZE_MB = 15
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}

# Weather & Climate Endpoints
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

NOAA_RONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt"
NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

API_TIMEOUT_SECONDS = int(os.environ.get("AGRIGUARD_API_TIMEOUT", "12"))
WEATHER_CACHE_TTL_MINUTES = int(os.environ.get("AGRIGUARD_WEATHER_CACHE_MINUTES", "30"))
CLIMATE_CACHE_TTL_HOURS = int(os.environ.get("AGRIGUARD_CLIMATE_CACHE_HOURS", "12"))

DEFAULT_LOCATION = {
    "name": os.environ.get("AGRIGUARD_DEFAULT_CITY", "Nashik"),
    "admin1": "Maharashtra",
    "country": "India",
    "latitude": float(os.environ.get("AGRIGUARD_DEFAULT_LAT", "19.9975")),
    "longitude": float(os.environ.get("AGRIGUARD_DEFAULT_LON", "73.7898")),
    "timezone": "Asia/Kolkata",
}

# Disease Risk Engine (Environmental Favourability Weights)
RISK_WEIGHTS = {
    "relative_humidity": 0.30,
    "temperature": 0.25,
    "rainfall": 0.25,
    "dew_wetness": 0.20,
}

RISK_THRESHOLDS = [
    (0, 30, "Low", "#2E7D32", "#E8F5E9"),
    (31, 60, "Moderate", "#D97706", "#FEF3C7"),
    (61, 80, "High", "#DC2626", "#FEE2E2"),
    (81, 100, "Very High", "#7F1D1D", "#FECACA"),
]
