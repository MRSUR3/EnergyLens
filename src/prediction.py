
import hashlib
import io

import joblib
import numpy as np

from pathlib import Path
from functools import lru_cache

from src import model_integrity
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "random_forest_model.joblib"
)


MODEL_MANIFEST_KEY = "models/random_forest_model.joblib"


def _model_signature(path):
    """Identify ordinary filesystem changes to the bundled model."""
    path = Path(path).resolve()
    info = path.stat()
    return (
        str(path),
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns
    )


@lru_cache(maxsize=1)
def _load_verified_model(signature, expected_hash):
    """Verify the exact bytes before deserialising the trusted artifact."""
    path = Path(signature[0])
    model_bytes = path.read_bytes()

    if hashlib.sha256(model_bytes).hexdigest() != expected_hash:
        raise ValueError(
            f"Integrity verification failed: {path.name}"
        )

    if _model_signature(path) != signature:
        raise ValueError(
            "Model file changed during loading. Please retry."
        )

    return joblib.load(io.BytesIO(model_bytes))


def load_model():
    """Load the approved model, reusing it while the release is unchanged."""
    manifest = model_integrity.read_integrity_manifest()
    expected_hash = manifest["files"][MODEL_MANIFEST_KEY]

    if not isinstance(expected_hash, str):
        raise ValueError("Invalid model hash in integrity manifest.")

    signature = _model_signature(MODEL_PATH)
    return _load_verified_model(signature, expected_hash)


# Preserve public cache controls used by tests and diagnostic scripts.
load_model.cache_clear = _load_verified_model.cache_clear
load_model.cache_info = _load_verified_model.cache_info
load_model.cache_parameters = _load_verified_model.cache_parameters


def predict_consumption(raw_data):

    # 1. Preprocess historical data
    clean_data = preprocess_data(raw_data)

    # 2. Generate features
    features = create_features(clean_data)

    # 3. Load trained model
    model = load_model()

    # 4. Verify feature compatibility
    expected_features = list(model.feature_names_in_)

    if features.columns.tolist() != expected_features:
        raise ValueError(
            "Generated features do not match model features."
        )

    # 5. Generate prediction
    prediction = float(model.predict(features)[0])

    # 6. Validate prediction
    if not np.isfinite(prediction) or prediction < 0:
        raise ValueError(
            "Model returned an invalid prediction."
        )

    # 7. Construct forecast result
    result = {
        "forecast_timestamp": features.index[0],
        "predicted_consumption_wh": prediction,
        "last_observed_consumption_wh": float(
            clean_data["Appliances"].iloc[-1]
        ),
        "historical_observations": len(clean_data),
        "features": features.iloc[0].to_dict()
    }

    return result
