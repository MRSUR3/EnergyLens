
import pytest
import numpy as np
import pandas as pd

from src.prediction import load_model
from src.prediction import predict_consumption


def test_model_loading():

    model = load_model()

    assert model is not None
    assert model.n_features_in_ == 11


def test_valid_prediction(sample_data):

    result = predict_consumption(sample_data)

    prediction = result["predicted_consumption_wh"]

    assert isinstance(prediction, float)
    assert np.isfinite(prediction)
    assert prediction >= 0


def test_prediction_timestamp(sample_data):

    result = predict_consumption(sample_data)

    assert result["forecast_timestamp"] == pd.Timestamp(
        "2026-06-01 00:00:00"
    )


def test_prediction_reproducibility(sample_data):

    result_1 = predict_consumption(sample_data)
    result_2 = predict_consumption(sample_data)

    assert np.isclose(
        result_1["predicted_consumption_wh"],
        result_2["predicted_consumption_wh"]
    )


def test_invalid_prediction_input(sample_data):

    with pytest.raises(ValueError):
        predict_consumption(sample_data.head(5))


def test_prediction_result_structure(sample_data):

    result = predict_consumption(sample_data)

    expected_keys = {
        "forecast_timestamp",
        "predicted_consumption_wh",
        "last_observed_consumption_wh",
        "historical_observations",
        "features"
    }

    assert expected_keys == set(result.keys())

    assert result["historical_observations"] == 24

    assert result["last_observed_consumption_wh"] == 330

    assert len(result["features"]) == 11
