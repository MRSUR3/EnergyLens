
import pandas as pd
import numpy as np

from src.preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.prediction import load_model


def test_feature_shape(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    assert features.shape == (1, 11)


def test_forecast_timestamp(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    expected = pd.Timestamp("2026-06-01 00:00:00")

    assert features.index[0] == expected


def test_lag_features(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    assert features["lag_1"].iloc[0] == 330
    assert features["lag_2"].iloc[0] == 320
    assert features["lag_24"].iloc[0] == 100


def test_calendar_features(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    assert features["hour_of_day"].iloc[0] == 0
    assert features["day_of_week"].iloc[0] == 0
    assert features["month"].iloc[0] == 6
    assert features["is_weekend"].iloc[0] == 0


def test_feature_names_and_order(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    model = load_model()

    assert features.columns.tolist() == list(
        model.feature_names_in_
    )


def test_cyclical_encoding(sample_data):

    clean_data = preprocess_data(sample_data)
    features = create_features(clean_data)

    assert np.isclose(features["hour_sin"].iloc[0], 0)
    assert np.isclose(features["hour_cos"].iloc[0], 1)
    assert np.isclose(features["day_sin"].iloc[0], 0)
    assert np.isclose(features["day_cos"].iloc[0], 1)
