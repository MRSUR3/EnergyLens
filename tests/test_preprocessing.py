
import pytest
import pandas as pd
import numpy as np

from src.preprocessing import preprocess_data


def test_valid_data(sample_data):

    result = preprocess_data(sample_data)

    assert len(result) == 24
    assert isinstance(result.index, pd.DatetimeIndex)
    assert result.index.is_monotonic_increasing


def test_missing_column(sample_data):

    data = sample_data.drop(columns=["Appliances"])

    with pytest.raises(ValueError):
        preprocess_data(data)


def test_insufficient_data(sample_data):

    data = sample_data.head(10)

    with pytest.raises(ValueError):
        preprocess_data(data)


def test_negative_consumption(sample_data):

    sample_data.loc[0, "Appliances"] = -100

    with pytest.raises(ValueError):
        preprocess_data(sample_data)


def test_missing_consumption(sample_data):

    sample_data["Appliances"] = (
        sample_data["Appliances"].astype(float)
    )

    sample_data.loc[0, "Appliances"] = np.nan

    with pytest.raises(ValueError):
        preprocess_data(sample_data)


def test_duplicate_timestamps(sample_data):

    sample_data.loc[1, "date"] = (
        sample_data.loc[0, "date"]
    )

    with pytest.raises(ValueError):
        preprocess_data(sample_data)


def test_missing_hour(sample_data):

    sample_data.loc[12:, "date"] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError):
        preprocess_data(sample_data)


def test_unsorted_data(sample_data):

    data = sample_data.sample(
        frac=1,
        random_state=42
    )

    result = preprocess_data(data)

    assert result.index.is_monotonic_increasing
