
import pandas as pd
import pytest

from src.preprocessing import preprocess_data

from dashboard import state

from dashboard.sidebar import (
    calculate_dataset_signature
)


class MockSessionState(dict):

    def __getattr__(self, name):

        try:

            return self[name]

        except KeyError:

            raise AttributeError(name)

    def __setattr__(self, name, value):

        self[name] = value


@pytest.fixture
def session(monkeypatch):

    mock_state = MockSessionState()

    monkeypatch.setattr(
        state.st,
        "session_state",
        mock_state
    )

    state.initialise_session_state()

    return mock_state


def test_initialise_session_state(session):

    assert session.raw_data is None

    assert session.clean_data is None

    assert session.forecast_result is None

    assert session.data_source == "Upload CSV"

    assert session.navigation_page == "Overview"

    assert session.upload_generation == 0


def test_initialisation_preserves_state(session):

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    state.initialise_session_state()

    assert session.forecast_result == {
        "predicted_consumption_wh": 350.0
    }


def test_clear_forecast_preserves_dataset(
    session,
    sample_data
):

    session.clean_data = preprocess_data(
        sample_data
    )

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    state.clear_forecast()

    assert session.forecast_result is None

    assert session.clean_data is not None


def test_clear_dataset(session, sample_data):

    session.raw_data = sample_data

    session.clean_data = preprocess_data(
        sample_data
    )

    session.dataset_name = "test.csv"

    session.dataset_signature = "test-signature"

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    state.clear_dataset()

    assert session.raw_data is None

    assert session.clean_data is None

    assert session.dataset_name is None

    assert session.dataset_signature is None

    assert session.forecast_result is None


def test_same_dataset_preserves_forecast(
    session,
    sample_data
):

    clean_data = preprocess_data(sample_data)

    state.store_validated_data(
        sample_data,
        clean_data,
        "test.csv",
        "signature-1"
    )

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    state.store_validated_data(
        sample_data,
        clean_data,
        "test.csv",
        "signature-1"
    )

    assert session.forecast_result == {
        "predicted_consumption_wh": 350.0
    }


def test_new_dataset_clears_forecast(
    session,
    sample_data
):

    clean_data = preprocess_data(sample_data)

    state.store_validated_data(
        sample_data,
        clean_data,
        "first.csv",
        "signature-1"
    )

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    new_data = sample_data.copy()

    new_data["Appliances"] += 100

    state.store_validated_data(
        new_data,
        preprocess_data(new_data),
        "second.csv",
        "signature-2"
    )

    assert session.forecast_result is None

    assert session.dataset_name == "second.csv"

    assert session.dataset_signature == (
        "signature-2"
    )

    pd.testing.assert_frame_equal(
        session.clean_data,
        preprocess_data(new_data)
    )


def test_reset_workspace(session, sample_data):

    session.raw_data = sample_data

    session.clean_data = preprocess_data(
        sample_data
    )

    session.data_source = "Use sample data"

    session.navigation_page = (
        "Consumption Analytics"
    )

    session.forecast_result = {
        "predicted_consumption_wh": 350.0
    }

    previous_generation = (
        session.upload_generation
    )

    state.reset_workspace()

    assert session.raw_data is None

    assert session.clean_data is None

    assert session.forecast_result is None

    assert session.data_source == "Upload CSV"

    assert session.navigation_page == "Overview"

    assert session.upload_generation == (
        previous_generation + 1
    )


def test_dataset_signature():

    original = b"date,Appliances\n2026-01-01,100"

    modified = b"date,Appliances\n2026-01-01,200"

    signature = calculate_dataset_signature(
        original,
        "test.csv",
        "Upload CSV"
    )

    same_signature = calculate_dataset_signature(
        original,
        "test.csv",
        "Upload CSV"
    )

    different_content = calculate_dataset_signature(
        modified,
        "test.csv",
        "Upload CSV"
    )

    different_filename = calculate_dataset_signature(
        original,
        "another.csv",
        "Upload CSV"
    )

    different_source = calculate_dataset_signature(
        original,
        "test.csv",
        "Use sample data"
    )

    assert len(signature) == 64

    assert signature == same_signature

    assert signature != different_content

    assert signature != different_filename

    assert signature != different_source
