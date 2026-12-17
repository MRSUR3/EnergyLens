
import numpy as np
import pandas as pd
import pytest

from unittest.mock import Mock

import dashboard.cache as cache
import dashboard.state as state

from src.analytics import calculate_all_analytics


class MockSessionState(dict):

    def __getattr__(self, name):

        try:

            return self[name]

        except KeyError:

            raise AttributeError(name) from None

    def __setattr__(self, name, value):

        self[name] = value


@pytest.fixture
def session(monkeypatch):

    mock_state = MockSessionState()

    monkeypatch.setattr(
        cache.st,
        "session_state",
        mock_state
    )

    state.initialise_session_state()

    return mock_state


@pytest.fixture
def valid_data():

    return pd.DataFrame(
        {
            "Appliances": np.arange(
                100,
                340,
                10,
                dtype=float
            )
        },
        index=pd.date_range(
            "2026-01-01",
            periods=24,
            freq="h",
            name="date"
        )
    )


# ==========================================
# ANALYTICS TESTS
# ==========================================

def test_calculate_all_analytics(valid_data):

    result = calculate_all_analytics(valid_data)

    expected_keys = {
        "summary",
        "daily",
        "hourly",
        "heatmap",
        "comparison",
        "insights"
    }

    assert set(result.keys()) == expected_keys


def test_analytics_cache_initialisation(session):

    assert session.analytics_result is None

    assert session.analytics_signature is None


def test_analytics_cache_miss(
    session,
    valid_data
):

    session.clean_data = valid_data

    session.dataset_signature = "dataset-a"

    result = cache.get_session_analytics()

    assert result is not None

    assert session.analytics_result is result

    assert (
        session.analytics_signature
        == "dataset-a"
    )


def test_analytics_cache_hit(
    session,
    valid_data,
    monkeypatch
):

    session.clean_data = valid_data

    session.dataset_signature = "dataset-a"

    mock_calculation = Mock(
        return_value={"summary": "test"}
    )

    monkeypatch.setattr(
        cache,
        "calculate_all_analytics",
        mock_calculation
    )

    first = cache.get_session_analytics()

    second = cache.get_session_analytics()

    assert first is second

    mock_calculation.assert_called_once()


def test_analytics_recalculates_on_change(
    session,
    valid_data,
    monkeypatch
):

    session.clean_data = valid_data

    session.dataset_signature = "dataset-a"

    mock_calculation = Mock(
        side_effect=[
            {"summary": "first"},
            {"summary": "second"}
        ]
    )

    monkeypatch.setattr(
        cache,
        "calculate_all_analytics",
        mock_calculation
    )

    first = cache.get_session_analytics()

    session.clean_data = valid_data * 2

    session.dataset_signature = "dataset-b"

    second = cache.get_session_analytics()

    assert first != second

    assert mock_calculation.call_count == 2

    assert (
        session.analytics_signature
        == "dataset-b"
    )


def test_clear_analytics(session):

    session.analytics_result = {
        "summary": "test"
    }

    session.analytics_signature = "dataset-a"

    state.clear_analytics()

    assert session.analytics_result is None

    assert session.analytics_signature is None


def test_clear_dataset_clears_analytics(session):

    session.analytics_result = {
        "summary": "test"
    }

    session.analytics_signature = "dataset-a"

    state.clear_dataset()

    assert session.analytics_result is None

    assert session.analytics_signature is None


def test_analytics_without_dataset(session):

    with pytest.raises(
        ValueError,
        match="No validated dataset"
    ):

        cache.get_session_analytics()


# ==========================================
# FILE SIGNATURE TESTS
# ==========================================

def test_file_signature_is_stable(tmp_path):

    file = tmp_path / "sample.csv"

    file.write_text(
        "date,Appliances\n",
        encoding="utf-8"
    )

    first = cache.get_file_signature(file)

    second = cache.get_file_signature(file)

    assert first == second


def test_file_signature_changes(tmp_path):

    file = tmp_path / "sample.csv"

    file.write_text(
        "first",
        encoding="utf-8"
    )

    first = cache.get_file_signature(file)

    file.write_text(
        "updated content",
        encoding="utf-8"
    )

    second = cache.get_file_signature(file)

    assert first != second


def test_missing_file_signature(tmp_path):

    file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):

        cache.get_file_signature(file)


def test_reset_workspace_clears_analytics(session):

    session.analytics_result = {
        "summary": "test"
    }

    session.analytics_signature = "dataset-a"

    state.reset_workspace()

    assert session.analytics_result is None

    assert session.analytics_signature is None
