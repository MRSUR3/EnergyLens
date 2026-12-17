"""EnergyLens Phase 6.7.6.4: session isolation and error recovery.

Place in EnergyLens/tests/ alongside the earlier passing AppTest modules.
Keep tests/__init__.py in place. From the project root:
    python -m pytest tests/test_app_session_recovery.py -v

The successful paths use the real model and evaluation artifacts. Controlled
failure paths use temporary, automatically restored in-memory monkeypatches.
No production files are renamed, removed, corrupted, or modified.
"""

from copy import deepcopy
from unittest.mock import Mock

import pandas as pd

from dashboard import cache as dashboard_cache
from dashboard import overview as overview_module
from src import prediction as prediction_module
from src.config import SAMPLE_DATA_PATH

# Package-qualified imports are required by the project's tests package.
from tests.test_app_smoke import get_navigation
from tests.test_app_forecasting import (
    assert_healthy,
    assert_no_exceptions,
    assert_validated_data,
    forecast_button,
    generate_and_check_forecast,
    metric_value,
    overview_app,
    select_sample_data,
    select_upload_source,
    synthetic_history,
    upload_csv,
)
from tests.test_app_analytics_evaluation import (
    assert_historical_kpis,
    assert_performance_kpis,
    independent_test_metrics,
    navigate,
    predictions_data,
    warning_contains,
)


def sample_session():
    app = overview_app()
    raw = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    assert_validated_data(app, raw)
    return app, raw


def snapshot_dataset(app):
    """Capture a private copy rather than holding a mutable live reference."""
    return {
        "clean_data": app.session_state["clean_data"].copy(deep=True),
        "raw_data": app.session_state["raw_data"].copy(deep=True),
        "dataset_signature": deepcopy(app.session_state["dataset_signature"]),
        "dataset_name": app.session_state["dataset_name"],
    }


def assert_dataset_unchanged(app, snapshot):
    pd.testing.assert_frame_equal(
        app.session_state["clean_data"], snapshot["clean_data"]
    )
    pd.testing.assert_frame_equal(
        app.session_state["raw_data"], snapshot["raw_data"]
    )
    assert app.session_state["dataset_signature"] == snapshot["dataset_signature"]
    assert app.session_state["dataset_name"] == snapshot["dataset_name"]
    assert app.session_state["validation_error"] is None


def assert_forecast_unchanged(app, original):
    # Forecast results are dictionaries of timestamps and scalar features.
    assert app.session_state["forecast_result"] == original


def assert_active_analytics_cache(app):
    assert app.session_state["analytics_result"] is not None
    assert app.session_state["analytics_signature"] == (
        app.session_state["dataset_signature"]
    )


def assert_no_forecast(app):
    assert app.session_state["forecast_result"] is None
    assert not any(
        item.label == "Next-hour forecast" for item in app.metric
    ), "Stale forecast is still visible in the dashboard."


def test_forecast_and_dataset_persist_across_navigation():
    app, raw = sample_session()
    forecast = deepcopy(generate_and_check_forecast(app, raw))
    dataset = snapshot_dataset(app)

    navigate(app, "Consumption Analytics")
    assert_historical_kpis(app, raw)
    assert_active_analytics_cache(app)
    cached_analytics = app.session_state["analytics_result"]

    for page in ("Model Performance", "About EnergyLens", "Overview"):
        navigate(app, page)
        assert_dataset_unchanged(app, dataset)
        assert_forecast_unchanged(app, forecast)

    assert metric_value(app, "Next-hour forecast") == (
        f"{forecast['predicted_consumption_wh']:,.2f} Wh"
    )
    navigate(app, "Consumption Analytics")
    assert_historical_kpis(app, raw)
    assert_active_analytics_cache(app)
    # With unchanged data, the implementation should reuse the same
    # session-local result instead of recomputing it on every navigation.
    assert app.session_state["analytics_result"] is cached_analytics


def test_two_user_sessions_isolate_forecasts_datasets_and_analytics():
    session_a, raw_a = sample_session()
    forecast_a = deepcopy(generate_and_check_forecast(session_a, raw_a))
    dataset_a = snapshot_dataset(session_a)
    navigate(session_a, "Consumption Analytics")
    assert_historical_kpis(session_a, raw_a)
    assert_active_analytics_cache(session_a)
    cache_a = session_a.session_state["analytics_result"]

    # Session B is a separate AppTest instance, not a rerun of session A.
    session_b, same_sample = sample_session()
    assert_no_forecast(session_b)
    navigate(session_b, "Consumption Analytics")
    assert_historical_kpis(session_b, same_sample)
    assert_active_analytics_cache(session_b)

    # Even for identical public sample data, private analytics state
    # should be maintained in separate session-local result objects.
    assert session_b.session_state["analytics_result"] is not cache_a

    navigate(session_b, "Overview")
    select_upload_source(session_b)
    raw_b = synthetic_history()
    upload_csv(session_b, "session_b_private_synthetic.csv", raw_b)
    assert_validated_data(session_b, raw_b)
    forecast_b = deepcopy(generate_and_check_forecast(session_b, raw_b))
    dataset_b = snapshot_dataset(session_b)
    assert dataset_b["dataset_signature"] != dataset_a["dataset_signature"]
    assert forecast_b["historical_observations"] == len(raw_b)

    navigate(session_b, "Consumption Analytics")
    assert_historical_kpis(session_b, raw_b)
    assert_active_analytics_cache(session_b)

    # Interleave additional reruns after both sessions hold their own data.
    session_a.run()
    assert_healthy(session_a)
    assert_dataset_unchanged(session_a, dataset_a)
    assert_forecast_unchanged(session_a, forecast_a)
    assert_historical_kpis(session_a, raw_a)
    assert session_a.session_state["analytics_result"] is cache_a

    navigate(session_b, "Overview")
    assert_dataset_unchanged(session_b, dataset_b)
    assert_forecast_unchanged(session_b, forecast_b)
    navigate(session_a, "Overview")
    assert_dataset_unchanged(session_a, dataset_a)
    assert_forecast_unchanged(session_a, forecast_a)
    assert metric_value(session_a, "Next-hour forecast") == (
        f"{forecast_a['predicted_consumption_wh']:,.2f} Wh"
    )
    assert metric_value(session_b, "Next-hour forecast") == (
        f"{forecast_b['predicted_consumption_wh']:,.2f} Wh"
    )


def test_invalid_upload_recovers_and_rebuilds_analytics_for_same_filename():
    app = overview_app()
    select_upload_source(app)
    raw = synthetic_history()
    filename = "recoverable_synthetic.csv"
    upload_csv(app, filename, raw)
    assert_validated_data(app, raw)
    generate_and_check_forecast(app, raw)
    initial_signature = deepcopy(app.session_state["dataset_signature"])

    navigate(app, "Consumption Analytics")
    assert_historical_kpis(app, raw)
    assert_active_analytics_cache(app)

    navigate(app, "Overview")
    invalid = raw.rename(columns={"Appliances": "wrong_column"})
    upload_csv(app, filename, invalid)
    assert_no_exceptions(app)
    assert app.error
    assert app.session_state["validation_error"] is not None
    assert app.session_state["clean_data"] is None
    assert_no_forecast(app)
    assert forecast_button(app).disabled

    # Replace the rejected upload with valid, changed contents and the
    # same filename. This tests content-based invalidation, not naming.
    corrected = raw.copy()
    corrected["Appliances"] = corrected["Appliances"] + 40
    upload_csv(app, filename, corrected)
    assert_validated_data(app, corrected)
    assert app.session_state["dataset_signature"] != initial_signature
    assert_no_forecast(app)

    new_forecast = generate_and_check_forecast(app, corrected)
    assert new_forecast["last_observed_consumption_wh"] == float(
        corrected["Appliances"].iloc[-1]
    )
    navigate(app, "Consumption Analytics")
    assert_historical_kpis(app, corrected)
    assert_active_analytics_cache(app)


def test_inference_error_clears_stale_forecast_and_allows_retry(monkeypatch):
    app, raw = sample_session()
    generate_and_check_forecast(app, raw)
    dataset = snapshot_dataset(app)

    failing_inference = Mock(
        side_effect=RuntimeError("Simulated inference failure")
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            overview_module, "predict_consumption", failing_inference
        )
        forecast_button(app).click()
        app.run()
        assert_no_exceptions(app)
        failing_inference.assert_called_once()
        assert any(
            "Unable to generate forecast: Simulated inference failure"
            in str(item.value)
            for item in app.error
        )
        assert_dataset_unchanged(app, dataset)
        assert_no_forecast(app)
        assert not forecast_button(app).disabled

    # The real inference function is restored before attempting recovery.
    app.run()
    assert_healthy(app)
    assert_no_forecast(app)
    generate_and_check_forecast(app, raw)
    assert_dataset_unchanged(app, dataset)


def test_model_unavailable_keeps_historical_analytics_and_recovers(monkeypatch):
    app, raw = sample_session()
    generate_and_check_forecast(app, raw)
    dataset = snapshot_dataset(app)

    failing_loader = Mock(side_effect=OSError("Simulated model load failure"))
    with monkeypatch.context() as patch:
        patch.setattr(prediction_module, "load_model", failing_loader)
        app.run()
        assert_healthy(app)  # Model-unavailable is reported as a warning.
        assert failing_loader.called, "The injected loader failure was not exercised."
        warning_contains(app, "Forecasting engine is unavailable")
        assert metric_value(app, "Model features") == "Unavailable"
        assert forecast_button(app).disabled
        assert_no_forecast(app)
        assert_dataset_unchanged(app, dataset)

        # Historical analytics must not load the unavailable model.
        calls_before = failing_loader.call_count
        navigate(app, "Consumption Analytics")
        assert_historical_kpis(app, raw)
        assert_active_analytics_cache(app)
        assert failing_loader.call_count == calls_before
        assert_dataset_unchanged(app, dataset)

    navigate(app, "Overview")
    assert_validated_data(app, raw)
    assert any(
        item.value == "Forecasting engine is ready." for item in app.success
    )
    assert_no_forecast(app)
    generate_and_check_forecast(app, raw)


def test_evaluation_integrity_failure_is_handled_and_recovers(monkeypatch):
    app, raw = sample_session()
    forecast = deepcopy(generate_and_check_forecast(app, raw))
    dataset = snapshot_dataset(app)
    expected = independent_test_metrics(predictions_data())
    navigate(app, "Model Performance")
    assert_performance_kpis(app, expected)

    # The evaluation cache has already been populated. Simulate its
    # integrity-verification dependency failing on a subsequent warm access.
    failing_verifier = Mock(
        side_effect=ValueError("Simulated evaluation integrity failure")
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            dashboard_cache, "verify_integrity_manifest", failing_verifier
        )
        app.run()
        assert_no_exceptions(app)
        assert failing_verifier.called
        assert any(
            "Simulated evaluation integrity failure" in str(item.value)
            for item in app.error
        )
        assert not any(
            metric.label == "Test RMSE" for metric in app.metric
        ), "Stale unverified evaluation metrics were displayed."

        navigate(app, "About EnergyLens")
        warning_contains(app, "Evaluation artifacts could not be loaded or verified")
        assert metric_value(app, "RMSE improvement") == "N/A"
        assert failing_verifier.call_count >= 2

        # An evaluation-only failure must not affect the private dataset
        # or the separately verified forecasting model.
        navigate(app, "Overview")
        assert_dataset_unchanged(app, dataset)
        assert_forecast_unchanged(app, forecast)
        assert_validated_data(app, raw)

    navigate(app, "Model Performance")
    assert_performance_kpis(app, expected)
    navigate(app, "About EnergyLens")
    assert metric_value(app, "RMSE improvement") == (
        f"{expected['rmse_improvement']:.2f}%"
    )
    assert metric_value(app, "Test RMSE (Wh)") == f"{expected['rmse']:,.2f}"
    navigate(app, "Overview")
    assert_dataset_unchanged(app, dataset)
    assert_forecast_unchanged(app, forecast)
