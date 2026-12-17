"""EnergyLens Phase 6.7.6.3: analytics and evaluation UI integration tests.

Place this file in EnergyLens/tests/ alongside the successful Phase 6.7.6.1
and 6.7.6.2 tests. Run from the project root:
    python -m pytest tests/test_app_analytics_evaluation.py -v

These tests use the real application, sample data and local evaluation
artifacts. No production files are written or modified. Chart and download
checks verify that elements are emitted, not browser rendering/file contents.
"""

import json
import math

import pandas as pd
import pytest

from src.config import SAMPLE_DATA_PATH
from src.evaluation import EVALUATION_DIR

# Reuse the already-passing UI navigation and data-ingestion helpers.
from tests.test_app_smoke import get_navigation
from tests.test_app_forecasting import (
    assert_healthy,
    assert_validated_data,
    metric_value,
    overview_app,
    select_sample_data,
    select_upload_source,
    synthetic_history,
    upload_csv,
)


def navigate(app, page):
    get_navigation(app).set_value(page)
    app.run()
    assert_healthy(app)
    assert get_navigation(app).value == page


def info_contains(app, text):
    assert any(text in str(element.value) for element in app.info), (
        f"Expected informational text: {text}"
    )


def warning_contains(app, text):
    assert any(text in str(element.value) for element in app.warning), (
        f"Expected warning: {text}"
    )


def assert_historical_kpis(app, raw):
    """Compute expected statistics independently from the original CSV."""
    timestamps = pd.to_datetime(raw["date"])
    consumption = raw["Appliances"].astype(float)
    hourly = consumption.groupby(timestamps.dt.hour).mean()

    expected = {
        "Total consumption": f"{consumption.sum() / 1000:,.2f} kWh",
        "Daily equivalent average": f"{consumption.mean() * 24 / 1000:,.2f} kWh",
        "Highest average consumption hour": f"{int(hourly.idxmax()):02d}:00",
        "Lowest average consumption hour": f"{int(hourly.idxmin()):02d}:00",
        "Mean": f"{consumption.mean():,.2f} Wh",
        "Median": f"{consumption.median():,.2f} Wh",
    }
    for label, value in expected.items():
        assert metric_value(app, label) == value, label

    # Confirm the remaining dispersion KPI is emitted. Its exact numerical
    # convention (sample/population standard deviation) is checked in the
    # existing analytics backend tests.
    std_text = metric_value(app, "Standard deviation")
    assert std_text.endswith(" Wh")
    std_value = float(std_text[:-3].replace(",", ""))
    assert math.isfinite(std_value)
    assert std_value >= 0

    assert any(
        item.value == "Validated consumption dataset available."
        for item in app.success
    )


def evaluation_summary():
    path = EVALUATION_DIR / "evaluation_summary_backup.json"
    return json.loads(path.read_text(encoding="utf-8"))


def predictions_data():
    predictions = pd.read_csv(EVALUATION_DIR / "test_predictions.csv")
    predictions["date"] = pd.to_datetime(predictions["date"])
    return predictions


def independent_test_metrics(predictions):
    """Derive metrics from actual and predicted observations, not saved KPIs."""
    actual = predictions["actual_wh"].astype(float)
    model = predictions["predicted_wh"].astype(float)
    baseline = predictions["persistence_wh"].astype(float)
    residual = actual - model
    baseline_residual = actual - baseline
    denominator = ((actual - actual.mean()) ** 2).sum()

    mae = residual.abs().mean()
    rmse = math.sqrt((residual ** 2).mean())
    baseline_mae = baseline_residual.abs().mean()
    baseline_rmse = math.sqrt((baseline_residual ** 2).mean())

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": 1 - (residual ** 2).sum() / denominator,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "mae_improvement": (1 - mae / baseline_mae) * 100,
        "rmse_improvement": (1 - rmse / baseline_rmse) * 100,
    }


def assert_performance_kpis(app, expected):
    assert metric_value(app, "Test MAE") == f"{expected['mae']:,.2f} Wh"
    assert metric_value(app, "Test RMSE") == f"{expected['rmse']:,.2f} Wh"
    assert metric_value(app, "Test R²") == f"{expected['r2']:,.3f}"
    assert metric_value(app, "RMSE Improvement") == (
        f"{expected['rmse_improvement']:,.2f}%"
    )


def performance_app():
    app = overview_app()
    navigate(app, "Model Performance")
    assert any(
        "integrity verified" in str(item.value).casefold()
        for item in app.success
    ), "The application did not confirm model/evaluation integrity."
    return app


def test_historical_analytics_sample_kpis_and_charts():
    app = overview_app()
    raw = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    assert_validated_data(app, raw)
    navigate(app, "Consumption Analytics")

    assert_historical_kpis(app, raw)
    assert len(app.get("plotly_chart")) >= 5, (
        "Expected the five historical analytics charts."
    )
    assert len(app.get("download_button")) >= 2, (
        "Expected summary and daily-consumption export controls."
    )


def test_historical_analytics_update_for_uploaded_short_history():
    app = overview_app()
    sample = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    assert_validated_data(app, sample)
    navigate(app, "Consumption Analytics")
    original_total = metric_value(app, "Total consumption")

    navigate(app, "Overview")
    select_upload_source(app)
    raw = synthetic_history()  # 48 consecutive hours, Thursday-Friday
    upload_csv(app, "analytics_short_history.csv", raw)
    assert_validated_data(app, raw)
    navigate(app, "Consumption Analytics")

    assert_historical_kpis(app, raw)
    # This explicit expectation is independent of the original sample.
    expected_total = raw["Appliances"].sum() / 1000
    assert metric_value(app, "Total consumption") == f"{expected_total:,.2f} kWh"
    # Compare each dataset to its own ground truth. Do not require totals
    # from different datasets to differ if they happen to be equal.
    assert original_total == f"{sample['Appliances'].sum() / 1000:,.2f} kWh"
    warning_contains(app, "Less than seven days of data")
    info_contains(app, "Both weekday and weekend observations")
    assert len(app.get("plotly_chart")) >= 4


def test_model_performance_metrics_tabs_and_exports():
    app = performance_app()
    predictions = predictions_data()
    expected = independent_test_metrics(predictions)
    summary = evaluation_summary()

    # Also cross-check the local summary artifact against the raw CSV.
    assert summary["test_observations"] == len(predictions)
    for artifact_key, expected_key in (
        ("MAE", "mae"), ("RMSE", "rmse"), ("R2", "r2")
    ):
        assert summary["test_metrics"][artifact_key] == pytest.approx(
            expected[expected_key]
        )
    assert summary["rmse_improvement_percent"] == pytest.approx(
        expected["rmse_improvement"]
    )

    assert_performance_kpis(app, expected)
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Development", "Diagnostics",
        "Interpretability", "Limitations",
    ]
    assert len(app.get("plotly_chart")) >= 9, (
        "Expected all nine model performance visualisations."
    )
    assert len(app.get("download_button")) >= 4, (
        "Expected the four evaluation export controls."
    )


def test_model_diagnostics_controls_and_error_metrics():
    app = performance_app()
    predictions = predictions_data()
    expected = independent_test_metrics(predictions)
    days = sorted(predictions["date"].dt.date.unique())
    assert days, "The test prediction artifact contains no dates."
    start = days[0]
    end = days[min(1, len(days) - 1)]

    # Exercise actual widgets in the rendered performance tabs.
    app.radio(key="performance_baseline_metric").set_value("MAE")
    app.radio(key="development_metric").set_value("MAE")
    app.radio(key="diagnostics_hourly_metric").set_value("RMSE")
    app.date_input(key="diagnostics_date_range").set_value((start, end))
    app.checkbox(key="diagnostics_show_baseline").set_value(True)
    app.checkbox(key="diagnostics_show_threshold").set_value(False)
    app.run()
    assert_healthy(app)

    assert app.radio(key="performance_baseline_metric").value == "MAE"
    assert app.radio(key="development_metric").value == "MAE"
    assert app.radio(key="diagnostics_hourly_metric").value == "RMSE"
    assert tuple(app.date_input(key="diagnostics_date_range").value) == (start, end)
    assert app.checkbox(key="diagnostics_show_baseline").value is True
    assert app.checkbox(key="diagnostics_show_threshold").value is False

    info_contains(
        app,
        f"mean absolute error by {expected['mae_improvement']:.2f}%",
    )
    mask = predictions["date"].dt.date.between(start, end)
    count = int(mask.sum())
    assert any(
        str(caption.value) == f"Displaying {count:,} test observations."
        for caption in app.caption
    )
    residual = predictions["actual_wh"] - predictions["predicted_wh"]
    hourly_rmse = ((residual ** 2).groupby(predictions["date"].dt.hour)
                   .mean().pow(0.5))
    assert metric_value(app, "Mean Residual") == f"{residual.mean():,.2f} Wh"
    assert metric_value(app, "Highest Error Hour") == f"{int(hourly_rmse.idxmax()):02d}:00"
    assert metric_value(app, "Lowest Error Hour") == f"{int(hourly_rmse.idxmin()):02d}:00"

    # Diagnostic filtering must not change the offline full-test KPIs.
    assert_performance_kpis(app, expected)


def test_feature_importance_methods_and_peak_limitations():
    app = performance_app()
    importance = pd.read_csv(EVALUATION_DIR / "feature_importance.csv")
    for method, column in (
        ("Permutation", "permutation_importance_mean"),
        ("Impurity", "impurity_importance"),
    ):
        app.radio(key="interpretability_method").set_value(method)
        app.run()
        assert_healthy(app)
        assert app.radio(key="interpretability_method").value == method
        top_feature = importance.loc[importance[column].idxmax(), "feature"]
        info_contains(
            app, f"The highest-ranked feature under the selected method is {top_feature}."
        )

    peaks = json.loads(
        (EVALUATION_DIR / "peak_performance.json").read_text(encoding="utf-8")
    )
    predictions = predictions_data()
    threshold = peaks["threshold_wh"]
    operator = peaks["threshold_operator"]
    assert operator in (">", ">=")
    if operator == ">":
        actual = predictions["actual_wh"] > threshold
        predicted = predictions["predicted_wh"] > threshold
    else:
        actual = predictions["actual_wh"] >= threshold
        predicted = predictions["predicted_wh"] >= threshold

    actual_count = int(actual.sum())
    predicted_count = int(predicted.sum())
    tp = int((actual & predicted).sum())
    fn = actual_count - tp
    precision = tp / predicted_count if predicted_count else 0.0
    recall = tp / actual_count if actual_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    assert peaks["actual_peaks"] == actual_count
    assert peaks["predicted_peaks"] == predicted_count
    assert peaks["true_positives"] == tp
    assert metric_value(app, "Actual Peaks") == str(actual_count)
    assert metric_value(app, "Predicted Peaks") == str(predicted_count)
    assert metric_value(app, "Correctly Detected") == str(tp)
    assert metric_value(app, "Peak Recall") == f"{recall * 100:.2f}%"
    assert metric_value(app, "Precision") == f"{precision * 100:.2f}%"
    assert metric_value(app, "Recall") == f"{recall * 100:.2f}%"
    assert metric_value(app, "F1-score") == f"{f1:.3f}"
    warning_contains(app, f"The model missed {fn} actual extreme consumption events")


def test_about_page_matches_saved_evaluation():
    app = performance_app()
    summary = evaluation_summary()
    expected = independent_test_metrics(predictions_data())
    importance = pd.read_csv(EVALUATION_DIR / "feature_importance.csv")
    peaks = json.loads(
        (EVALUATION_DIR / "peak_performance.json").read_text(encoding="utf-8")
    )

    assert_performance_kpis(app, expected)
    navigate(app, "About EnergyLens")
    assert metric_value(app, "Forecast horizon") == (
        f"{summary['forecast_horizon_hours']} hour(s)"
    )
    assert metric_value(app, "RMSE improvement") == (
        f"{expected['rmse_improvement']:.2f}%"
    )
    assert metric_value(app, "Model features") == str(len(importance))
    assert metric_value(app, "Test MAE (Wh)") == f"{expected['mae']:,.2f}"
    assert metric_value(app, "Test RMSE (Wh)") == f"{expected['rmse']:,.2f}"
    assert metric_value(app, "Test R²") == f"{expected['r2']:.3f}"
    statement = (
        f"The final model detected {peaks['true_positives']} of "
        f"{peaks['actual_peaks']} observed extreme consumption events"
    )
    assert any(statement in str(item.value) for item in app.markdown)
    warning_contains(app, "safety-critical decisions")
