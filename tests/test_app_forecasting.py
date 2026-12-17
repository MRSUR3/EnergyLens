"""EnergyLens Phase 6.7.6.2: simulated UI ingestion and forecasting tests.

Place in EnergyLens/tests/ and run from the project root:
    python -m pytest tests/test_app_forecasting.py -v

No production source or model files are modified. Uploaded data is synthetic
and passed in memory. The original trained model is used for inference.
"""

import math
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import SAMPLE_DATA_PATH
from src.prediction import predict_consumption


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
PAGES = (
    "Overview",
    "Consumption Analytics",
    "Model Performance",
    "About EnergyLens",
)


def assert_no_exceptions(app):
    assert not app.exception, [str(item.value) for item in app.exception]


def assert_healthy(app):
    assert_no_exceptions(app)
    assert not app.error, [str(item.value) for item in app.error]


def sidebar_choices(app):
    return list(app.sidebar.radio) + list(app.sidebar.selectbox)


def overview_app():
    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    assert_healthy(app)
    candidates = [
        widget for widget in sidebar_choices(app)
        if all(
            any(str(option).endswith(page) for option in widget.options)
            for page in PAGES
        )
    ]
    assert len(candidates) == 1, "Sidebar navigation control not found."
    candidates[0].set_value("Overview")
    app.run()
    assert_healthy(app)
    assert any(
        item.value == "Forecasting engine is ready."
        for item in app.success
    )
    return app


def source_option(app, source):
    """Identify the data-source selector by its displayed options."""

    def is_sample(option):
        return "sample" in str(option).casefold()

    def is_upload(option):
        value = str(option).casefold()
        return ("upload" in value or "csv" in value) and not is_sample(option)

    matchers = {"sample": is_sample, "upload": is_upload}
    candidates = []

    for widget in sidebar_choices(app):
        if (
            any(is_sample(option) for option in widget.options)
            and any(is_upload(option) for option in widget.options)
        ):
            options = [
                option for option in widget.options
                if matchers[source](option)
            ]
            if len(options) == 1:
                candidates.append((widget, options[0]))

    assert len(candidates) <= 1, "Multiple matching data-source widgets."
    return candidates[0] if candidates else None


def select_sample_data(app):
    source = source_option(app, "sample")
    if source is not None:
        widget, option = source
        widget.set_value(option)
        app.run()
        assert_healthy(app)

    if app.session_state["clean_data"] is None:
        # Support a single explicit 'Load/use sample data' button as well.
        buttons = [
            button for button in app.sidebar.button
            if "sample" in button.label.casefold()
            and "download" not in button.label.casefold()
            and not button.disabled
        ]
        assert len(buttons) == 1, (
            "Could not load the sample via the data-source selector or "
            "sample button. Inspect dashboard/sidebar.py. "
            f"Sidebar options: {[w.options for w in sidebar_choices(app)]}"
        )
        buttons[0].click()
        app.run()
        assert_healthy(app)

    assert app.session_state["clean_data"] is not None, (
        "Sample selection did not load data."
    )


def select_upload_source(app):
    source = source_option(app, "upload")
    if source is not None:
        widget, option = source
        widget.set_value(option)
        app.run()
        assert_no_exceptions(app)


def csv_uploader(app):
    # Older AppTest implementations expose file uploaders only as
    # unsupported/unknown elements. Do not silently treat them as passing.
    if not hasattr(type(app), "file_uploader"):
        pytest.skip(
            "Installed Streamlit AppTest does not expose a file-uploader "
            "API. Verify this upload scenario in a browser."
        )

    uploaders = list(app.file_uploader)
    assert len(uploaders) == 1, (
        "Expected one CSV uploader after selecting the upload source. "
        "Inspect dashboard/sidebar.py."
    )
    return uploaders[0]


def upload_csv(app, name, frame):
    uploader = csv_uploader(app)
    if not callable(getattr(uploader, "set_value", None)):
        pytest.skip(
            "Installed Streamlit AppTest cannot simulate file uploads. "
            "Verify this scenario in a browser."
        )
    # Assign one file, replacing the previous selection.
    uploader.set_value((name, frame.to_csv(index=False).encode("utf-8"), "text/csv"))
    app.run()
    assert_no_exceptions(app)


def synthetic_history():
    timestamps = pd.date_range(
        "2026-01-01 00:00:00", periods=48, freq="h"
    )
    return pd.DataFrame({
        "date": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "Appliances": [100 + 10 * (i % 24) for i in range(48)],
    })


def forecast_button(app):
    return app.button(key="generate_forecast")


def metric_value(app, label):
    metrics = [item for item in app.metric if item.label == label]
    assert len(metrics) == 1, f"Expected one KPI named {label}."
    return metrics[0].value


def assert_validated_data(app, raw):
    assert_healthy(app)
    assert app.session_state["validation_error"] is None
    assert app.session_state["raw_data"] is not None
    clean = app.session_state["clean_data"]
    assert clean is not None
    assert isinstance(clean.index, pd.DatetimeIndex)

    # Independent expectations derived from the input CSV, not from the
    # application's own preprocessor or session state.
    ordered = raw.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date")
    assert clean.index.tolist() == ordered["date"].tolist()
    assert clean["Appliances"].tolist() == pytest.approx(
        ordered["Appliances"].astype(float).tolist()
    )
    assert len(clean) == len(raw)
    assert metric_value(app, "Observations") == f"{len(raw):,}"
    assert metric_value(app, "Data quality") == "Valid"
    assert not forecast_button(app).disabled


def generate_and_check_forecast(app, raw):
    assert_validated_data(app, raw)
    forecast_button(app).click()
    app.run()
    assert_healthy(app)
    assert any(
        item.value == "Forecast generated successfully."
        for item in app.success
    )

    result = app.session_state["forecast_result"]
    assert result is not None
    ordered = raw.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date")
    expected_timestamp = ordered["date"].iloc[-1] + pd.Timedelta(hours=1)
    expected_last = float(ordered["Appliances"].iloc[-1])
    expected_mean = float(ordered["Appliances"].mean())

    prediction = float(result["predicted_consumption_wh"])
    assert math.isfinite(prediction)
    assert prediction >= 0
    assert pd.Timestamp(result["forecast_timestamp"]) == expected_timestamp
    assert result["historical_observations"] == len(raw)
    assert result["last_observed_consumption_wh"] == pytest.approx(expected_last)

    # The UI must reproduce inference using the exact same input and the
    # verified trained model. This is not an independent accuracy evaluation.
    reference = predict_consumption(raw.copy())
    assert prediction == pytest.approx(reference["predicted_consumption_wh"])
    assert result["features"] == pytest.approx(reference["features"])

    assert metric_value(app, "Next-hour forecast") == f"{prediction:,.2f} Wh"
    assert metric_value(app, "Last recorded consumption") == f"{expected_last:,.2f} Wh"
    assert metric_value(app, "Historical hourly average") == f"{expected_mean:,.2f} Wh"
    expected_change = (
        f"{(prediction - expected_last) / expected_last * 100:+.2f}%"
        if expected_last > 0 else "N/A"
    )
    assert metric_value(app, "Expected change") == expected_change
    return result


def test_sample_data_ingestion():
    app = overview_app()
    raw = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    assert_validated_data(app, raw)
    assert app.session_state["forecast_result"] is None


def test_sample_forecast_timestamp_prediction_and_kpis():
    app = overview_app()
    raw = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    generate_and_check_forecast(app, raw)


def test_valid_csv_upload_replaces_sample_and_generates_forecast():
    app = overview_app()
    # Check the version capability before spending time on sample inference.
    if not hasattr(type(app), "file_uploader"):
        pytest.skip("AppTest file uploads are unavailable; use a browser.")

    sample = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    generate_and_check_forecast(app, sample)

    raw = synthetic_history()
    select_upload_source(app)
    upload_csv(app, "synthetic_valid.csv", raw)
    assert_validated_data(app, raw)
    assert app.session_state["forecast_result"] is None, (
        "A previous dataset's forecast survived replacement."
    )

    updated = generate_and_check_forecast(app, raw)
    assert pd.Timestamp(updated["forecast_timestamp"]) == (
        pd.to_datetime(raw["date"]).max() + pd.Timedelta(hours=1)
    )
    assert updated["historical_observations"] == 48


def test_invalid_csv_upload_blocks_forecast_and_clears_stale_state():
    app = overview_app()
    if not hasattr(type(app), "file_uploader"):
        pytest.skip("AppTest file uploads are unavailable; use a browser.")

    sample = pd.read_csv(SAMPLE_DATA_PATH)
    select_sample_data(app)
    generate_and_check_forecast(app, sample)

    invalid = synthetic_history().rename(columns={"Appliances": "wrong_column"})
    select_upload_source(app)
    upload_csv(app, "synthetic_invalid.csv", invalid)

    # A handled validation error is expected; an exception is not.
    assert_no_exceptions(app)
    assert app.session_state["validation_error"] is not None
    assert app.session_state["clean_data"] is None
    assert app.session_state["forecast_result"] is None
    assert forecast_button(app).disabled
    assert app.error, "Expected a visible validation error."
