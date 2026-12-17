
import pandas as pd
import plotly.graph_objects as go

from src.preprocessing import preprocess_data
from src.visualisation import (
    filter_history,
    create_consumption_chart
)
from src.analytics import (
    calculate_daily_consumption,
    calculate_hourly_profile,
    calculate_weekly_heatmap,
    calculate_weekday_weekend
)

from src.visualisation import (
    create_daily_consumption_chart,
    create_hourly_profile_chart,
    create_weekly_heatmap_chart,
    create_weekday_weekend_chart,
    create_distribution_chart
)


def test_filter_last_24_hours(sample_data):

    data = preprocess_data(sample_data)

    filtered = filter_history(
        data,
        "Last 24 hours"
    )

    assert len(filtered) == 24


def test_filter_longer_than_available(sample_data):

    data = preprocess_data(sample_data)

    filtered = filter_history(
        data,
        "Last 7 days"
    )

    assert len(filtered) == len(data)


def test_filter_all_data(sample_data):

    data = preprocess_data(sample_data)

    filtered = filter_history(
        data,
        "All data"
    )

    assert filtered.equals(data)


def test_chart_without_forecast(sample_data):

    data = preprocess_data(sample_data)

    fig = create_consumption_chart(data)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_chart_with_forecast(sample_data):

    data = preprocess_data(sample_data)

    forecast_timestamp = (
        data.index[-1] + pd.Timedelta(hours=1)
    )

    forecast_result = {
        "forecast_timestamp": forecast_timestamp,
        "predicted_consumption_wh": 350.0
    }

    fig = create_consumption_chart(
        data,
        forecast_result=forecast_result
    )

    assert len(fig.data) == 3
    assert fig.data[-1].y[0] == 350.0

    assert (
        pd.Timestamp(fig.data[-1].x[0])
        == forecast_timestamp
    )


def test_average_reference_line(sample_data):

    data = preprocess_data(sample_data)

    fig = create_consumption_chart(
        data,
        show_average=True
    )

    assert len(fig.layout.shapes) == 1

    assert (
        fig.layout.shapes[0].y0
        == data["Appliances"].mean()
    )


def test_daily_consumption_chart(sample_data):

    data = preprocess_data(sample_data)

    daily = calculate_daily_consumption(data)

    fig = create_daily_consumption_chart(daily)

    assert isinstance(fig, go.Figure)

    assert fig.data[0].type == "bar"


def test_hourly_profile_chart(sample_data):

    data = preprocess_data(sample_data)

    hourly = calculate_hourly_profile(data)

    fig = create_hourly_profile_chart(hourly)

    assert len(fig.data[0].x) == 24


def test_weekly_heatmap_chart(sample_data):

    data = preprocess_data(sample_data)

    heatmap = calculate_weekly_heatmap(data)

    fig = create_weekly_heatmap_chart(heatmap)

    assert fig.data[0].type == "heatmap"

    assert len(fig.data[0].y) == 7

    assert len(fig.data[0].x) == 24


def test_weekday_weekend_chart(sample_data):

    data = preprocess_data(sample_data)

    comparison = calculate_weekday_weekend(data)

    fig = create_weekday_weekend_chart(comparison)

    assert isinstance(fig, go.Figure)

    assert list(fig.data[0].x) == ["Weekend"]


def test_distribution_chart(sample_data):

    data = preprocess_data(sample_data)

    fig = create_distribution_chart(data)

    assert fig.data[0].type == "histogram"

    assert len(fig.layout.shapes) == 2
