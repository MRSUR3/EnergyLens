
import pandas as pd
import numpy as np
import pytest

from src.preprocessing import preprocess_data

from src.analytics import (
    calculate_summary,
    calculate_daily_consumption,
    calculate_hourly_profile,
    calculate_weekly_heatmap,
    calculate_weekday_weekend,
    generate_analytics_insights
)


def test_total_consumption(sample_data):

    data = preprocess_data(sample_data)

    summary = calculate_summary(data)

    assert np.isclose(
        summary["total_consumption_kwh"],
        data["Appliances"].sum() / 1000
    )


def test_average_daily_consumption(sample_data):

    data = preprocess_data(sample_data)

    summary = calculate_summary(data)

    assert np.isclose(
        summary["average_daily_kwh"],
        5.16
    )


def test_highest_and_lowest_hour(sample_data):

    data = preprocess_data(sample_data)

    summary = calculate_summary(data)

    assert summary["highest_average_hour"] == 23

    assert summary["lowest_average_hour"] == 0


def test_daily_consumption(sample_data):

    data = preprocess_data(sample_data)

    daily = calculate_daily_consumption(data)

    assert len(daily) == 1

    assert np.isclose(
        daily["consumption_kwh"].iloc[0],
        5.16
    )

    assert bool(daily["complete_day"].iloc[0])


def test_partial_days(sample_data):

    shifted = sample_data.copy()

    shifted["date"] = (
        shifted["date"] + pd.Timedelta(hours=12)
    )

    data = preprocess_data(shifted)

    daily = calculate_daily_consumption(data)

    assert len(daily) == 2

    assert daily["observed_hours"].tolist() == [12, 12]

    assert not daily["complete_day"].any()


def test_hourly_profile(sample_data):

    data = preprocess_data(sample_data)

    hourly = calculate_hourly_profile(data)

    assert len(hourly) == 24

    assert hourly.loc[0, "average_wh"] == 100

    assert hourly.loc[23, "average_wh"] == 330


def test_weekly_heatmap(sample_data):

    data = preprocess_data(sample_data)

    heatmap = calculate_weekly_heatmap(data)

    assert heatmap.shape == (7, 24)

    assert heatmap.loc["Sunday", 0] == 100

    assert pd.isna(heatmap.loc["Monday", 0])


def test_weekday_weekend_missing_group(sample_data):

    data = preprocess_data(sample_data)

    comparison = calculate_weekday_weekend(data)

    assert pd.isna(
        comparison.loc["Weekday", "average_wh"]
    )

    assert np.isclose(
        comparison.loc["Weekend", "average_wh"],
        215
    )


def test_analytics_insights(sample_data):

    data = preprocess_data(sample_data)

    insights = generate_analytics_insights(data)

    assert isinstance(insights, list)

    assert len(insights) >= 3

    assert all(
        isinstance(insight, str)
        for insight in insights
    )


def test_zero_weekday_consumption():

    raw = pd.DataFrame({
        "date": pd.date_range(
            start="2026-05-29",
            periods=48,
            freq="h"
        ),
        "Appliances": [0] * 24 + [100] * 24
    })

    data = preprocess_data(raw)

    insights = generate_analytics_insights(data)

    assert any(
        "weekday consumption is zero" in insight
        for insight in insights
    )
