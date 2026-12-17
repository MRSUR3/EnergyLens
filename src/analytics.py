
import pandas as pd


DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


def calculate_summary(data):

    consumption = data["Appliances"]

    total_wh = consumption.sum()

    total_kwh = total_wh / 1000

    observed_hours = len(data)

    equivalent_days = observed_hours / 24

    average_daily_kwh = (
        total_kwh / equivalent_days
    )

    hourly_average = consumption.groupby(
        data.index.hour
    ).mean()

    return {
        "total_consumption_kwh": float(total_kwh),
        "average_daily_kwh": float(average_daily_kwh),
        "average_hourly_wh": float(consumption.mean()),
        "maximum_hourly_wh": float(consumption.max()),
        "minimum_hourly_wh": float(consumption.min()),
        "median_hourly_wh": float(consumption.median()),
        "std_hourly_wh": float(consumption.std()),
        "highest_average_hour": int(hourly_average.idxmax()),
        "lowest_average_hour": int(hourly_average.idxmin()),
        "observed_hours": observed_hours,
        "equivalent_days": equivalent_days
    }


def calculate_daily_consumption(data):

    daily = data["Appliances"].resample("D").agg(
        ["sum", "count"]
    )

    daily = daily.rename(
        columns={
            "sum": "consumption_wh",
            "count": "observed_hours"
        }
    )

    daily["consumption_kwh"] = (
        daily["consumption_wh"] / 1000
    )

    daily["complete_day"] = (
        daily["observed_hours"] == 24
    )

    daily.index.name = "date"

    return daily

def calculate_hourly_profile(data):

    hourly = data["Appliances"].groupby(
        data.index.hour
    ).agg(["mean", "min", "max", "count"])

    hourly = hourly.rename(
        columns={
            "mean": "average_wh",
            "min": "minimum_wh",
            "max": "maximum_wh",
            "count": "observations"
        }
    )

    hourly.index.name = "hour"

    return hourly.reindex(range(24))


def calculate_weekly_heatmap(data):

    df = data.copy()

    df["day"] = df.index.day_name()

    df["hour"] = df.index.hour

    heatmap = df.pivot_table(
        index="day",
        columns="hour",
        values="Appliances",
        aggfunc="mean"
    )

    heatmap = heatmap.reindex(
        index=DAY_ORDER,
        columns=range(24)
    )

    return heatmap


def calculate_weekday_weekend(data):

    df = data.copy()

    df["day_type"] = [
        "Weekend" if day >= 5 else "Weekday"
        for day in df.index.dayofweek
    ]

    comparison = df.groupby(
        "day_type"
    )["Appliances"].agg(
        ["mean", "sum", "count"]
    )

    comparison = comparison.rename(
        columns={
            "mean": "average_wh",
            "sum": "total_wh",
            "count": "observations"
        }
    )

    comparison["total_kwh"] = (
        comparison["total_wh"] / 1000
    )

    return comparison.reindex(
        ["Weekday", "Weekend"]
    )


def generate_analytics_insights(data):

    summary = calculate_summary(data)

    hourly = calculate_hourly_profile(data)

    comparison = calculate_weekday_weekend(data)

    insights = []

    highest_hour = summary["highest_average_hour"]

    lowest_hour = summary["lowest_average_hour"]

    insights.append(
        f"The highest average hourly consumption "
        f"occurs at {highest_hour:02d}:00, "
        f"with an average of "
        f"{hourly.loc[highest_hour, 'average_wh']:,.2f} Wh."
    )

    insights.append(
        f"The lowest average hourly consumption "
        f"occurs at {lowest_hour:02d}:00, "
        f"with an average of "
        f"{hourly.loc[lowest_hour, 'average_wh']:,.2f} Wh."
    )

    weekday = comparison.loc[
        "Weekday", "average_wh"
    ]

    weekend = comparison.loc[
        "Weekend", "average_wh"
    ]

    if pd.notna(weekday) and pd.notna(weekend):

        if weekday > 0:

            difference = (
                (weekend - weekday) / weekday
            ) * 100

            if difference > 0:

                insights.append(
                    f"Observed average hourly consumption "
                    f"is {difference:.2f}% higher on "
                    f"weekends than on weekdays."
                )

            elif difference < 0:

                insights.append(
                    f"Observed average hourly consumption "
                    f"is {abs(difference):.2f}% lower on "
                    f"weekends than on weekdays."
                )

            else:

                insights.append(
                    "Average hourly consumption is "
                    "equal on weekdays and weekends."
                )

        else:

            insights.append(
                "A percentage comparison is unavailable "
                "because average weekday consumption is zero."
            )

    else:

        insights.append(
            "Both weekday and weekend observations "
            "are required for a comparison."
        )

    return insights


def calculate_all_analytics(data):

    return {
        "summary": calculate_summary(data),

        "daily": calculate_daily_consumption(data),

        "hourly": calculate_hourly_profile(data),

        "heatmap": calculate_weekly_heatmap(data),

        "comparison": calculate_weekday_weekend(data),

        "insights": generate_analytics_insights(data)
    }
