import streamlit as st
import pandas as pd

from src.config import RECOMMENDED_HISTORY_HOURS
from dashboard.cache import get_session_analytics
from src.visualisation import (
    create_daily_consumption_chart,
    create_hourly_profile_chart,
    create_weekly_heatmap_chart,
    create_weekday_weekend_chart,
    create_distribution_chart,
)
from dashboard.components import render_page_header
from dashboard.theme import CHART_CONFIG


def render_dataset_information(data):
    st.success("Validated consumption dataset available.")

    st.caption(
        f"{len(data)} hourly observations | "
        f"{data.index.min():%d %b %Y, %H:%M} to "
        f"{data.index.max():%d %b %Y, %H:%M}"
    )


def render_analytics_summary(data, summary):
    # Summary KPI cards
    st.header("Consumption Summary")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total consumption",
        f"{summary['total_consumption_kwh']:,.2f} kWh"
    )

    col2.metric(
        "Daily equivalent average",
        f"{summary['average_daily_kwh']:,.2f} kWh"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Highest average consumption hour",
        f"{summary['highest_average_hour']:02d}:00"
    )

    col4.metric(
        "Lowest average consumption hour",
        f"{summary['lowest_average_hour']:02d}:00"
    )

    st.caption(
        "Daily equivalent average is normalised "
        "to 24 hours of observed consumption."
    )

    if len(data) < RECOMMENDED_HISTORY_HOURS:

        st.warning(
            "Less than seven days of data is available. "
            "Weekly patterns may not be representative."
        )


def render_consumption_charts(data, summary, daily, hourly, heatmap, comparison):
    # Daily consumption
    st.header("Daily Energy Consumption")

    st.plotly_chart(
        create_daily_consumption_chart(daily),
        use_container_width=True,
        theme=None,
        config=CHART_CONFIG,
        key="daily_consumption_chart"
    )

    st.caption(
        "Green bars represent complete days. "
        "Grey bars represent partial days."
    )

    # Hourly consumption
    st.header("Hourly Consumption Patterns")

    st.plotly_chart(
        create_hourly_profile_chart(hourly),
        use_container_width=True,
        theme=None,
        config=CHART_CONFIG,
        key="hourly_profile_chart"
    )

    st.caption(
        "The amber bar highlights the first hour "
        "with the highest observed average consumption."
    )

    # Weekly heatmap
    st.header("Weekly Consumption Heatmap")

    st.plotly_chart(
        create_weekly_heatmap_chart(heatmap),
        use_container_width=True,
        theme=None,
        config=CHART_CONFIG,
        key="weekly_heatmap_chart"
    )

    st.caption(
        "Brighter cells indicate higher average "
        "consumption. Empty cells represent "
        "unobserved day-hour combinations."
    )

    # Weekday and weekend comparison
    st.header("Weekday vs Weekend")

    if comparison["average_wh"].notna().all():

        st.plotly_chart(
            create_weekday_weekend_chart(comparison),
            use_container_width=True,
            theme=None,
            config=CHART_CONFIG,
            key="weekday_weekend_chart"
        )

    else:

        st.info(
            "Both weekday and weekend observations "
            "are needed for this comparison."
        )

    # Consumption distribution
    st.header("Consumption Distribution")

    st.plotly_chart(
        create_distribution_chart(data),
        use_container_width=True,
        theme=None,
        config=CHART_CONFIG,
        key="distribution_chart"
    )

    col5, col6, col7 = st.columns(3)

    col5.metric(
        "Mean",
        f"{summary['average_hourly_wh']:,.2f} Wh"
    )

    col6.metric(
        "Median",
        f"{summary['median_hourly_wh']:,.2f} Wh"
    )

    col7.metric(
        "Standard deviation",
        f"{summary['std_hourly_wh']:,.2f} Wh"
    )


def render_analytics_insights(insights):
    # Automated insights
    st.header("Consumption Insights")

    for insight in insights:

        st.info(insight)

    st.caption(
        "These insights describe historical "
        "observations, not future guarantees."
    )


def render_analytics_exports(summary, daily, hourly, comparison):
    st.header("Export Analytics")

    export_summary = pd.DataFrame([summary])

    col8, col9 = st.columns(2)

    with col8:

        st.download_button(
            label="Download consumption summary",
            data=export_summary.to_csv(index=False),
            file_name="energylens_summary.csv",
            mime="text/csv",
            icon=":material/download:"
        )

    with col9:

        st.download_button(
            label="Download daily consumption",
            data=daily.reset_index().to_csv(
                index=False
            ),
            file_name="energylens_daily_consumption.csv",
            mime="text/csv",
            icon=":material/download:"
        )

    with st.expander("View detailed analytics tables"):

        st.subheader("Daily consumption")

        st.dataframe(
            daily.reset_index(),
            hide_index=True
        )

        st.subheader("Hourly consumption profile")

        st.dataframe(
            hourly.reset_index(),
            hide_index=True
        )

        st.subheader("Weekday and weekend comparison")

        st.dataframe(
            comparison.reset_index(),
            hide_index=True
        )


def render_consumption_analytics_page():
    render_page_header(
        title="Consumption Analytics",
        description=(
            "Discover consumption patterns, "
            "compare usage behaviour and explore "
            "historical appliance energy data."
        ),
        eyebrow="Historical Intelligence"
    )

    data = st.session_state.clean_data
    if data is None:
        st.info(
            "Select a data source in the sidebar "
            "to explore consumption analytics."
        )
        return

    st.caption(f"Active dataset: {st.session_state.dataset_name}")
    render_dataset_information(data)
    st.divider()

    # Calculate analytics
    analytics = get_session_analytics()

    summary = analytics["summary"]

    daily = analytics["daily"]

    hourly = analytics["hourly"]

    heatmap = analytics["heatmap"]

    comparison = analytics["comparison"]

    insights = analytics["insights"]

    render_analytics_summary(data, summary)
    st.divider()
    render_consumption_charts(data, summary, daily, hourly, heatmap, comparison)
    st.divider()
    render_analytics_insights(insights)
    st.divider()
    render_analytics_exports(summary, daily, hourly, comparison)
