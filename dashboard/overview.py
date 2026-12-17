
import streamlit as st
import pandas as pd

from src.prediction import predict_consumption

from src.visualisation import (
    create_consumption_chart,
    filter_history
)

from src.data_quality import (
    generate_data_quality_warnings
)

from dashboard.cache import (
    get_cached_training_range
)

from dashboard.components import render_page_header

from dashboard.state import clear_forecast


def create_csv_template():

    timestamps = pd.date_range(
        start="2026-01-01 00:00:00",
        periods=24,
        freq="h"
    )

    template = pd.DataFrame({
        "date": timestamps,
        "Appliances": [""] * 24
    })

    return template.to_csv(index=False)

def render_overview_page(model):
    
    render_page_header(
        title="Energy Overview",
        description=(
            "Explore historical appliance energy "
            "consumption and anticipate the next "
            "hour using machine learning."
        ),
        eyebrow="Energy Forecasting"
    )

    model_available = model is not None

    if model_available:
        st.success("Forecasting engine is ready.")
    else:
        clear_forecast()
        st.warning(
            "Forecasting engine is unavailable. "
            "Historical consumption data can still be explored. "
            "Please check the model files and integrity manifest."
        )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Forecast horizon", "1 hour")

    with col2:
        st.metric("Required history", "24 hours")

    with col3:
        st.metric(
            "Model features",
            model.n_features_in_ if model_available else "Unavailable"
        )

    st.divider()

    st.header("Historical Consumption Data")

    st.write(
        "Select a data source in the sidebar "
        "to upload your historical consumption "
        "data or explore the sample dataset."
    )

    st.download_button(
        label="Download CSV template",
        data=create_csv_template(),
        file_name="energy_consumption_template.csv",
        mime="text/csv",
        icon=":material/download:"
    )

    with st.expander("CSV format requirements"):

        st.markdown("""
        Your CSV file must contain:

        - A `date` column with hourly timestamps.
        - An `Appliances` column containing
            energy consumption in Wh.
        - At least 24 consecutive hourly readings.
        - No missing consumption values.
        - No negative consumption values.
        - No duplicate timestamps.
        - Timestamps aligned to full hours.
        - Local timestamps without timezone offsets.

        Each observation must represent one
        completed hour.
        """)

        example = pd.DataFrame({
            "date": [
                "2026-01-01 00:00:00",
                "2026-01-01 01:00:00",
                "2026-01-01 02:00:00"
            ],
            "Appliances": [
                320,
                280,
                250
            ]
        })

        st.dataframe(
            example,
            hide_index=True
        )

        st.caption(
            "Format example only. "
            "At least 24 rows are required."
        )

    clean_data = st.session_state.clean_data

    if st.session_state.validation_error is not None:

        st.error(
            "The selected dataset is invalid. "
            "Please check the error in the sidebar."
        )

    elif clean_data is None:

        st.info(
            "Upload a CSV or select sample data "
            "in the sidebar to get started."
        )

    else:

        st.success(
            "Data validation successful. "
            "Your dataset is ready to explore."
        )

        st.caption(
            f"Active dataset: "
            f"{st.session_state.dataset_name}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Observations",
            f"{len(clean_data):,}"
        )

        col2.metric(
            "Historical coverage",
            f"{len(clean_data) / 24:.1f} days"
        )

        col3.metric(
            "Data quality",
            "Valid"
        )

        st.caption(
            f"Data period: "
            f"{clean_data.index.min():%Y-%m-%d %H:%M}"
            " to "
            f"{clean_data.index.max():%Y-%m-%d %H:%M}"
        )

        st.subheader("Data Preview")

        st.dataframe(
            clean_data.tail(24).reset_index(),
            hide_index=True
        )

        st.caption(
            "Displaying the 24 most recent "
            "hourly readings."
        )

        try:

            training_min, training_max = (
                get_cached_training_range()
            )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            training_min = None

            training_max = None

            st.caption(
                "Training-range comparison "
                "is currently unavailable."
            )

        quality_warnings = (
            generate_data_quality_warnings(
                clean_data,
                training_min=training_min,
                training_max=training_max
            )
        )

        if quality_warnings:

            st.subheader("Data Quality Advisory")

            for warning in quality_warnings:

                st.warning(warning)





    # ==========================================
    # ENERGY FORECAST
    # ==========================================

    st.divider()

    st.header("Energy Forecast")

    st.write(
        "Generate a one-hour-ahead appliance "
        "energy consumption forecast using the "
        "optimised Random Forest model."
    )

    data_ready = (
        st.session_state.clean_data is not None
    )

    if not data_ready:

        st.info(
            "Select a valid dataset in the "
            "sidebar to enable forecasting."
        )

    generate_forecast = st.button(
        "Generate next-hour forecast",
        type="primary",
        disabled=not (data_ready and model_available),
        use_container_width=True,
        key="generate_forecast"
    )

    if generate_forecast and data_ready and model_available:

        clear_forecast()

        with st.spinner(
            "Generating energy forecast..."
        ):

            try:

                result = predict_consumption(
                    st.session_state.raw_data
                )

                st.session_state.forecast_result = result

            except Exception as error:

                st.error(
                    f"Unable to generate forecast: {error}"
                )

    if st.session_state.forecast_result is not None:

        result = st.session_state.forecast_result

        clean_data = st.session_state.clean_data

        prediction = result[
            "predicted_consumption_wh"
        ]

        last_consumption = result[
            "last_observed_consumption_wh"
        ]

        average_consumption = (
            clean_data["Appliances"].mean()
        )

        absolute_change = (
            prediction - last_consumption
        )

        if last_consumption > 0:

            percentage_change = (
                absolute_change
                / last_consumption
            ) * 100

        else:

            percentage_change = None

        st.success(
            "Forecast generated successfully."
        )

        # Forecast period

        forecast_start = result[
            "forecast_timestamp"
        ]

        forecast_end = (
            forecast_start
            + pd.Timedelta(hours=1)
        )

        st.subheader("Forecast Period")

        st.write(
            f"{forecast_start:%d %B %Y, %H:%M}"
            " to "
            f"{forecast_end:%d %B %Y, %H:%M}"
        )

        # Forecast metrics

        col1, col2 = st.columns(2)

        col1.metric(
            "Next-hour forecast",
            f"{prediction:,.2f} Wh",
            delta=f"{absolute_change:+,.2f} Wh",
            delta_color="off"
        )

        col2.metric(
            "Last recorded consumption",
            f"{last_consumption:,.2f} Wh"
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "Expected change",
            (
                f"{percentage_change:+.2f}%"
                if percentage_change is not None
                else "N/A"
            )
        )

        col4.metric(
            "Historical hourly average",
            f"{average_consumption:,.2f} Wh"
        )

        st.caption(
            "Historical average is calculated "
            "using all validated readings provided."
        )

        # Forecast insight

        st.subheader("Forecast Insight")

        if absolute_change > 0:

            insight = (
                "Appliance energy consumption "
                "is forecast to increase by "
                f"{absolute_change:,.2f} Wh "
                "compared with the previous hour."
            )

        elif absolute_change < 0:

            insight = (
                "Appliance energy consumption "
                "is forecast to decrease by "
                f"{abs(absolute_change):,.2f} Wh "
                "compared with the previous hour."
            )

        else:

            insight = (
                "Appliance energy consumption "
                "is forecast to remain unchanged "
                "compared with the previous hour."
            )

        st.info(insight)

        st.caption(
            "This forecast is a model estimate, "
            "not a guaranteed consumption reading."
        )

        # Model input features

        with st.expander(
            "View model input features"
        ):

            feature_table = pd.DataFrame(
                list(result["features"].items()),
                columns=["Feature", "Value"]
            )

            st.dataframe(
                feature_table,
                hide_index=True
            )

            st.caption(
                "These are the engineered input "
                "features used by the Random Forest "
                "model to generate this forecast."
            )

        # Responsible forecasting

        st.warning(
            "The model was trained on data from "
            "one household and is not suitable "
            "for reliable peak consumption alerts."
        )


    # Interactive consumption chart
    if st.session_state.clean_data is not None:

        st.divider()

        st.header("Consumption History & Forecast")

        st.write(
            "Explore historical energy consumption "
            "and compare the latest readings with "
            "the next-hour forecast."
        )

        chart_data = st.session_state.clean_data

        forecast_result = (
            st.session_state.forecast_result
        )

        # Chart controls
        control1, control2, control3 = st.columns(
            [2, 1, 1]
        )

        with control1:

            time_range = st.selectbox(
                "Time range",
                [
                    "Last 24 hours",
                    "Last 48 hours",
                    "Last 7 days",
                    "All data"
                ],
                index=2,
                key="overview_time_range"
            )

        with control2:

            show_average = st.checkbox(
                "Show average",
                value=False
            )

        with control3:

            show_forecast = st.checkbox(
                "Show forecast",
                value=True,
                disabled=forecast_result is None
            )

        # Generate chart
        fig = create_consumption_chart(
            data=chart_data,
            forecast_result=forecast_result,
            time_range=time_range,
            show_average=show_average,
            show_forecast=show_forecast
        )

        # Display chart
        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None,
            config={
                "displaylogo": False,
                "scrollZoom": True,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": "energylens_consumption",
                    "scale": 2
                }
            }
        )

        if forecast_result is None:

            st.caption(
                "Generate a forecast to display the "
                "predicted next-hour consumption."
            )

        
        # Statistics for selected period
        filtered_data = filter_history(
            chart_data,
            time_range
        )

        st.subheader("Selected Period Summary")

        summary1, summary2, summary3, summary4 = (
            st.columns(4)
        )

        summary1.metric(
            "Hourly readings",
            len(filtered_data)
        )

        summary2.metric(
            "Minimum (Wh)",
            f"{filtered_data['Appliances'].min():,.2f}"
        )

        summary3.metric(
            "Maximum (Wh)",
            f"{filtered_data['Appliances'].max():,.2f}"
        )

        summary4.metric(
            "Average (Wh)",
            f"{filtered_data['Appliances'].mean():,.2f}"
        )

        st.caption(
            f"Displaying {len(filtered_data)} hourly "
            f"readings from "
            f"{filtered_data.index.min():%d %b %Y, %H:%M} "
            f"to "
            f"{filtered_data.index.max():%d %b %Y, %H:%M}."
        )


        if forecast_result is not None:

            st.divider()

            st.subheader("Export Forecast")

            forecast_start = (
                forecast_result["forecast_timestamp"]
            )

            forecast_end = (
                forecast_start + pd.Timedelta(hours=1)
            )

            export_data = pd.DataFrame([{
                "forecast_start": forecast_start,
                "forecast_end": forecast_end,
                "predicted_consumption_wh":
                    forecast_result[
                        "predicted_consumption_wh"
                    ],
                "last_observed_consumption_wh":
                    forecast_result[
                        "last_observed_consumption_wh"
                    ],
                "historical_average_wh":
                    chart_data["Appliances"].mean(),
                "historical_observations":
                    forecast_result[
                        "historical_observations"
                    ],
                "forecast_horizon_hours": 1,
                "model": "Optimised Random Forest",
                "model_version": "1.0.0"
            }])

            st.download_button(
                label="Download forecast results",
                data=export_data.to_csv(index=False),
                file_name=(
                    f"energylens_forecast_"
                    f"{forecast_start:%Y%m%d_%H%M}.csv"
                ),
                mime="text/csv",
                icon=":material/download:"
            )

            st.caption(
                "Export contains the generated forecast, "
                "historical summary and model information."
            )
