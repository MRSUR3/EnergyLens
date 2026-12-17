import pandas as pd
import plotly.graph_objects as go


# EnergyLens colour palette
PRIMARY_COLOR = "#34D399"
FORECAST_COLOR = "#FBBF24"
BACKGROUND_COLOR = "#0B1120"
SECONDARY_COLOR = "#172233"
TEXT_COLOR = "#F1F5F9"
MUTED_COLOR = "#94A3B8"
GRID_COLOR = "#334155"

def filter_history(data, time_range):

    range_mapping = {
        "Last 24 hours": 24,
        "Last 48 hours": 48,
        "Last 7 days": 168,
        "All data": None
    }

    if time_range not in range_mapping:
        raise ValueError("Invalid time range.")

    observations = range_mapping[time_range]

    if observations is None:
        return data.copy()

    return data.tail(observations).copy()


def create_consumption_chart(
    data,
    forecast_result=None,
    time_range="Last 7 days",
    show_average=False,
    show_forecast=True
):

    filtered_data = filter_history(
        data,
        time_range
    )

    fig = go.Figure()

    # Historical consumption
    fig.add_trace(
        go.Scatter(
            x=filtered_data.index,
            y=filtered_data["Appliances"],
            mode="lines",
            name="Historical consumption",
            line=dict(
                color=PRIMARY_COLOR,
                width=2
            ),
            fill="tozeroy",
            fillcolor="rgba(52, 211, 153, 0.07)",
            hovertemplate=(
                "%{x|%d %b %Y, %H:%M}"
                "<br>Consumption: %{y:,.2f} Wh"
                "<extra></extra>"
            )
        )
    )

    # Historical average
    if show_average:

        average = data["Appliances"].mean()

        fig.add_hline(
            y=average,
            line_dash="dash",
            line_color=MUTED_COLOR,
            annotation_text=(
                f"Historical average: {average:,.2f} Wh"
            ),
            annotation_position="top left",
            annotation_font_color=MUTED_COLOR
        )

    # Forecast
    if forecast_result is not None and show_forecast:

        last_timestamp = data.index[-1]

        last_consumption = float(
            data["Appliances"].iloc[-1]
        )

        forecast_timestamp = (
            forecast_result["forecast_timestamp"]
        )

        prediction = (
            forecast_result["predicted_consumption_wh"]
        )

        # Connect the final reading to the forecast
        fig.add_trace(
            go.Scatter(
                x=[
                    last_timestamp,
                    forecast_timestamp
                ],
                y=[
                    last_consumption,
                    prediction
                ],
                mode="lines",
                name="Forecast connection",
                line=dict(
                    color=FORECAST_COLOR,
                    width=2,
                    dash="dash"
                ),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        # Highlight forecast point
        fig.add_trace(
            go.Scatter(
                x=[forecast_timestamp],
                y=[prediction],
                mode="markers",
                name="Next-hour forecast",
                marker=dict(
                    color=FORECAST_COLOR,
                    size=12,
                    symbol="diamond",
                    line=dict(
                        color=BACKGROUND_COLOR,
                        width=2
                    )
                ),
                hovertemplate=(
                    "%{x|%d %b %Y, %H:%M}"
                    "<br>Forecast: %{y:,.2f} Wh"
                    "<extra></extra>"
                )
            )
        )

        # Mark the end of historical observations
        fig.add_shape(
            type="line",
            x0=last_timestamp,
            x1=last_timestamp,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(
                color=MUTED_COLOR,
                width=1,
                dash="dot"
            )
        )

    # Chart styling
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(
            color=TEXT_COLOR,
            size=12
        ),
        height=450,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=60
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        xaxis=dict(
            title="Date and time",
            gridcolor=GRID_COLOR,
            showgrid=False
        ),
        yaxis=dict(
            title="Energy consumption (Wh)",
            gridcolor=GRID_COLOR,
            rangemode="tozero"
        )
    )

    return fig


def apply_analytics_style(
    fig,
    x_title=None,
    y_title=None,
    height=350
):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(
            color=TEXT_COLOR,
            size=12
        ),
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=50
        ),
        xaxis=dict(
            title=x_title,
            showgrid=False
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=GRID_COLOR
        )
    )

    return fig


def create_daily_consumption_chart(daily):

    colors = [
        PRIMARY_COLOR if complete else MUTED_COLOR
        for complete in daily["complete_day"]
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=daily.index,
            y=daily["consumption_kwh"],
            marker_color=colors,
            customdata=daily[["observed_hours"]],
            hovertemplate=(
                "%{x|%d %b %Y}"
                "<br>Consumption: %{y:.2f} kWh"
                "<br>Observed hours: %{customdata[0]}/24"
                "<extra></extra>"
            )
        )
    )

    return apply_analytics_style(
        fig,
        x_title="Date",
        y_title="Daily consumption (kWh)"
    )


def create_hourly_profile_chart(hourly):

    peak_hour = hourly["average_wh"].idxmax()

    colors = [
        FORECAST_COLOR if hour == peak_hour
        else PRIMARY_COLOR
        for hour in hourly.index
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=hourly.index,
            y=hourly["average_wh"],
            marker_color=colors,
            customdata=hourly[["observations"]],
            hovertemplate=(
                "Hour: %{x:02d}:00"
                "<br>Average: %{y:,.2f} Wh"
                "<br>Observations: %{customdata[0]}"
                "<extra></extra>"
            )
        )
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, 24, 3)),
        ticktext=[
            f"{hour:02d}:00"
            for hour in range(0, 24, 3)
        ]
    )

    return apply_analytics_style(
        fig,
        x_title="Hour of day",
        y_title="Average consumption (Wh)"
    )


def create_weekly_heatmap_chart(heatmap):

    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap.to_numpy(),
            x=[
                f"{hour:02d}:00"
                for hour in heatmap.columns
            ],
            y=heatmap.index.tolist(),
            colorscale=[
                [0.0, "#172233"],
                [0.25, "#064E3B"],
                [0.5, "#059669"],
                [0.75, "#34D399"],
                [1.0, "#A7F3D0"]
            ],
            zmin=0,
            xgap=2,
            ygap=2,
            hoverongaps=False,
            colorbar=dict(
                title="Wh"
            ),
            hovertemplate=(
                "%{y}, %{x}"
                "<br>Average: %{z:,.2f} Wh"
                "<extra></extra>"
            )
        )
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    fig.update_xaxes(
        nticks=8
    )

    return apply_analytics_style(
        fig,
        x_title="Hour of day",
        y_title="Day of week",
        height=380
    )


def create_weekday_weekend_chart(comparison):

    available = comparison.dropna(
        subset=["average_wh"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=available.index,
            y=available["average_wh"],
            marker_color=[
                PRIMARY_COLOR if day == "Weekday"
                else FORECAST_COLOR
                for day in available.index
            ],
            text=[
                f"{value:,.2f} Wh"
                for value in available["average_wh"]
            ],
            textposition="auto",
            customdata=available[["observations"]],
            hovertemplate=(
                "%{x}"
                "<br>Average: %{y:,.2f} Wh"
                "<br>Observations: %{customdata[0]}"
                "<extra></extra>"
            )
        )
    )

    return apply_analytics_style(
        fig,
        x_title="Day type",
        y_title="Average consumption (Wh)"
    )


def create_distribution_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=data["Appliances"],
            nbinsx=30,
            marker=dict(
                color=PRIMARY_COLOR,
                line=dict(
                    color=BACKGROUND_COLOR,
                    width=1
                )
            ),
            opacity=0.85,
            hovertemplate=(
                "Consumption bin: %{x}"
                "<br>Frequency: %{y}"
                "<extra></extra>"
            )
        )
    )

    fig.add_vline(
        x=data["Appliances"].mean(),
        line_color=FORECAST_COLOR,
        line_dash="dash",
        annotation_text="Mean",
        annotation_position="top right"
    )

    fig.add_vline(
        x=data["Appliances"].median(),
        line_color=MUTED_COLOR,
        line_dash="dot",
        annotation_text="Median",
        annotation_position="top left"
    )

    return apply_analytics_style(
        fig,
        x_title="Hourly consumption (Wh)",
        y_title="Frequency"
    )


def create_baseline_comparison_chart(
    comparison,
    metric="RMSE"
):

    if metric not in ["MAE", "RMSE", "R2"]:

        raise ValueError("Invalid evaluation metric.")

    unit = "" if metric == "R2" else " Wh"

    precision = 3 if metric == "R2" else 2

    metric_label = "R²" if metric == "R2" else metric

    fig = go.Figure(
        go.Bar(
            x=comparison.index,
            y=comparison[metric],
            marker_color=[
                MUTED_COLOR,
                PRIMARY_COLOR
            ],
            text=[
                f"{value:.{precision}f}{unit}"
                for value in comparison[metric]
            ],
            textposition="auto",
            hovertemplate=(
                "%{x}<br>"
                + metric_label
                + f": %{{y:.{precision}f}}"
                + unit
                + "<extra></extra>"
            )
        )
    )

    return apply_analytics_style(
        fig,
        x_title="Model",
        y_title=f"{metric_label}{unit}"
    )


def create_model_development_chart(
    comparison,
    metric="RMSE"
):

    if metric not in ["MAE", "RMSE", "R2"]:

        raise ValueError("Invalid evaluation metric.")

    unit = "" if metric == "R2" else " Wh"

    metric_label = "R²" if metric == "R2" else metric

    labels = comparison["model"]

    colors = [
        PRIMARY_COLOR
        if model == "Tuned Random Forest"
        else MUTED_COLOR
        for model in labels
    ]

    fig = go.Figure(
        go.Bar(
            x=comparison[metric],
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=comparison[
                ["stage", "evaluation_set"]
            ],
            hovertemplate=(
                "%{y}<br>"
                + metric_label
                + ": %{x:.3f}"
                + unit
                + "<br>Stage: %{customdata[0]}"
                + "<br>Set: %{customdata[1]}"
                + "<extra></extra>"
            )
        )
    )

    fig.update_yaxes(
        autorange="reversed",
        automargin=True
    )

    return apply_analytics_style(
        fig,
        x_title=f"Validation {metric_label}{unit}",
        y_title=None,
        height=450
    )


def create_actual_predicted_chart(predictions):

    actual = predictions["actual_wh"]

    predicted = predictions["predicted_wh"]

    maximum = max(
        float(actual.max()),
        float(predicted.max()),
        1.0
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Test predictions",
            marker=dict(
                color=PRIMARY_COLOR,
                size=6,
                opacity=0.55
            ),
            customdata=predictions.index.strftime(
                "%d %b %Y, %H:%M"
            ),
            hovertemplate=(
                "%{customdata}"
                "<br>Actual: %{x:,.2f} Wh"
                "<br>Predicted: %{y:,.2f} Wh"
                "<extra></extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, maximum],
            y=[0, maximum],
            mode="lines",
            name="Perfect prediction",
            line=dict(
                color=MUTED_COLOR,
                dash="dash"
            ),
            hoverinfo="skip"
        )
    )

    fig = apply_analytics_style(
        fig,
        x_title="Actual consumption (Wh)",
        y_title="Predicted consumption (Wh)",
        height=500
    )

    fig.update_xaxes(
        range=[0, maximum * 1.05]
    )

    fig.update_yaxes(
        range=[0, maximum * 1.05],
        scaleanchor="x",
        scaleratio=1
    )

    return fig


def create_test_predictions_chart(
    predictions,
    show_baseline=False,
    peak_threshold=None
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=predictions.index,
            y=predictions["actual_wh"],
            mode="lines",
            name="Actual consumption",
            line=dict(
                color=PRIMARY_COLOR,
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predictions.index,
            y=predictions["predicted_wh"],
            mode="lines",
            name="Random Forest",
            line=dict(
                color=FORECAST_COLOR,
                width=2
            )
        )
    )

    if show_baseline:

        fig.add_trace(
            go.Scatter(
                x=predictions.index,
                y=predictions["persistence_wh"],
                mode="lines",
                name="Persistence baseline",
                line=dict(
                    color=MUTED_COLOR,
                    dash="dot"
                )
            )
        )

    if peak_threshold is not None:

        fig.add_hline(
            y=peak_threshold,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=(
                f"Peak threshold: {peak_threshold:,.0f} Wh"
            )
        )

    fig.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    return apply_analytics_style(
        fig,
        x_title="Test period",
        y_title="Consumption (Wh)",
        height=450
    )


def create_residual_distribution_chart(predictions):

    residuals = predictions["residual_wh"]

    fig = go.Figure(
        go.Histogram(
            x=residuals,
            nbinsx=40,
            marker=dict(
                color=PRIMARY_COLOR,
                line=dict(
                    color=BACKGROUND_COLOR,
                    width=1
                )
            ),
            opacity=0.85
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=MUTED_COLOR,
        annotation_text="Zero error",
        annotation_position="top left"
    )

    fig.add_vline(
        x=residuals.mean(),
        line_dash="dot",
        line_color=FORECAST_COLOR,
        annotation_text=(
            f"Mean: {residuals.mean():.2f} Wh"
        ),
        annotation_position="top right"
    )

    return apply_analytics_style(
        fig,
        x_title="Residual (Actual − Predicted) in Wh",
        y_title="Frequency",
        height=400
    )


def create_hourly_error_chart(
    hourly_errors,
    metric="MAE"
):

    if metric not in ["MAE", "RMSE"]:

        raise ValueError("Invalid hourly error metric.")

    highest_error_hour = hourly_errors[
        metric
    ].idxmax()

    colors = [
        FORECAST_COLOR
        if hour == highest_error_hour
        else PRIMARY_COLOR
        for hour in hourly_errors.index
    ]

    fig = go.Figure(
        go.Bar(
            x=hourly_errors.index,
            y=hourly_errors[metric],
            marker_color=colors,
            customdata=hourly_errors[
                ["observations", "mean_residual"]
            ],
            hovertemplate=(
                "Hour: %{x:02d}:00"
                + f"<br>{metric}: %{{y:,.2f}} Wh"
                + "<br>Observations: %{customdata[0]}"
                + "<br>Mean residual: "
                + "%{customdata[1]:,.2f} Wh"
                + "<extra></extra>"
            )
        )
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, 24, 3)),
        ticktext=[
            f"{hour:02d}:00"
            for hour in range(0, 24, 3)
        ]
    )

    return apply_analytics_style(
        fig,
        x_title="Hour of day",
        y_title=f"{metric} (Wh)"
    )


def create_feature_importance_chart(
    importance,
    method="Permutation"
):

    if method == "Permutation":

        column = "permutation_importance_mean"

        axis_title = "Increase in RMSE after shuffling (Wh)"

    elif method == "Impurity":

        column = "impurity_importance"

        axis_title = "Mean decrease in impurity"

    else:

        raise ValueError(
            "Invalid feature importance method."
        )

    data = importance.sort_values(
        column,
        ascending=True
    )

    error_bars = None

    if method == "Permutation":

        error_bars = dict(
            type="data",
            array=data["permutation_importance_std"],
            visible=True,
            color=MUTED_COLOR
        )

    fig = go.Figure(
        go.Bar(
            x=data[column],
            y=data["feature"],
            orientation="h",
            marker_color=PRIMARY_COLOR,
            error_x=error_bars,
            hovertemplate=(
                "%{y}"
                "<br>Importance: %{x:.4f}"
                "<extra></extra>"
            )
        )
    )

    if method == "Permutation":

        fig.add_vline(
            x=0,
            line_color=MUTED_COLOR,
            line_dash="dot"
        )

    fig.update_yaxes(
        automargin=True
    )

    return apply_analytics_style(
        fig,
        x_title=axis_title,
        y_title="Feature",
        height=450
    )


def create_peak_confusion_matrix(peaks):

    matrix = [
        [
            peaks["true_negatives"],
            peaks["false_positives"]
        ],
        [
            peaks["false_negatives"],
            peaks["true_positives"]
        ]
    ]

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Normal", "Peak"],
            y=["Normal", "Peak"],
            colorscale=[
                [0, "#172233"],
                [0.5, "#059669"],
                [1, "#34D399"]
            ],
            zmin=0,
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(size=20),
            showscale=False,
            xgap=3,
            ygap=3,
            hovertemplate=(
                "Actual: %{y}"
                "<br>Predicted: %{x}"
                "<br>Observations: %{z}"
                "<extra></extra>"
            )
        )
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    return apply_analytics_style(
        fig,
        x_title="Predicted class",
        y_title="Actual class",
        height=350
    )

