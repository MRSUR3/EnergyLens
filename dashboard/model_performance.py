
import json

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.evaluation import (
    get_test_metrics_comparison,
    calculate_hourly_errors
)

from src.visualisation import (
    create_baseline_comparison_chart,
    create_model_development_chart,
    create_actual_predicted_chart,
    create_test_predictions_chart,
    create_residual_distribution_chart,
    create_hourly_error_chart,
    create_feature_importance_chart,
    create_peak_confusion_matrix
)
from dashboard.cache import get_evaluation_data
from dashboard.components import render_page_header
from dashboard.theme import CHART_CONFIG

def format_metric(value, decimals=2, suffix=""):

    if value is None or pd.isna(value):

        return "N/A"

    return f"{value:,.{decimals}f}{suffix}"


def render_performance_overview(evaluation):

    summary = evaluation["summary"]

    metrics = summary["test_metrics"]

    metadata = evaluation["metadata"]

    st.subheader("Final Test Performance")

    st.caption(
        "Evaluation results from the original "
        "chronological test dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test MAE",
        format_metric(metrics["MAE"], suffix=" Wh")
    )

    col2.metric(
        "Test RMSE",
        format_metric(metrics["RMSE"], suffix=" Wh")
    )

    col3.metric(
        "Test R²",
        format_metric(metrics["R2"], decimals=3)
    )

    col4.metric(
        "RMSE Improvement",
        format_metric(
            summary["rmse_improvement_percent"],
            suffix="%"
        )
    )

    st.caption(
        "RMSE improvement is measured relative "
        "to the persistence baseline."
    )

    st.divider()

    
    st.subheader("Baseline Performance Comparison")

    st.write(
        "The persistence baseline assumes that "
        "the next hour's consumption will equal "
        "the previous hour's consumption."
    )

    metric = st.radio(
        "Evaluation metric",
        ["MAE", "RMSE", "R2"],
        index=1,
        horizontal=True,
        format_func=lambda x: "R²" if x == "R2" else x,
        key="performance_baseline_metric"
    )

    comparison = get_test_metrics_comparison(
        summary
    )

    fig = create_baseline_comparison_chart(
        comparison,
        metric=metric
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="performance_baseline_chart"
    )

    if metric == "MAE":

        improvement = summary[
            "mae_improvement_percent"
        ]

        st.info(
            f"The Random Forest reduces mean "
            f"absolute error by {improvement:.2f}% "
            f"relative to persistence."
        )

    elif metric == "RMSE":

        improvement = summary[
            "rmse_improvement_percent"
        ]

        st.info(
            f"The Random Forest reduces RMSE "
            f"by {improvement:.2f}% relative "
            f"to persistence."
        )

    else:

        improvement = summary[
            "r2_absolute_improvement"
        ]

        st.info(
            f"The absolute improvement in R² "
            f"is {improvement:.3f}."
        )

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    st.divider()


    with st.expander("Understanding the evaluation metrics"):

        st.markdown("""
        **Mean Absolute Error (MAE)**

        Measures the average absolute difference
        between actual and predicted consumption.
        Lower values are better.

        **Root Mean Squared Error (RMSE)**

        Measures prediction error while penalising
        larger errors more heavily.
        Lower values are better.

        **Coefficient of Determination (R²)**

        Measures performance relative to predicting
        the mean of the observed target.
        Higher values are generally better.

        R² is not a percentage accuracy score.

        **Baseline Improvement**

        Measures the percentage reduction in error
        relative to the persistence baseline.
        """)


    st.subheader("Model at a Glance")

    model_information = pd.DataFrame({
        "Specification": [
            "Model",
            "Version",
            "Prediction target",
            "Forecast horizon",
            "Number of input features",
            "Test observations",
            "Test period start",
            "Test period end"
        ],
        "Value": [
            summary["model_name"],
            summary["model_version"],
            summary["target"],
            f'{summary["forecast_horizon_hours"]} hour',
            str(len(evaluation["feature_importance"])),
            str(summary["test_observations"]),
            summary["test_start"],
            summary["test_end"]
        ]
    })

    st.dataframe(
        model_information,
        hide_index=True,
        use_container_width=True
    )


def render_model_development(evaluation):

    summary = evaluation["summary"]

    comparison = evaluation["model_comparison"]

    st.subheader("Model Development Journey")

    st.write(
        "EnergyLens was developed through iterative "
        "experimentation with regression algorithms, "
        "feature engineering and hyperparameter "
        "optimisation."
    )

    metric = st.radio(
        "Development evaluation metric",
        ["MAE", "RMSE", "R2"],
        index=1,
        horizontal=True,
        format_func=lambda x: "R²" if x == "R2" else x,
        key="development_metric"
    )

    fig = create_model_development_chart(
        comparison,
        metric=metric
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="development_comparison_chart"
    )

    st.caption(
        "These are development-stage validation "
        "results, not final test results. Earlier "
        "experiments may have used different "
        "available observation windows."
    )

    st.dataframe(
        comparison.round(3),
        hide_index=True,
        use_container_width=True
    )

    st.divider()


    st.subheader("Development Strategy")

    with st.expander("1. Baseline and initial modelling"):

        st.write(
            "A persistence baseline was established "
            "before evaluating Linear Regression, "
            "Decision Tree and Random Forest models."
        )

    with st.expander("2. Feature engineering"):

        st.write(
            "Historical consumption lags, calendar "
            "features, cyclical encodings and other "
            "candidate features were investigated."
        )

        st.write(
            "Feature ablation experiments helped "
            "identify a compact feature set that "
            "improved validation performance."
        )

    with st.expander("3. Boosting experiments"):

        st.write(
            "Boosting algorithms were evaluated "
            "to investigate whether they could "
            "improve forecasting performance."
        )

    with st.expander("4. Hyperparameter optimisation"):

        st.write(
            "Randomised hyperparameter search with "
            "time-series cross-validation was used "
            "to optimise candidate models."
        )

    with st.expander("5. Final model selection"):

        st.write(
            "The optimised Random Forest was "
            "selected based on development-stage "
            "evaluation and subsequently trained "
            "on the combined training and "
            "validation dataset."
        )

    st.divider()


    st.subheader("Evaluation Methodology")

    methodology = summary["evaluation_methodology"]

    split_names = [
        "Training",
        "Validation",
        "Testing"
    ]

    split_values = [
        methodology["training_percent"],
        methodology["validation_percent"],
        methodology["testing_percent"]
    ]

    split_colors = [
        "#059669",
        "#2563EB",
        "#D97706"
    ]

    fig = go.Figure()

    for name, value, color in zip(
        split_names,
        split_values,
        split_colors
    ):

        fig.add_trace(
            go.Bar(
                x=[value],
                y=["Dataset"],
                name=name,
                orientation="h",
                marker_color=color,
                text=f"{name} {value}%",
                textposition="inside"
            )
        )

    fig.update_layout(
        barmode="stack",
        height=180,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        legend=dict(orientation="h")
    )

    fig.update_xaxes(
        range=[0, 100],
        visible=False
    )

    fig.update_yaxes(
        visible=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="development_split_chart"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Cross-validation folds",
        methodology["cross_validation_folds"]
    )

    col2.metric(
        "Final training allocation",
        f'{methodology["final_training_percent"]}%'
    )

    st.markdown(f"""
    **Split strategy:** {methodology["split_type"]}

    **Cross-validation:** {methodology["cross_validation"]}

    **Forecast strategy:** {methodology["forecast_strategy"]}
    """)

    st.info(
        "The test evaluation represents rolling "
        "one-hour-ahead forecasts using observed "
        "historical consumption. It does not "
        "represent a multi-day forecast generated "
        "without access to subsequent observations."
    )

    st.caption(
        "The test set was excluded from model fitting "
        "and hyperparameter optimisation. Earlier "
        "exploratory analysis included the wider dataset."
    )


def render_model_diagnostics(evaluation):

    predictions = evaluation["predictions"]

    summary = evaluation["summary"]

    peaks = evaluation["peak_performance"]

    st.subheader("Actual vs Predicted Consumption")

    st.write(
        "Compare observed consumption against "
        "the Random Forest predictions across "
        "the final test dataset."
    )

    fig = create_actual_predicted_chart(
        predictions
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="diagnostics_actual_predicted"
    )

    st.caption(
        "Points above the diagonal indicate "
        "overprediction. Points below the diagonal "
        "indicate underprediction."
    )

    st.divider()


    st.subheader("Forecasting Performance Over Time")

    available_days = sorted(
        set(predictions.index.date)
    )

    selected_period = st.date_input(
        "Select test period",
        value=(
            available_days[0],
            available_days[-1]
        ),
        min_value=available_days[0],
        max_value=available_days[-1],
        key="diagnostics_date_range"
    )

    col1, col2 = st.columns(2)

    show_baseline = col1.checkbox(
        "Show persistence baseline",
        value=False,
        key="diagnostics_show_baseline"
    )

    show_threshold = col2.checkbox(
        "Show peak threshold",
        value=True,
        key="diagnostics_show_threshold"
    )

    if isinstance(selected_period, (tuple, list)) \
            and len(selected_period) == 2:

        start_date, end_date = selected_period

        start = pd.Timestamp(start_date)

        end = (
            pd.Timestamp(end_date)
            + pd.Timedelta(days=1)
        )

        filtered_predictions = predictions.loc[
            (predictions.index >= start)
            & (predictions.index < end)
        ]

        if filtered_predictions.empty:

            st.warning(
                "No test observations are available "
                "for the selected period."
            )

        else:

            fig = create_test_predictions_chart(
                filtered_predictions,
                show_baseline=show_baseline,
                peak_threshold=(
                    peaks["threshold_wh"]
                    if show_threshold
                    else None
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="diagnostics_test_predictions"
            )

            st.caption(
                f"Displaying "
                f"{len(filtered_predictions):,} "
                f"test observations."
            )

    else:

        st.info(
            "Select both a start and end date."
        )

    st.divider()


    st.subheader("Residual Analysis")

    residuals = summary["residual_summary"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Residual",
        format_metric(
            residuals["mean"],
            suffix=" Wh"
        )
    )

    col2.metric(
        "Median Residual",
        format_metric(
            residuals["median"],
            suffix=" Wh"
        )
    )

    col3.metric(
        "Residual Standard Deviation",
        format_metric(
            residuals["standard_deviation"],
            suffix=" Wh"
        )
    )

    fig = create_residual_distribution_chart(
        predictions
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="diagnostics_residual_distribution"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Underpredictions",
        format_metric(
            residuals["underprediction_percent"],
            suffix="%"
        )
    )

    col2.metric(
        "Overpredictions",
        format_metric(
            residuals["overprediction_percent"],
            suffix="%"
        )
    )

    mean_residual = residuals["mean"]

    if mean_residual > 0:

        bias_description = (
            "The positive mean residual indicates "
            "net underprediction across the test set."
        )

    elif mean_residual < 0:

        bias_description = (
            "The negative mean residual indicates "
            "net overprediction across the test set."
        )

    else:

        bias_description = (
            "The mean residual is zero, indicating "
            "no net signed prediction error."
        )

    st.info(bias_description)

    st.caption(
        "A small mean residual does not necessarily "
        "indicate accurate individual predictions. "
        "Positive and negative errors can cancel out."
    )

    with st.expander("Detailed residual statistics"):

        residual_table = pd.DataFrame(
            list(residuals.items()),
            columns=["Statistic", "Value"]
        )

        st.dataframe(
            residual_table,
            hide_index=True,
            use_container_width=True
        )

    st.divider()


    st.subheader("Prediction Error by Hour")

    hourly_errors = calculate_hourly_errors(
        predictions
    )

    metric = st.radio(
        "Hourly error metric",
        ["MAE", "RMSE"],
        horizontal=True,
        key="diagnostics_hourly_metric"
    )

    fig = create_hourly_error_chart(
        hourly_errors,
        metric=metric
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="diagnostics_hourly_error_chart"
    )

    valid_errors = hourly_errors[metric].dropna()

    if not valid_errors.empty:

        worst_hour = int(valid_errors.idxmax())

        best_hour = int(valid_errors.idxmin())

        col1, col2 = st.columns(2)

        col1.metric(
            "Highest Error Hour",
            f"{worst_hour:02d}:00"
        )

        col2.metric(
            "Lowest Error Hour",
            f"{best_hour:02d}:00"
        )

        st.info(
            f"The highest {metric} occurs at "
            f"{worst_hour:02d}:00, with an error "
            f"of {valid_errors.loc[worst_hour]:,.2f} Wh."
        )

    with st.expander("Hourly error statistics"):

        st.dataframe(
            hourly_errors.round(2),
            use_container_width=True
        )


def render_model_interpretability(evaluation):

    importance = evaluation["feature_importance"]

    metadata = evaluation["metadata"]

    st.subheader("Feature Importance")

    st.write(
        "Explore which input features contribute "
        "most strongly to the Random Forest's "
        "predictive performance."
    )

    method = st.radio(
        "Feature importance method",
        ["Permutation", "Impurity"],
        horizontal=True,
        key="interpretability_method"
    )

    fig = create_feature_importance_chart(
        importance,
        method=method
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="interpretability_importance_chart"
    )

    if method == "Permutation":

        importance_column = (
            "permutation_importance_mean"
        )

        st.caption(
            "Permutation importance measures "
            "the increase in RMSE after shuffling "
            "a feature. Error bars represent "
            "standard deviations across repeated "
            "shuffles, not confidence intervals."
        )

    else:

        importance_column = "impurity_importance"

        st.caption(
            "Impurity importance measures the "
            "relative contribution of features "
            "to reducing impurity across the trees."
        )

    top_feature = importance.loc[
        importance[importance_column].idxmax(),
        "feature"
    ]

    st.info(
        f"The highest-ranked feature under "
        f"the selected method is {top_feature}."
    )

    st.warning(
        "Feature importance does not establish "
        "causality. Correlated features may share "
        "or obscure predictive importance."
    )

    with st.expander("Full feature importance results"):

        st.dataframe(
            importance.sort_values(
                importance_column,
                ascending=False
            ).round(4),
            hide_index=True,
            use_container_width=True
        )

    st.divider()


    st.subheader("Understanding the Input Features")

    feature_descriptions = {
        "lag_1":
            "Consumption during the previous hour.",

        "lag_2":
            "Consumption two hours earlier.",

        "lag_24":
            "Consumption at the same hour on "
            "the previous day.",

        "hour":
            "Hour of the forecast timestamp.",

        "day_of_week":
            "Day of the week of the forecast timestamp.",

        "month":
            "Month of the forecast timestamp.",

        "is_weekend":
            "Indicator for Saturday or Sunday.",

        "hour_sin":
            "Sine component of the daily time cycle.",

        "hour_cos":
            "Cosine component of the daily time cycle.",

        "day_sin":
            "Sine component of the weekly time cycle.",

        "day_cos":
            "Cosine component of the weekly time cycle."
    }

    feature_table = pd.DataFrame({
        "Feature": importance["feature"].tolist()
    })

    feature_table["Description"] = (
        feature_table["Feature"]
        .map(feature_descriptions)
        .fillna("See the feature engineering documentation.")
    )

    st.dataframe(
        feature_table,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    with st.expander("Why use cyclical time features?"):

        st.write(
            "Time is cyclical. For example, 23:00 "
            "and 00:00 are adjacent hours, even "
            "though their numerical values differ "
            "by 23."
        )

        st.latex(
            r"\sin\left(\frac{2\pi h}{24}\right)"
        )

        st.latex(
            r"\cos\left(\frac{2\pi h}{24}\right)"
        )

        st.write(
            "Sine and cosine transformations help "
            "represent the cyclical relationship "
            "between hours and days."
        )


    st.subheader("Optimised Model Hyperparameters")

    hyperparameters = metadata.get(
        "hyperparameters",
        {}
    )

    if hyperparameters:

        parameter_table = pd.DataFrame({
            "Parameter": list(hyperparameters.keys()),
            "Value": [
                str(value)
                for value in hyperparameters.values()
            ]
        })

        st.dataframe(
            parameter_table,
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info(
            "Hyperparameter information is not "
            "available in the model metadata."
        )

    with st.expander("View full model metadata"):

        st.json(metadata)


def render_model_limitations(evaluation):

    peaks = evaluation["peak_performance"]

    metadata = evaluation["metadata"]

    st.subheader("Extreme Consumption Performance")

    st.write(
        f"Extreme consumption is defined using "
        f"the training-derived threshold of "
        f"{peaks['threshold_operator']} "
        f"{peaks['threshold_wh']:,.0f} Wh."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Actual Peaks",
        peaks["actual_peaks"]
    )

    col2.metric(
        "Predicted Peaks",
        peaks["predicted_peaks"]
    )

    col3.metric(
        "Correctly Detected",
        peaks["true_positives"]
    )

    col4.metric(
        "Peak Recall",
        f'{peaks["recall"] * 100:.2f}%'
    )

    fig = create_peak_confusion_matrix(peaks)

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="limitations_confusion_matrix"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Precision",
        f'{peaks["precision"] * 100:.2f}%'
    )

    col2.metric(
        "Recall",
        f'{peaks["recall"] * 100:.2f}%'
    )

    col3.metric(
        "F1-score",
        f'{peaks["f1_score"]:.3f}'
    )

    st.warning(
        f"The model missed "
        f"{peaks['false_negatives']} actual "
        f"extreme consumption events in the "
        f"test dataset. EnergyLens is not suitable "
        f"for reliable peak consumption alerts."
    )

    st.divider()


    st.subheader("Error by Consumption Category")

    normal_mae = peaks["normal_consumption_mae"]

    peak_mae = peaks["peak_consumption_mae"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Normal Consumption MAE",
        format_metric(
            normal_mae,
            suffix=" Wh"
        )
    )

    col2.metric(
        "Extreme Consumption MAE",
        format_metric(
            peak_mae,
            suffix=" Wh"
        )
    )

    if (
        normal_mae is not None
        and peak_mae is not None
        and normal_mae > 0
    ):

        error_ratio = peak_mae / normal_mae

        st.info(
            f"Mean absolute error during extreme "
            f"consumption is {error_ratio:.2f} "
            f"times the error during normal consumption."
        )

    st.divider()


    st.subheader("Known Model Limitations")

    limitations = metadata.get(
        "limitations",
        []
    )

    if limitations:

        for limitation in limitations:

            st.markdown(f"- {limitation}")

    else:

        st.markdown("""
        - Trained on data from a single household.
        - Limited seasonal coverage.
        - Poor extreme consumption prediction.
        - Requires recent hourly consumption readings.
        - Generalisability to other households
          has not been established.
        """)

    st.divider()

    st.subheader("Appropriate and Inappropriate Use")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Appropriate use")

        st.markdown("""
        - Exploring historical consumption patterns.
        - Demonstrating machine learning forecasting.
        - Educational time-series analysis.
        - Investigating one-hour-ahead predictions
          under conditions similar to the training data.
        """)

    with col2:

        st.markdown("#### Inappropriate use")

        st.markdown("""
        - Critical energy management decisions.
        - Reliable peak consumption alerts.
        - Safety-critical monitoring.
        - Guaranteed electricity cost predictions.
        - Unvalidated deployment across households.
        """)

    st.warning(
        "EnergyLens is a machine learning portfolio "
        "and educational application. Forecasts "
        "are estimates and should not be treated "
        "as guaranteed future consumption."
    )


    st.subheader("Future Model Improvements")

    improvements = pd.DataFrame({
        "Opportunity": [
            "Multi-household training data",
            "Longer seasonal coverage",
            "Peak-aware modelling",
            "Prediction intervals",
            "External validation",
            "Model monitoring"
        ],
        "Objective": [
            "Improve generalisability",
            "Capture annual consumption patterns",
            "Improve extreme consumption forecasting",
            "Communicate forecast uncertainty",
            "Evaluate performance on unseen households",
            "Identify performance degradation over time"
        ]
    })

    st.dataframe(
        improvements,
        hide_index=True,
        use_container_width=True
    )


def render_evaluation_downloads(evaluation):

    st.divider()

    st.subheader("Download Evaluation Results")

    st.caption(
        "Download the original model evaluation "
        "results for independent inspection."
    )

    report = {
        "metadata": evaluation["metadata"],
        "evaluation_summary": evaluation["summary"],
        "peak_performance": evaluation["peak_performance"]
    }

    report_json = json.dumps(
        report,
        indent=4,
        allow_nan=False
    )

    predictions_csv = (
        evaluation["predictions"]
        .reset_index()
        .to_csv(index=False)
    )

    importance_csv = (
        evaluation["feature_importance"]
        .to_csv(index=False)
    )

    comparison_csv = (
        evaluation["model_comparison"]
        .to_csv(index=False)
    )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download Evaluation Report",
            data=report_json,
            file_name="energylens_evaluation_report.json",
            mime="application/json",
            use_container_width=True,
            key="download_evaluation_report"
        )

        st.download_button(
            label="Download Test Predictions",
            data=predictions_csv,
            file_name="energylens_test_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_test_predictions"
        )

    with col2:

        st.download_button(
            label="Download Feature Importance",
            data=importance_csv,
            file_name="energylens_feature_importance.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_feature_importance"
        )

        st.download_button(
            label="Download Model Comparison",
            data=comparison_csv,
            file_name="energylens_model_comparison.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_model_comparison"
        )



def render_model_performance_page():

    render_page_header(
        title="Model Performance",
        description=(
            "Explore the development, evaluation, "
            "interpretability and limitations of "
            "the EnergyLens forecasting model."
        ),
        eyebrow="Machine Learning Transparency"
    )

    try:

        evaluation = get_evaluation_data()

    except Exception as error:

        st.error(
            f"Unable to load model evaluation data: "
            f"{error}"
        )

        return

    summary = evaluation["summary"]

    st.caption(
        f'{summary["model_name"]} | '
        f'Version {summary["model_version"]}'
    )

    st.success(
        "Model and evaluation file integrity verified. "
        "Evaluation artifacts loaded and validated successfully."
    )

    st.divider()

    (
        overview_tab,
        development_tab,
        diagnostics_tab,
        interpretability_tab,
        limitations_tab
    ) = st.tabs([
        "Overview",
        "Development",
        "Diagnostics",
        "Interpretability",
        "Limitations"
    ])

    with overview_tab:

        render_performance_overview(evaluation)

    with development_tab:

        render_model_development(evaluation)

    with diagnostics_tab:

        render_model_diagnostics(evaluation)

    with interpretability_tab:

        render_model_interpretability(evaluation)

    with limitations_tab:

        render_model_limitations(evaluation)

    render_evaluation_downloads(evaluation)

