
import streamlit as st
import plotly.graph_objects as go

from dashboard.components import render_page_header
from dashboard.cache import get_evaluation_data


def render_project_overview(evaluation):

    summary = evaluation["summary"] if evaluation is not None else None

    with st.container(border=True):

        st.subheader(
            "Understanding energy. Anticipating demand."
        )

        st.write(
            "EnergyLens is an end-to-end machine learning "
            "project designed to explore historical appliance "
            "energy consumption and forecast demand for the "
            "next hour."
        )

        st.write(
            "The project combines statistical analysis, "
            "feature engineering, predictive modelling "
            "and interactive application development."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Forecast horizon",
            f'{summary["forecast_horizon_hours"]} hour(s)' if summary is not None else "N/A"
        )

        col2.metric(
            "RMSE improvement",
            f'{summary["rmse_improvement_percent"]:.2f}%' if summary is not None else "N/A"
        )

        col3.metric(
            "Model features",
            len(evaluation["feature_importance"]) if evaluation is not None else "N/A"
        )

        st.caption(
            "RMSE improvement is measured against the "
            "persistence baseline on the held-out test set."
        )


def render_problem_statement():

    st.header("The Problem")

    st.write(
        "Energy consumption varies throughout the day "
        "in response to household activities, appliance "
        "usage and recurring behavioural patterns."
    )

    st.write(
        "Understanding these patterns can support "
        "energy awareness and provide a foundation "
        "for demand forecasting."
    )

    st.subheader("Research question")

    st.info(
        "Can historical appliance energy consumption "
        "and temporal patterns be used to predict "
        "energy consumption for the next hour more "
        "accurately than a persistence baseline?"
    )

    st.subheader("Project objectives")

    st.markdown("""
    - Explore historical appliance consumption patterns.
    - Develop meaningful time-series features.
    - Establish a simple forecasting baseline.
    - Compare and optimise machine learning models.
    - Evaluate performance on unseen chronological data.
    - Investigate model errors and limitations.
    - Build an accessible forecasting application.
    """)


def render_dataset_overview():

    st.header("The Dataset")

    st.write(
        "EnergyLens uses the Appliances Energy Prediction "
        "dataset from the UCI Machine Learning Repository."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original observations",
        "19,735"
    )

    col2.metric(
        "Original variables",
        "29"
    )

    col3.metric(
        "Recording interval",
        "10 min"
    )

    st.markdown("""
    **Dataset characteristics**

    - Residential building located in Belgium.
    - Historical observations from January to May 2016.
    - Appliance energy consumption measured in Wh.
    - Indoor environmental measurements.
    - External weather observations.
    """)

    st.subheader("Data preparation")

    st.write(
        "The original ten-minute observations were "
        "aggregated into hourly energy consumption "
        "readings. Incomplete hourly intervals were "
        "excluded."
    )

    st.write(
        "Historical consumption and calendar features "
        "were then constructed for one-hour-ahead "
        "forecasting."
    )

    st.caption(
        "The model predicts appliance energy consumption, "
        "not total household electricity demand."
    )

    st.link_button(
        "Explore the original dataset",
        "https://archive.ics.uci.edu/dataset/374/"
        "appliances+energy+prediction"
    )


def render_methodology():

    st.header("Development Methodology")

    stages = [
        (
            "01",
            "Data preparation",
            "Data cleaning, timestamp processing and "
            "hourly consumption aggregation."
        ),
        (
            "02",
            "Exploratory data analysis",
            "Investigation of consumption distributions, "
            "temporal patterns and feature relationships."
        ),
        (
            "03",
            "Baseline modelling",
            "Establishment of persistence and linear "
            "regression benchmarks."
        ),
        (
            "04",
            "Feature engineering",
            "Development of historical lag features, "
            "calendar variables and cyclical encodings."
        ),
        (
            "05",
            "Model experimentation",
            "Comparison of regression, tree-based "
            "and ensemble learning approaches."
        ),
        (
            "06",
            "Hyperparameter optimisation",
            "Randomised hyperparameter search using "
            "time-series cross-validation."
        ),
        (
            "07",
            "Final evaluation",
            "Held-out test evaluation, residual analysis "
            "and investigation of extreme consumption."
        ),
        (
            "08",
            "Application development",
            "Interactive dashboard development, modular "
            "software architecture and automated testing."
        )
    ]

    for number, title, description in stages:

        with st.container(border=True):

            col1, col2 = st.columns([1, 8])

            with col1:

                st.markdown(f"### :green[{number}]")

            with col2:

                st.markdown(f"**{title}**")

                st.write(description)

    st.subheader("Chronological data splitting")

    st.write(
        "The dataset was divided chronologically into "
        "training, validation and test sets to preserve "
        "the temporal structure of the forecasting problem."
    )

    st.progress(0.70, text="Training — 70%")

    st.progress(0.15, text="Validation — 15%")

    st.progress(0.15, text="Testing — 15%")

    st.caption(
        "Approximate split proportions. The final model "
        "was fitted using training and validation data "
        "after model selection."
    )

    st.write(
        "Evaluation represents rolling one-hour-ahead "
        "forecasting, where actual historical readings "
        "are available before each prediction."
    )


def render_research_findings(evaluation):

    if evaluation is None:
        st.header("Key Research Findings")
        st.info("Validated evaluation results are currently unavailable.")
        return

    summary = evaluation["summary"]
    metrics = summary["test_metrics"]
    baseline_rmse = summary["baseline_metrics"]["RMSE"]
    model_rmse = metrics["RMSE"]
    improvement = summary["rmse_improvement_percent"]
    peaks = evaluation["peak_performance"]

    st.header("Key Research Findings")

    st.write(
        "The optimised Random Forest model was selected "
        "as the final forecasting model following "
        "experimentation and validation."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test MAE (Wh)", f'{metrics["MAE"]:,.2f}')

    col2.metric("Test RMSE (Wh)", f'{model_rmse:,.2f}')

    col3.metric("Test R²", f'{metrics["R2"]:.3f}')

    st.subheader("Performance against the baseline")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=[baseline_rmse, model_rmse],
            y=[
                "Persistence baseline",
                summary["model_name"]
            ],
            orientation="h",
            marker_color=[
                "#94A3B8",
                "#34D399"
            ],
            text=[
                f"{baseline_rmse:,.2f} Wh",
                f"{model_rmse:,.2f} Wh"
            ],
            textposition="auto",
            hovertemplate=(
                "%{y}<br>"
                "RMSE: %{x:.2f} Wh"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        height=260,
        margin=dict(
            l=20,
            r=30,
            t=20,
            b=50
        ),
        xaxis=dict(
            title="Test RMSE (Wh)",
            range=[0, max(1, baseline_rmse, model_rmse) * 1.15],
            gridcolor="#334155"
        ),
        yaxis=dict(
            autorange="reversed"
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={"displaylogo": False},
        key="about_model_comparison"
    )

    if improvement > 0:
        st.success(f"The final model reduced test RMSE by {improvement:.2f}% compared with the persistence baseline.")
    elif improvement < 0:
        st.warning(f"The final model increased test RMSE by {abs(improvement):.2f}% compared with the persistence baseline.")
    else:
        st.info("The final model matched the persistence baseline RMSE.")

    st.subheader("What the experiments revealed")

    findings = [
        (
            "Historical consumption matters",
            "Recent consumption readings were among "
            "the most influential predictive features."
        ),
        (
            "Temporal patterns provide useful information",
            "Cyclical time features improved performance "
            "during feature experimentation."
        ),
        (
            "More features do not always improve a model",
            "Adding every engineered feature reduced "
            "performance compared with a more selective "
            "feature set."
        ),
        (
            "Optimisation improved generalisation",
            "Hyperparameter tuning reduced the "
            "Random Forest validation error."
        ),
        (
            "Extreme consumption remains difficult",
            f"The final model detected {peaks['true_positives']} of "
            f"{peaks['actual_peaks']} observed extreme consumption events "
            "in the held-out test set."
        )
    ]

    for title, description in findings:

        with st.container(border=True):

            st.markdown(f"**{title}**")

            st.write(description)

    st.caption(
        "Visit the Model Performance page for detailed "
        "evaluation metrics, residual analysis, feature "
        "importance and peak consumption analysis."
    )


def render_application_architecture():

    st.header("Application Architecture")

    st.write(
        "EnergyLens separates data processing, model "
        "inference, evaluation and presentation into "
        "reusable software modules."
    )

    architecture = {
        "Data preprocessing":
            "Validates and prepares hourly consumption data.",

        "Feature engineering":
            "Constructs historical and temporal model inputs.",

        "Prediction engine":
            "Loads the trained model and generates forecasts.",

        "Historical analytics":
            "Calculates consumption summaries and patterns.",

        "Evaluation module":
            "Loads and validates offline model evaluation artifacts.",

        "Visualisation layer":
            "Produces interactive analytical charts.",

        "Dashboard layer":
            "Manages navigation, session state and user interactions."
    }

    for name, description in architecture.items():

        with st.container(border=True):

            st.markdown(f"**{name}**")

            st.write(description)

    st.subheader("Software quality")

    st.markdown("""
    EnergyLens incorporates:

    - Modular Python development.
    - Automated unit and regression testing.
    - Model integrity verification.
    - Dataset validation and fingerprinting.
    - Session-state isolation.
    - Reproducible model inference.
    - Downloadable analytical results.
    """)


def render_technology_stack():

    st.header("Technology Stack")

    technologies = [
        (
            "Python",
            "Core programming language"
        ),
        (
            "Pandas & NumPy",
            "Data manipulation and numerical computing"
        ),
        (
            "Scikit-learn",
            "Machine learning and model optimisation"
        ),
        (
            "XGBoost",
            "Gradient boosting experimentation"
        ),
        (
            "Plotly",
            "Interactive data visualisation"
        ),
        (
            "Streamlit",
            "Web application development"
        ),
        (
            "Joblib",
            "Model serialisation and loading"
        ),
        (
            "Pytest",
            "Automated software testing"
        )
    ]

    for index in range(0, len(technologies), 2):

        columns = st.columns(2)

        for column, technology in zip(
            columns,
            technologies[index:index + 2]
        ):

            name, description = technology

            with column:

                with st.container(border=True):

                    st.markdown(f"**{name}**")

                    st.caption(description)


def render_responsible_ml():

    st.header("Responsible Machine Learning")

    st.warning(
        "EnergyLens is a research and portfolio application. "
        "It should not be used for safety-critical decisions "
        "or reliable peak consumption alerts."
    )

    limitations = [
        (
            "Limited household representation",
            "The model was trained using data from one "
            "residential building. Generalisation to other "
            "households has not been established."
        ),
        (
            "Limited seasonal coverage",
            "The dataset covers January to May 2016 "
            "and does not represent a complete annual cycle."
        ),
        (
            "Extreme consumption prediction",
            "The model struggles to predict unusually "
            "high energy consumption events."
        ),
        (
            "Historical data dependency",
            "Forecasting requires at least 24 consecutive "
            "hourly consumption readings."
        ),
        (
            "Forecast horizon",
            "The model was developed for one-hour-ahead "
            "forecasting, not multi-day energy forecasting."
        ),
        (
            "Changing consumption patterns",
            "Changes in household behaviour, appliances "
            "or environmental conditions may reduce "
            "forecasting performance."
        ),
        (
            "Exploratory analysis",
            "Some initial exploratory analysis used the "
            "full historical dataset. Although the test "
            "observations were excluded from model fitting "
            "and tuning, future studies should isolate "
            "the test set before exploratory analysis."
        )
    ]

    for title, description in limitations:

        with st.expander(title):

            st.write(description)

    st.subheader("Future research directions")

    st.markdown("""
    - Train and evaluate models across multiple households.
    - Include longer periods of seasonal observations.
    - Investigate specialised peak forecasting methods.
    - Develop calibrated prediction intervals.
    - Explore multi-step forecasting strategies.
    - Evaluate model drift and retraining strategies.
    """)

    st.subheader("Data handling")

    st.write(
        "Uploaded consumption data is processed within "
        "the active application session. EnergyLens "
        "does not implement permanent storage of "
        "uploaded datasets."
    )

    st.caption(
        "Forecasts are statistical estimates and "
        "do not guarantee future consumption values."
    )


def render_developer_profile():

    st.header("About the Developer")

    with st.container(border=True):

        st.subheader("Kagiso Morudu")

        st.caption(
            "Mathematics Graduate | Data Science | "
            "Machine Learning"
        )

        st.write(
            "I am a mathematics graduate with an interest "
            "in applying mathematical reasoning, statistical "
            "analysis and machine learning to real-world "
            "problems."
        )

        st.write(
            "My interests include predictive modelling, "
            "data-driven decision-making and developing "
            "accessible software applications that "
            "translate analytical insights into practical tools."
        )

        st.write(
            "EnergyLens was developed as an independent "
            "portfolio project to strengthen my understanding "
            "of time-series forecasting, model experimentation, "
            "responsible evaluation and end-to-end machine "
            "learning application development."
        )

        st.subheader("Areas of interest")

        st.markdown("""
        - Applied mathematics and statistics
        - Data science and machine learning
        - Predictive analytics
        - Artificial intelligence
        - Software application development
        - Mathematics education
        """)


def render_about_page():

    render_page_header(
        title="About EnergyLens",
        description=(
            "From raw energy consumption data to an "
            "interactive machine learning forecasting "
            "application."
        ),
        eyebrow="Project Case Study"
    )

    try:
        evaluation = get_evaluation_data()
    except Exception:
        evaluation = None
        st.warning("Evaluation artifacts could not be loaded or verified.")

    render_project_overview(evaluation)

    st.divider()

    render_problem_statement()

    st.divider()

    render_dataset_overview()

    st.divider()

    render_methodology()

    st.divider()

    render_research_findings(evaluation)

    st.divider()

    render_application_architecture()

    st.divider()

    render_technology_stack()

    st.divider()

    render_responsible_ml()

    st.divider()

    render_developer_profile()
