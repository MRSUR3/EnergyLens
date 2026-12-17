
import streamlit as st


def initialise_session_state():

    defaults = {
        "raw_data": None,
        "clean_data": None,
        "forecast_result": None,
        "dataset_name": None,
        "dataset_signature": None,
        "validation_error": None,
        "analytics_result": None,
        "analytics_signature": None,
        "data_source": "Upload CSV",
        "navigation_page": "Overview",
        "upload_generation": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value

def clear_analytics():

    st.session_state.analytics_result = None

    st.session_state.analytics_signature = None

def clear_forecast():

    st.session_state.forecast_result = None


def clear_dataset():

    st.session_state.raw_data = None

    st.session_state.clean_data = None

    st.session_state.dataset_name = None

    st.session_state.dataset_signature = None

    st.session_state.validation_error = None

    clear_forecast()

    clear_analytics()


def store_validated_data(
    raw_data,
    clean_data,
    dataset_name,
    dataset_signature
):

    previous_signature = (
        st.session_state.dataset_signature
    )

    if previous_signature != dataset_signature:

        clear_forecast()

        clear_analytics()

    st.session_state.raw_data = raw_data.copy()

    st.session_state.clean_data = clean_data.copy()

    st.session_state.dataset_name = dataset_name

    st.session_state.dataset_signature = (
        dataset_signature
    )

    st.session_state.validation_error = None


def reset_workspace():

    clear_dataset()

    st.session_state.data_source = "Upload CSV"

    st.session_state.navigation_page = "Overview"

    st.session_state.upload_generation += 1

