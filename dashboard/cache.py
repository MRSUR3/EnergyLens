
from pathlib import Path

import streamlit as st

from src.config import (
    SAMPLE_DATA_PATH,
    TRAINING_RANGE_PATH
)

from src.data_quality import load_training_range

from src.analytics import calculate_all_analytics


def get_file_signature(path):

    path = Path(path).resolve()

    file_info = path.stat()

    return (
        str(path),
        file_info.st_mtime_ns,
        file_info.st_size
    )


# ==========================================
# SAMPLE DATA CACHE
# ==========================================

@st.cache_data(
    show_spinner=False,
    max_entries=4
)
def _cached_sample_data(
    path,
    modified_time,
    file_size
):

    return Path(path).read_bytes()


def get_cached_sample_data():

    signature = get_file_signature(
        SAMPLE_DATA_PATH
    )

    return _cached_sample_data(*signature)


# ==========================================
# TRAINING RANGE CACHE
# ==========================================

@st.cache_data(
    show_spinner=False,
    max_entries=4
)
def _cached_training_range(
    path,
    modified_time,
    file_size
):

    return load_training_range(path)


def get_cached_training_range():

    signature = get_file_signature(
        TRAINING_RANGE_PATH
    )

    return _cached_training_range(*signature)


# ==========================================
# SESSION-LOCAL ANALYTICS CACHE
# ==========================================

def get_session_analytics():

    data = st.session_state.clean_data

    signature = st.session_state.dataset_signature

    if data is None or signature is None:

        raise ValueError(
            "No validated dataset is available."
        )

    cached_result = (
        st.session_state.analytics_result
    )

    cached_signature = (
        st.session_state.analytics_signature
    )

    if (
        cached_result is not None
        and cached_signature == signature
    ):
        return cached_result

    # Calculate analytics for the active dataset

    result = calculate_all_analytics(data)

    # Store only after successful calculation

    st.session_state.analytics_result = result

    st.session_state.analytics_signature = signature

    return result


# Shared public evaluation cache
from src.evaluation import EVALUATION_DIR, MODELS_DIR, load_evaluation_data
from src.model_integrity import verify_integrity_manifest


def get_evaluation_signatures():
    paths = (
        MODELS_DIR / "metadata.json",
        EVALUATION_DIR / "evaluation_summary_backup.json",
        EVALUATION_DIR / "test_predictions.csv",
        EVALUATION_DIR / "model_comparison.csv",
        EVALUATION_DIR / "feature_importance.csv",
        EVALUATION_DIR / "peak_performance.json",
    )
    return tuple(get_file_signature(path) for path in paths)


@st.cache_data(show_spinner=False, max_entries=2)
def _cached_evaluation_data(signatures):
    
    return load_evaluation_data()


def get_evaluation_data():
    signatures = get_evaluation_signatures()
    verify_integrity_manifest()
    result = _cached_evaluation_data(signatures)
    if signatures != get_evaluation_signatures():
        raise ValueError("Evaluation files changed during loading. Please retry.")
    return result
