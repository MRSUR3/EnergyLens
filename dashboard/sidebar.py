
import hashlib

from pathlib import Path

import streamlit as st

from dashboard.components import render_brand

from dashboard.theme import APP_VERSION

from dashboard.state import (
    clear_dataset,
    store_validated_data,
    reset_workspace
)

from src.preprocessing import preprocess_data
from src.data_io import read_consumption_csv
from dashboard.cache import get_cached_sample_data

BASE_DIR = Path(__file__).resolve().parent.parent

PAGES = [
    "Overview",
    "Consumption Analytics",
    "Model Performance",
    "About EnergyLens"
]

def calculate_dataset_signature(
    file_bytes,
    dataset_name,
    source
):

    sha256 = hashlib.sha256()

    sha256.update(source.encode("utf-8"))

    sha256.update(b"\x00")

    sha256.update(dataset_name.encode("utf-8"))

    sha256.update(b"\x00")

    sha256.update(file_bytes)

    return sha256.hexdigest()


def process_dataset(
    file_bytes,
    dataset_name,
    source
):

    signature = calculate_dataset_signature(
        file_bytes,
        dataset_name,
        source
    )

    # Reuse an unchanged, validated dataset.

    if (
        st.session_state.dataset_signature == signature
        and st.session_state.clean_data is not None
    ):

        return

    # Avoid repeatedly validating the same invalid file.

    if (
        st.session_state.dataset_signature == signature
        and st.session_state.validation_error is not None
    ):

        return

    clear_dataset()

    try:

        raw_data = read_consumption_csv(file_bytes)

        clean_data = preprocess_data(raw_data)

    except Exception as error:

        st.session_state.dataset_signature = signature

        st.session_state.validation_error = (
            f"Unable to load dataset: {error}"
        )

        return

    store_validated_data(
        raw_data=raw_data,
        clean_data=clean_data,
        dataset_name=dataset_name,
        dataset_signature=signature
    )


def render_data_source_controls():

    st.subheader("Data workspace")

    source = st.radio(
        "Select your data source",
        [
            "Upload CSV",
            "Use sample data"
        ],
        key="data_source",
        on_change=clear_dataset
    )

    if source == "Upload CSV":

        uploader_key = (
            "consumption_upload_"
            f"{st.session_state.upload_generation}"
        )

        uploaded_file = st.file_uploader(
            "Upload consumption data",
            type=["csv"],
            key=uploader_key,
            help=(
                "Upload a CSV containing date and "
                "Appliances columns, with at least "
                "24 consecutive hourly readings."
            )
        )

        if uploaded_file is None:

            clear_dataset()

        else:

            process_dataset(
                file_bytes=uploaded_file.getvalue(),
                dataset_name=uploaded_file.name,
                source=source
            )

    else:

        try:

            file_bytes = get_cached_sample_data()

        except OSError:

            clear_dataset()

            st.session_state.validation_error = (
                "The sample dataset could not be loaded."
            )

        else:

            process_dataset(
                file_bytes=file_bytes,
                dataset_name="Sample consumption",
                source=source
            )


def render_dataset_status():

    if st.session_state.validation_error is not None:

        st.error(
            st.session_state.validation_error
        )

        return

    data = st.session_state.clean_data

    if data is None:

        st.info("No active dataset.")

        return

    st.success("Dataset ready")

    with st.container(border=True):

        st.caption("Active dataset")

        st.text(
            st.session_state.dataset_name
        )

        st.caption(
            f"{len(data):,} hourly observations"
        )

        st.caption(
            f"{len(data) / 24:.1f} days of history"
        )

        st.caption(
            f"{data.index.min():%d %b %Y, %H:%M}"
            " — "
            f"{data.index.max():%d %b %Y, %H:%M}"
        )

    if st.session_state.forecast_result is not None:

        st.caption("✓ Forecast available")

    else:

        st.caption("Forecast not generated")


def render_sidebar():

    with st.sidebar:

        render_brand()

        st.divider()

        st.subheader("Navigation")

        page = st.radio(
            "Go to",
            PAGES,
            key="navigation_page",
            label_visibility="collapsed"
        )

        st.divider()

        render_data_source_controls()

        status_container = st.container()

        st.divider()

        st.button(
            "Reset workspace",
            icon=":material/restart_alt:",
            use_container_width=True,
            on_click=reset_workspace
        )

        st.divider()

        st.caption(f"Version {APP_VERSION}")

    return page, status_container

