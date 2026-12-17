
import logging

import streamlit as st

from src.prediction import load_model

from dashboard.theme import (
    APP_NAME,
    load_custom_styles
)

from dashboard.state import initialise_session_state

from dashboard.sidebar import (
    render_sidebar,
    render_dataset_status
)

from dashboard.components import render_footer

from dashboard.overview import render_overview_page

from dashboard.consumption_analytics import (
    render_consumption_analytics_page
)

from dashboard.model_performance import (
    render_model_performance_page
)

from dashboard.about import render_about_page


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_custom_styles()

initialise_session_state()


# ==========================================
# SIDEBAR AND NAVIGATION
# ==========================================

page, sidebar_status = render_sidebar()


# ==========================================
# PAGE ROUTING
# ==========================================

if page == "Overview":

    try:
        model = load_model()
    except Exception:
        logging.getLogger(__name__).exception(
            "Unable to load the verified forecasting model."
        )
        model = None

    render_overview_page(model)

elif page == "Consumption Analytics":

    render_consumption_analytics_page()

elif page == "Model Performance":

    render_model_performance_page()

elif page == "About EnergyLens":

    render_about_page()


# ==========================================
# SIDEBAR STATUS
# ==========================================

with sidebar_status:

    render_dataset_status()


# ==========================================
# FOOTER
# ==========================================

render_footer()
