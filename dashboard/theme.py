
from pathlib import Path

import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

STYLES_PATH = BASE_DIR / "assets" / "styles.css"


APP_NAME = "EnergyLens"

APP_VERSION = "1.0.0"

APP_TAGLINE = (
    "Energy intelligence through machine learning"
)


def load_custom_styles():

    if not STYLES_PATH.is_file():
        return

    css = STYLES_PATH.read_text(
        encoding="utf-8"
    )

    st.html(f"<style>{css}</style>")

CHART_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "energylens_chart",
        "scale": 2
    }
}