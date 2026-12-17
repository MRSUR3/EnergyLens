"""EnergyLens Phase 6.7.6.1: headless Streamlit startup and routing tests.

Place this file in EnergyLens/tests/ and run from the project root:
    python -m pytest tests/test_app_smoke.py -v
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
PAGES = (
    "Overview",
    "Consumption Analytics",
    "Model Performance",
    "About EnergyLens",
)


def start_app():
    """Start a fresh simulated app session with the existing local artifacts."""
    assert APP_PATH.is_file(), f"App entrypoint not found: {APP_PATH}"
    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    assert_healthy(app)
    return app


def assert_healthy(app):
    """Catch unhandled exceptions and handled errors rendered in the app."""
    assert not app.exception, [
        str(exception.value) for exception in app.exception
    ]
    assert not app.error, [
        str(error.value) for error in app.error
    ]


def get_navigation(app):
    """Match navigation by its complete set of page options, not widget index."""
    candidates = list(app.sidebar.radio) + list(app.sidebar.selectbox)
    matches = [
        widget for widget in candidates
        if all(
            any(str(option).endswith(page) for option in widget.options)
            for page in PAGES
        )
    ]
    assert len(matches) == 1, (
        "Could not uniquely identify the EnergyLens sidebar navigation. "
        f"Available radio/selectbox options: {[w.options for w in candidates]}. "
        "Inspect dashboard/sidebar.py and adapt the navigation selector."
    )
    return matches[0]


def test_app_starts_and_forecasting_engine_is_ready():
    app = start_app()
    get_navigation(app).set_value("Overview")
    app.run()
    assert_healthy(app)
    assert any(
        item.value == "Forecasting engine is ready."
        for item in app.success
    ), "The verified model did not report ready on Overview."
    # The key is defined in dashboard/overview.py.
    assert app.button(key="generate_forecast").label == (
        "Generate next-hour forecast"
    )


def test_all_four_navigation_pages_render():
    app = start_app()

    for page in (*PAGES, "Overview"):
        # Locate a fresh widget reference after every rerun.
        get_navigation(app).set_value(page)
        app.run()
        assert_healthy(app)
        assert get_navigation(app).value == page
        forecast_button_present = any(
            button.key == "generate_forecast" for button in app.button
        )
        assert forecast_button_present == (page == "Overview"), (
            f"Unexpected Overview forecast controls on {page}."
        )
