
import pytest
import pandas as pd
import numpy as np
from src.evaluation import load_evaluation_data


@pytest.fixture(scope="session")
def evaluation_data():

    return load_evaluation_data()

@pytest.fixture
def sample_data():

    dates = pd.date_range(
        start="2026-05-31 00:00:00",
        periods=24,
        freq="h"
    )

    consumption = np.arange(100, 340, 10)

    return pd.DataFrame({
        "date": dates,
        "Appliances": consumption
    })
