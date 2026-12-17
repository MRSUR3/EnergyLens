
import json
import math

from pathlib import Path
from src.config import (
    RECOMMENDED_HISTORY_HOURS
)

TRAINING_RANGE_PATH = (
    Path(__file__).resolve().parent.parent
    / "evaluation"
    / "training_range.json"
)


def load_training_range(path=None):

    path = (
        TRAINING_RANGE_PATH
        if path is None
        else Path(path)
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        reference = json.load(file)

    minimum = float(
        reference["training_min_wh"]
    )

    maximum = float(
        reference["training_max_wh"]
    )

    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum < 0
        or maximum < minimum
    ):

        raise ValueError(
            "Invalid training consumption range."
        )

    return minimum, maximum



def generate_data_quality_warnings(
    data,
    training_min=None,
    training_max=None
):

    warnings = []

    consumption = data["Appliances"]

    # Limited historical coverage

    if len(data) < RECOMMENDED_HISTORY_HOURS:

        warnings.append(
            "Less than seven days of historical data "
            "are available. Weekly consumption patterns "
            "may not be representative."
        )

    # All-zero consumption

    if (consumption == 0).all():

        warnings.append(
            "All consumption readings are zero. "
            "The model may not reliably forecast "
            "this consumption pattern."
        )

    # Constant non-zero consumption

    elif consumption.nunique() == 1:

        warnings.append(
            "Consumption readings are constant. "
            "This may indicate unusual appliance "
            "usage or a data collection issue."
        )

    # Compare against the training consumption range.

    if (
        training_min is not None
        and training_max is not None
    ):

        outside_range = (
            (consumption < training_min)
            | (consumption > training_max)
        )

        count = int(outside_range.sum())

        if count > 0:

            percentage = (
                count / len(consumption)
            ) * 100

            warnings.append(
                f"{count:,} readings ({percentage:.1f}%) "
                "fall outside the model's historical "
                "training consumption range. Forecast "
                "reliability may be reduced."
            )

    return warnings
