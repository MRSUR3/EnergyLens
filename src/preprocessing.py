
import numpy as np
import pandas as pd

from src.config import (
    REQUIRED_COLUMNS,
    MIN_HISTORY_HOURS,
    MAX_CONSUMPTION_WH
)


def preprocess_data(data):

    # 1. Validate input type

    if not isinstance(data, pd.DataFrame):

        raise ValueError(
            "Input data must be a pandas DataFrame."
        )

    df = data.copy()

    # 2. Validate dataset structure

    if df.empty:

        raise ValueError(
            "The dataset is empty."
        )

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names detected."
        )

    for column in REQUIRED_COLUMNS:

        if column not in df.columns:

            raise ValueError(
                f"Missing required column: {column}"
            )

    df = df[REQUIRED_COLUMNS].copy()

    # 3. Validate timestamps

    parsed_timestamps = []

    for value in df["date"]:

        try:

            timestamp = pd.Timestamp(value)

        except (ValueError, TypeError, OverflowError):

            raise ValueError(
                "Invalid or missing timestamps."
            ) from None

        if pd.isna(timestamp):

            raise ValueError(
                "Invalid or missing timestamps."
            )

        if timestamp.tzinfo is not None:

            raise ValueError(
                "Timezone-aware timestamps are not "
                "supported. Use local timestamps "
                "without timezone offsets."
            )

        parsed_timestamps.append(timestamp)

    try:

        df["date"] = pd.to_datetime(
            parsed_timestamps,
            errors="raise"
        )

    except (ValueError, TypeError, OverflowError):

        raise ValueError(
            "Invalid or unsupported timestamps."
        ) from None

    # 4. Validate consumption values

    df["Appliances"] = pd.to_numeric(
        df["Appliances"],
        errors="coerce"
    ).astype(float)

    if not np.isfinite(df["Appliances"]).all():

        raise ValueError(
            "Invalid or missing consumption values."
        )

    if (df["Appliances"] < 0).any():

        raise ValueError(
            "Consumption cannot be negative."
        )

    if (
        df["Appliances"] > MAX_CONSUMPTION_WH
    ).any():

        raise ValueError(
            "Consumption values exceed the supported "
            "numerical range. Check the measurement units."
        )

    # 5. Validate timestamp uniqueness

    if df["date"].duplicated().any():

        raise ValueError(
            "Duplicate timestamps detected."
        )

    # 6. Sort chronologically

    df = df.set_index("date").sort_index()

    # 7. Validate hourly alignment

    if not (
        df.index == df.index.floor("h")
    ).all():

        raise ValueError(
            "Timestamps must be aligned to full hours."
        )

    # 8. Validate minimum history

    if len(df) < MIN_HISTORY_HOURS:

        raise ValueError(
            "At least 24 hourly observations are required."
        )

    # 9. Validate hourly continuity

    time_differences = (
        df.index.to_series().diff().dropna()
    )

    if not (
        time_differences == pd.Timedelta(hours=1)
    ).all():

        raise ValueError(
            "Data must contain consecutive hourly readings."
        )

    return df
