
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "test_datasets"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


base = pd.DataFrame({
    "date": pd.date_range(
        "2026-01-01",
        periods=24,
        freq="h"
    ),
    "Appliances": np.arange(100, 340, 10)
})


def save(data, filename):

    data.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )


# Valid dataset

save(base, "valid_24_hours.csv")


# Missing required column

save(
    base.drop(columns=["Appliances"]),
    "missing_column.csv"
)


# Negative consumption

data = base.copy()
data.loc[5, "Appliances"] = -100

save(data, "negative_consumption.csv")


# Missing consumption

data = base.copy()
data.loc[5, "Appliances"] = np.nan

save(data, "missing_consumption.csv")


# Duplicate timestamp

data = base.copy()
data.loc[5, "date"] = data.loc[4, "date"]

save(data, "duplicate_timestamp.csv")


# Missing hourly interval

save(
    base.drop(index=5),
    "missing_hour.csv"
)


# Insufficient history

save(
    base.head(10),
    "insufficient_history.csv"
)


# Timezone-aware timestamps

data = base.copy()
data["date"] = (
    data["date"].dt.tz_localize("UTC")
)

save(data, "timezone_aware.csv")


# All-zero consumption

data = base.copy()
data["Appliances"] = 0

save(data, "zero_consumption.csv")


# Constant consumption

data = base.copy()
data["Appliances"] = 300

save(data, "constant_consumption.csv")


# Unusually high consumption

data = base.copy()
data.loc[12, "Appliances"] = 100_000

save(data, "unusual_consumption.csv")


# Excessive numerical magnitude

data = base.copy()
data.loc[12, "Appliances"] = 10**12

save(data, "excessive_consumption.csv")


# Unsorted timestamps

save(
    base.sample(frac=1, random_state=42),
    "unsorted_timestamps.csv"
)


# Empty CSV

(OUTPUT_DIR / "empty.csv").write_bytes(b"")


# Malformed CSV

(OUTPUT_DIR / "malformed.csv").write_text(
    "date,Appliances\n"
    "2026-01-01 00:00:00,100,200",
    encoding="utf-8"
)


# Duplicate headers

(OUTPUT_DIR / "duplicate_headers.csv").write_text(
    "date,Appliances,Appliances\n"
    "2026-01-01 00:00:00,100,200",
    encoding="utf-8"
)


print(
    f"Test datasets generated in: {OUTPUT_DIR}"
)
