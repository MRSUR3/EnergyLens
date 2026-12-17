
import sys

from pathlib import Path
from time import perf_counter
from statistics import median

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))


from src.preprocessing import preprocess_data

from src.feature_engineering import create_features

from src.prediction import (
    load_model,
    predict_consumption
)

from src.analytics import (
    calculate_summary,
    calculate_daily_consumption,
    calculate_hourly_profile,
    calculate_weekly_heatmap,
    calculate_weekday_weekend
)


def benchmark(name, function, repeats=10):

    durations = []

    for _ in range(repeats):

        start = perf_counter()

        function()

        elapsed = perf_counter() - start

        durations.append(elapsed * 1000)

    print(
        f"{name:<35}"
        f"{median(durations):>10.2f} ms"
    )


def main():

    raw_data = pd.read_csv(
        BASE_DIR / "data" / "sample_consumption.csv"
    )

    clean_data = preprocess_data(raw_data)

    print("\nENERGYLENS PERFORMANCE BENCHMARK")

    print("=" * 50)

    print(f"Observations: {len(raw_data)}")

    print("-" * 50)

    benchmark(
        "Data preprocessing",
        lambda: preprocess_data(raw_data)
    )

    benchmark(
        "Feature engineering",
        lambda: create_features(clean_data)
    )

    start = perf_counter()

    load_model()

    print(
        f"{'Initial model load':<35}"
        f"{(perf_counter() - start) * 1000:>10.2f} ms"
    )

    benchmark(
        "Cached model loading",
        load_model
    )

    benchmark(
        "Forecast generation",
        lambda: predict_consumption(raw_data)
    )

    benchmark(
        "Summary statistics",
        lambda: calculate_summary(clean_data)
    )

    benchmark(
        "Daily consumption",
        lambda: calculate_daily_consumption(clean_data)
    )

    benchmark(
        "Hourly profile",
        lambda: calculate_hourly_profile(clean_data)
    )

    benchmark(
        "Weekly heatmap",
        lambda: calculate_weekly_heatmap(clean_data)
    )

    benchmark(
        "Weekday/weekend comparison",
        lambda: calculate_weekday_weekend(clean_data)
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
