
import sys

from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))


from src.analytics import calculate_all_analytics

from src.preprocessing import preprocess_data


def measure(function, repeats=30):

    durations = []

    for _ in range(repeats):

        start = perf_counter()

        function()

        elapsed = perf_counter() - start

        durations.append(elapsed * 1000)

    return median(durations)


def benchmark_dataset(data, name):

    print(f"\nDATASET: {name}")

    print(f"Observations: {len(data):,}")

    print("-" * 50)

    # Simulate repeated calculations

    uncached_time = measure(
        lambda: calculate_all_analytics(data)
    )

    # Simulate an already populated session cache

    session_cache = {
        "signature": "benchmark-dataset",
        "analytics": calculate_all_analytics(data)
    }

    def retrieve_cached_analytics():

        if (
            session_cache["signature"]
            == "benchmark-dataset"
        ):

            return session_cache["analytics"]

        raise RuntimeError("Unexpected cache miss")

    cached_time = measure(
        retrieve_cached_analytics,
        repeats=1000
    )

    improvement = (
        1 - cached_time / uncached_time
    ) * 100

    print(
        f"Uncached analytics: "
        f"{uncached_time:.6f} ms"
    )

    print(
        f"Cached retrieval: "
        f"{cached_time:.6f} ms"
    )

    print(
        f"Operation latency reduction: "
        f"{improvement:.4f}%"
    )


def main():

    raw_data = pd.read_csv(
        BASE_DIR / "data" / "sample_consumption.csv"
    )

    clean_data = preprocess_data(raw_data)

    print("ENERGYLENS CACHE BENCHMARK")

    print("=" * 50)

    benchmark_dataset(
        clean_data,
        "Original sample"
    )

    # Synthetic larger dataset for stress testing

    large_data = pd.concat(
        [clean_data] * 52,
        ignore_index=True
    )

    large_data.index = pd.date_range(
        start=clean_data.index.min(),
        periods=len(large_data),
        freq="h",
        name="date"
    )

    benchmark_dataset(
        large_data,
        "Synthetic extended history"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
