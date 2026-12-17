"""Local Streamlit benchmark for the real cache implementations.

Run from the EnergyLens project root:
    python -m streamlit run scripts/benchmark_session_cache.py

Uses only the bundled sample data and synthetic copies. Does not benchmark
browser rendering, chart rendering, network latency, or file upload.
Run in a separate Streamlit process because the public cache is cleared.
"""

import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dashboard.cache import (
    get_session_analytics,
    get_evaluation_data,
    _cached_evaluation_data,
)
from src.model_integrity import verify_integrity_manifest
from src.preprocessing import preprocess_data


def timed(function):
    start = perf_counter_ns()
    result = function()
    elapsed = (perf_counter_ns() - start) / 1_000_000
    return result, elapsed


def analytics_benchmark(data, label, repeats=10):
    cold_times, warm_times = [], []
    st.session_state.clean_data = data
    st.session_state.dataset_signature = f"benchmark:{label}:{len(data)}"

    try:
        for _ in range(repeats):
            st.session_state.analytics_result = None
            st.session_state.analytics_signature = None

            cold_result, cold_ms = timed(get_session_analytics)
            warm_result, warm_ms = timed(get_session_analytics)
            if cold_result is not warm_result:
                raise AssertionError("Expected the session-local cached result.")

            cold_times.append(cold_ms)
            warm_times.append(warm_ms)
    finally:
        for key in (
            "clean_data", "dataset_signature",
            "analytics_result", "analytics_signature"
        ):
            st.session_state.pop(key, None)

    cold, warm = median(cold_times), median(warm_times)
    return [
        f"Dataset: {label} ({len(data):,} rows)",
        f"Cold analytics (median of {repeats}): {cold:.6f} ms",
        f"Warm analytics (median of {repeats}): {warm:.6f} ms",
        f"Operation latency reduction: {(1 - warm / cold) * 100:.4f}%",
        "",
    ]


def evaluation_benchmark(repeats=3):
    cold_times, warm_times, integrity_times = [], [], []
    try:
        for _ in range(repeats):
            _cached_evaluation_data.clear()
            _, cold = timed(get_evaluation_data)
            _, warm = timed(get_evaluation_data)
            _, integrity = timed(verify_integrity_manifest)
            cold_times.append(cold)
            warm_times.append(warm)
            integrity_times.append(integrity)
    finally:
        _cached_evaluation_data.clear()

    return [
        f"Shared evaluation cache (median of {repeats}):",
        f"Cold evaluation: {median(cold_times):.6f} ms",
        f"Warm evaluation: {median(warm_times):.6f} ms",
        f"Standalone full-manifest verification: {median(integrity_times):.6f} ms",
        "Both cold and warm evaluation include integrity verification.",
    ]


def run_benchmark():
    sample = pd.read_csv(BASE_DIR / "data" / "sample_consumption.csv")
    clean_sample = preprocess_data(sample.copy())

    # A longer synthetic dataset with consecutive hourly timestamps.
    # Do not treat repeated readings as additional real observations.
    extended = pd.concat([sample] * 52, ignore_index=True)
    extended["date"] = pd.date_range(
        start=clean_sample.index.min(), periods=len(extended), freq="h"
    )
    clean_extended = preprocess_data(extended)

    lines = [
        "ENERGYLENS SESSION AND EVALUATION CACHE BENCHMARK",
        "=" * 58,
        f"Python: {platform.python_version()}",
        f"Streamlit: {st.__version__}",
        f"Platform: {platform.platform()}",
        "Timing: elapsed operation time, not end-to-end page latency",
        "",
    ]
    lines.extend(analytics_benchmark(clean_sample, "Original sample"))
    lines.extend(analytics_benchmark(clean_extended, "Synthetic extended history"))
    lines.extend(evaluation_benchmark())
    return "\n".join(lines)


st.set_page_config(page_title="EnergyLens local benchmark")
st.title("EnergyLens local cache benchmark")
st.caption("Use this only in a separate local Streamlit process.")
if st.button("Run benchmark", type="primary"):
    with st.spinner("Measuring cold and warm cache operations..."):
        try:
            st.session_state["benchmark_report"] = run_benchmark()
            print(st.session_state["benchmark_report"], flush=True)
        except Exception as error:
            st.session_state.pop("benchmark_report", None)
            st.exception(error)

if "benchmark_report" in st.session_state:
    report = st.session_state["benchmark_report"]
    st.code(report, language="text")
    st.download_button(
        "Download benchmark results", report,
        file_name="benchmark_session_cache.txt",
        mime="text/plain"
    )
