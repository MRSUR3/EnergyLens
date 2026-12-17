import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

MODELS_DIR = BASE_DIR / "models"


def load_json_file(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Required file not found: {path.name}"
        )

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def load_csv_file(path, required_columns):

    if not path.is_file():

        raise FileNotFoundError(
            f"Required file not found: {path.name}"
        )

    data = pd.read_csv(path)

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{path.name} is missing columns: "
            f"{missing_columns}"
        )

    if data.empty:

        raise ValueError(
            f"{path.name} contains no observations."
        )

    return data


def load_model_metadata():

    return load_json_file(
        MODELS_DIR / "metadata.json"
    )


def load_evaluation_summary():

    return load_json_file(
        EVALUATION_DIR / "evaluation_summary_backup.json"
    )


def load_peak_performance():

    return load_json_file(
        EVALUATION_DIR / "peak_performance.json"
    )


def load_model_comparison():

    return load_csv_file(
        EVALUATION_DIR / "model_comparison.csv",
        required_columns=[
            "model",
            "stage",
            "MAE",
            "RMSE",
            "R2",
            "evaluation_set"
        ]
    )


def load_feature_importance():

    return load_csv_file(
        EVALUATION_DIR / "feature_importance.csv",
        required_columns=[
            "feature",
            "impurity_importance",
            "permutation_importance_mean",
            "permutation_importance_std"
        ]
    )


def load_test_predictions():

    data = load_csv_file(
        EVALUATION_DIR / "test_predictions.csv",
        required_columns=[
            "date",
            "actual_wh",
            "predicted_wh",
            "persistence_wh",
            "residual_wh",
            "absolute_error_wh",
            "squared_error_wh"
        ]
    )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    if data["date"].isna().any():

        raise ValueError(
            "Invalid test prediction timestamps."
        )

    if data["date"].duplicated().any():

        raise ValueError(
            "Duplicate test prediction timestamps."
        )

    numeric_columns = [
        "actual_wh",
        "predicted_wh",
        "persistence_wh",
        "residual_wh",
        "absolute_error_wh",
        "squared_error_wh"
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if not np.isfinite(
        data[numeric_columns].to_numpy()
    ).all():

        raise ValueError(
            "Test predictions contain invalid numeric values."
        )

    consumption_columns = [
        "actual_wh",
        "predicted_wh",
        "persistence_wh"
    ]

    if (data[consumption_columns] < 0).any().any():

        raise ValueError(
            "Consumption values cannot be negative."
        )

    expected_residuals = (
        data["actual_wh"] - data["predicted_wh"]
    )

    if not np.allclose(
        data["residual_wh"],
        expected_residuals
    ):

        raise ValueError(
            "Exported residuals are inconsistent."
        )

    if not np.allclose(
        data["absolute_error_wh"],
        expected_residuals.abs()
    ):

        raise ValueError(
            "Exported absolute errors are inconsistent."
        )

    if not np.allclose(
        data["squared_error_wh"],
        expected_residuals ** 2
    ):

        raise ValueError(
            "Exported squared errors are inconsistent."
        )

    data = data.set_index("date").sort_index()

    return data


def get_test_metrics_comparison(summary):

    comparison = pd.DataFrame({
        "Persistence": summary["baseline_metrics"],
        "Random Forest": summary["test_metrics"]
    }).T

    comparison = comparison[
        ["MAE", "RMSE", "R2"]
    ]

    comparison.index.name = "model"

    return comparison


def calculate_hourly_errors(predictions):

    hourly_errors = predictions.groupby(
        predictions.index.hour
    ).agg(
        MAE=("absolute_error_wh", "mean"),
        MSE=("squared_error_wh", "mean"),
        mean_residual=("residual_wh", "mean"),
        observations=("actual_wh", "count")
    )

    hourly_errors["RMSE"] = np.sqrt(
        hourly_errors["MSE"]
    )

    hourly_errors = hourly_errors.drop(
        columns="MSE"
    )

    hourly_errors.index.name = "hour"

    return hourly_errors.reindex(range(24))


def calculate_consumption_level_errors(
    predictions,
    low_threshold,
    high_threshold,
    peak_threshold,
    peak_operator=">="
):

    if not (
        0 < low_threshold
        < high_threshold
        < peak_threshold
    ):

        raise ValueError(
            "Consumption thresholds must be increasing."
        )

    if peak_operator not in (">=", ">"):

        raise ValueError("Invalid peak operator.")

    data = predictions.copy()

    actual = data["actual_wh"]

    if peak_operator == ">=":
        peak_mask = actual >= peak_threshold
    else:
        peak_mask = actual > peak_threshold

    data["consumption_level"] = np.select(
        [
            peak_mask,
            actual >= high_threshold,
            actual >= low_threshold
        ],
        [
            "Extreme",
            "High",
            "Medium"
        ],
        default="Low"
    )

    level_errors = data.groupby(
        "consumption_level"
    ).agg(
        MAE=("absolute_error_wh", "mean"),
        mean_residual=("residual_wh", "mean"),
        observations=("actual_wh", "count")
    )

    return level_errors.reindex(
        ["Low", "Medium", "High", "Extreme"]
    )


def validate_evaluation_artifacts(
    summary,
    predictions,
    peak_performance
):

    if len(predictions) != summary["test_observations"]:

        raise ValueError(
            "Test observation count does not match."
        )

    actual = predictions["actual_wh"].to_numpy()

    for column, metric_key in [
        ("predicted_wh", "test_metrics"),
        ("persistence_wh", "baseline_metrics")
    ]:

        predicted = predictions[column].to_numpy()

        residuals = actual - predicted

        mae = np.mean(np.abs(residuals))

        rmse = np.sqrt(np.mean(residuals ** 2))

        denominator = np.sum(
            (actual - actual.mean()) ** 2
        )

        if denominator == 0:

            r2 = 1.0 if np.all(
                residuals == 0
            ) else 0.0

        else:

            r2 = 1 - (
                np.sum(residuals ** 2) / denominator
            )

        expected = summary[metric_key]

        for metric, calculated in [
            ("MAE", mae),
            ("RMSE", rmse),
            ("R2", r2)
        ]:

            if not np.isclose(
                calculated,
                expected[metric],
                rtol=1e-6,
                atol=1e-6
            ):

                raise ValueError(
                    f"Inconsistent {metric_key}: {metric}"
                )

    threshold = peak_performance["threshold_wh"]

    operator = peak_performance["threshold_operator"]

    if operator == ">=":

        actual_peaks = (
            predictions["actual_wh"] >= threshold
        )

        predicted_peaks = (
            predictions["predicted_wh"] >= threshold
        )

    elif operator == ">":

        actual_peaks = (
            predictions["actual_wh"] > threshold
        )

        predicted_peaks = (
            predictions["predicted_wh"] > threshold
        )

    else:

        raise ValueError("Invalid peak threshold operator.")

    calculated_counts = {
        "actual_peaks": int(actual_peaks.sum()),
        "predicted_peaks": int(predicted_peaks.sum()),
        "true_positives": int(
            (actual_peaks & predicted_peaks).sum()
        ),
        "false_positives": int(
            (~actual_peaks & predicted_peaks).sum()
        ),
        "false_negatives": int(
            (actual_peaks & ~predicted_peaks).sum()
        ),
        "true_negatives": int(
            (~actual_peaks & ~predicted_peaks).sum()
        )
    }

    for key, value in calculated_counts.items():

        if value != peak_performance[key]:

            raise ValueError(
                f"Inconsistent peak count: {key}"
            )

    return True


def load_evaluation_data():

    metadata = load_model_metadata()

    summary = load_evaluation_summary()

    predictions = load_test_predictions()

    comparison = load_model_comparison()

    importance = load_feature_importance()

    peaks = load_peak_performance()

    validate_evaluation_artifacts(
        summary,
        predictions,
        peaks
    )

    if metadata.get("model_version") != summary["model_version"]:

        raise ValueError(
            "Model and evaluation versions do not match."
        )

    if importance["feature"].duplicated().any():

        raise ValueError(
            "Duplicate feature importance entries."
        )

    return {
        "metadata": metadata,
        "summary": summary,
        "predictions": predictions,
        "model_comparison": comparison,
        "feature_importance": importance,
        "peak_performance": peaks
    }


