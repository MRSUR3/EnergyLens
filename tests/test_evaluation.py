
import copy
import json

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.prediction import load_model

from src.evaluation import (
    load_json_file,
    load_csv_file,
    load_evaluation_data,
    get_test_metrics_comparison,
    calculate_hourly_errors,
    calculate_consumption_level_errors,
    validate_evaluation_artifacts
)

def test_evaluation_data_structure(evaluation_data):

    expected_keys = {
        "metadata",
        "summary",
        "predictions",
        "model_comparison",
        "feature_importance",
        "peak_performance"
    }

    assert set(evaluation_data.keys()) == expected_keys


def test_missing_json_file(tmp_path):

    missing_file = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):

        load_json_file(missing_file)


def test_invalid_json_file(tmp_path):

    invalid_file = tmp_path / "invalid.json"

    invalid_file.write_text(
        "Invalid JSON",
        encoding="utf-8"
    )

    with pytest.raises(json.JSONDecodeError):

        load_json_file(invalid_file)


def test_missing_csv_file(tmp_path):

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):

        load_csv_file(
            missing_file,
            required_columns=["date"]
        )


def test_csv_missing_required_columns(tmp_path):

    file_path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "incorrect_column": [1, 2, 3]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="missing columns"):

        load_csv_file(
            file_path,
            required_columns=["date"]
        )


def test_empty_csv_file(tmp_path):

    file_path = tmp_path / "empty.csv"

    pd.DataFrame(
        columns=["date", "actual_wh"]
    ).to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="no observations"):

        load_csv_file(
            file_path,
            required_columns=["date", "actual_wh"]
        )


def test_prediction_index(evaluation_data):

    predictions = evaluation_data["predictions"]

    assert isinstance(
        predictions.index,
        pd.DatetimeIndex
    )

    assert predictions.index.is_monotonic_increasing

    assert predictions.index.is_unique

    assert not predictions.index.hasnans


def test_prediction_observation_count(evaluation_data):

    predictions = evaluation_data["predictions"]

    summary = evaluation_data["summary"]

    assert len(predictions) == summary["test_observations"]

    assert len(predictions) > 0


def test_prediction_error_calculations(evaluation_data):

    predictions = evaluation_data["predictions"]

    expected_residuals = (
        predictions["actual_wh"]
        - predictions["predicted_wh"]
    )

    np.testing.assert_allclose(
        predictions["residual_wh"],
        expected_residuals
    )

    np.testing.assert_allclose(
        predictions["absolute_error_wh"],
        np.abs(expected_residuals)
    )

    np.testing.assert_allclose(
        predictions["squared_error_wh"],
        expected_residuals ** 2
    )


def test_random_forest_metrics(evaluation_data):

    predictions = evaluation_data["predictions"]

    metrics = evaluation_data["summary"]["test_metrics"]

    actual = predictions["actual_wh"]

    predicted = predictions["predicted_wh"]

    assert mean_absolute_error(
        actual, predicted
    ) == pytest.approx(metrics["MAE"])

    assert np.sqrt(
        mean_squared_error(actual, predicted)
    ) == pytest.approx(metrics["RMSE"])

    assert r2_score(
        actual, predicted
    ) == pytest.approx(metrics["R2"])


def test_persistence_baseline_metrics(evaluation_data):

    predictions = evaluation_data["predictions"]

    metrics = evaluation_data["summary"]["baseline_metrics"]

    actual = predictions["actual_wh"]

    baseline = predictions["persistence_wh"]

    assert mean_absolute_error(
        actual, baseline
    ) == pytest.approx(metrics["MAE"])

    assert np.sqrt(
        mean_squared_error(actual, baseline)
    ) == pytest.approx(metrics["RMSE"])

    assert r2_score(
        actual, baseline
    ) == pytest.approx(metrics["R2"])


def test_baseline_improvements(evaluation_data):

    summary = evaluation_data["summary"]

    model = summary["test_metrics"]

    baseline = summary["baseline_metrics"]

    expected_mae_improvement = (
        (baseline["MAE"] - model["MAE"])
        / baseline["MAE"]
    ) * 100

    expected_rmse_improvement = (
        (baseline["RMSE"] - model["RMSE"])
        / baseline["RMSE"]
    ) * 100

    expected_r2_improvement = (
        model["R2"] - baseline["R2"]
    )

    assert summary["mae_improvement_percent"] == (
        pytest.approx(expected_mae_improvement)
    )

    assert summary["rmse_improvement_percent"] == (
        pytest.approx(expected_rmse_improvement)
    )

    assert summary["r2_absolute_improvement"] == (
        pytest.approx(expected_r2_improvement)
    )


def test_residual_summary(evaluation_data):

    residuals = evaluation_data["predictions"]["residual_wh"]

    summary = evaluation_data["summary"]["residual_summary"]

    assert summary["mean"] == pytest.approx(
        residuals.mean()
    )

    assert summary["median"] == pytest.approx(
        residuals.median()
    )

    assert summary["standard_deviation"] == pytest.approx(
        residuals.std(ddof=1)
    )

    assert summary["underprediction_percent"] == pytest.approx(
        (residuals > 0).mean() * 100
    )

    assert summary["overprediction_percent"] == pytest.approx(
        (residuals < 0).mean() * 100
    )


def test_feature_importance_matches_model(evaluation_data):

    importance = evaluation_data["feature_importance"]

    model = load_model()

    expected_features = set(model.feature_names_in_)

    exported_features = set(importance["feature"])

    assert exported_features == expected_features

    assert len(importance) == model.n_features_in_

    assert importance["feature"].is_unique


def test_feature_importance_values(evaluation_data):

    importance = evaluation_data["feature_importance"]

    model = load_model()

    numeric_columns = [
        "impurity_importance",
        "permutation_importance_mean",
        "permutation_importance_std"
    ]

    assert np.isfinite(
        importance[numeric_columns].to_numpy()
    ).all()

    assert (
        importance["impurity_importance"] >= 0
    ).all()

    assert (
        importance["permutation_importance_std"] >= 0
    ).all()

    assert importance["impurity_importance"].sum() == (
        pytest.approx(1.0)
    )

    exported_importance = (
        importance
        .set_index("feature")
        .loc[
            list(model.feature_names_in_),
            "impurity_importance"
        ]
    )

    np.testing.assert_allclose(
        exported_importance.to_numpy(),
        model.feature_importances_,
        rtol=1e-6,
        atol=1e-8
    )


def test_hourly_error_calculations(evaluation_data):

    predictions = evaluation_data["predictions"]

    hourly_errors = calculate_hourly_errors(
        predictions
    )

    assert list(hourly_errors.index) == list(range(24))

    assert hourly_errors["observations"].sum() == len(
        predictions
    )

    for hour in range(24):

        subset = predictions[
            predictions.index.hour == hour
        ]

        if subset.empty:

            assert pd.isna(
                hourly_errors.loc[hour, "MAE"]
            )

            continue

        expected_mae = subset["absolute_error_wh"].mean()

        expected_rmse = np.sqrt(
            subset["squared_error_wh"].mean()
        )

        assert hourly_errors.loc[hour, "MAE"] == (
            pytest.approx(expected_mae)
        )

        assert hourly_errors.loc[hour, "RMSE"] == (
            pytest.approx(expected_rmse)
        )


def test_consumption_level_boundaries():

    actual = np.array([
        100, 289, 290, 659,
        660, 1699, 1700, 2000
    ])

    predicted = actual - 50

    data = pd.DataFrame({
        "actual_wh": actual,
        "predicted_wh": predicted,
        "residual_wh": actual - predicted,
        "absolute_error_wh": np.abs(
            actual - predicted
        )
    })

    results = calculate_consumption_level_errors(
        data,
        low_threshold=290,
        high_threshold=660,
        peak_threshold=1700,
        peak_operator=">="
    )

    assert results["observations"].tolist() == [
        2, 2, 2, 2
    ]

    assert results["MAE"].tolist() == [
        50, 50, 50, 50
    ]

    strict_results = calculate_consumption_level_errors(
        data,
        low_threshold=290,
        high_threshold=660,
        peak_threshold=1700,
        peak_operator=">"
    )

    assert strict_results["observations"].tolist() == [
        2, 2, 3, 1
    ]


def test_peak_detection_metrics(evaluation_data):

    predictions = evaluation_data["predictions"]

    peaks = evaluation_data["peak_performance"]

    threshold = peaks["threshold_wh"]

    operator = peaks["threshold_operator"]

    if operator == ">=":

        actual = predictions["actual_wh"] >= threshold

        predicted = predictions["predicted_wh"] >= threshold

    elif operator == ">":

        actual = predictions["actual_wh"] > threshold

        predicted = predictions["predicted_wh"] > threshold

    else:

        pytest.fail("Invalid peak threshold operator.")

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[False, True]
    ).ravel()

    assert tn == peaks["true_negatives"]

    assert fp == peaks["false_positives"]

    assert fn == peaks["false_negatives"]

    assert tp == peaks["true_positives"]

    assert precision_score(
        actual, predicted, zero_division=0
    ) == pytest.approx(peaks["precision"])

    assert recall_score(
        actual, predicted, zero_division=0
    ) == pytest.approx(peaks["recall"])

    assert f1_score(
        actual, predicted, zero_division=0
    ) == pytest.approx(peaks["f1_score"])

    absolute_errors = predictions["absolute_error_wh"]

    for mask, key in [
        (~actual, "normal_consumption_mae"),
        (actual, "peak_consumption_mae")
    ]:

        if mask.any():

            assert peaks[key] == pytest.approx(
                absolute_errors[mask].mean()
            )

        else:

            assert peaks[key] is None


def test_reject_inconsistent_test_metrics(evaluation_data):

    summary = copy.deepcopy(
        evaluation_data["summary"]
    )

    summary["test_metrics"]["MAE"] += 100

    with pytest.raises(
        ValueError,
        match="Inconsistent test_metrics"
    ):

        validate_evaluation_artifacts(
            summary,
            evaluation_data["predictions"],
            evaluation_data["peak_performance"]
        )


def test_reject_inconsistent_peak_counts(evaluation_data):

    peaks = copy.deepcopy(
        evaluation_data["peak_performance"]
    )

    peaks["true_positives"] += 1

    with pytest.raises(
        ValueError,
        match="Inconsistent peak count"
    ):

        validate_evaluation_artifacts(
            evaluation_data["summary"],
            evaluation_data["predictions"],
            peaks
        )

