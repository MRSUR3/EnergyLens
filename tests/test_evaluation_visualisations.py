
import numpy as np
import pytest

import plotly.graph_objects as go

from src.evaluation import (
    get_test_metrics_comparison,
    calculate_hourly_errors
)

from src.visualisation import (
    create_baseline_comparison_chart,
    create_model_development_chart,
    create_actual_predicted_chart,
    create_test_predictions_chart,
    create_residual_distribution_chart,
    create_hourly_error_chart,
    create_feature_importance_chart,
    create_peak_confusion_matrix
)

@pytest.mark.parametrize(
    "metric",
    ["MAE", "RMSE", "R2"]
)
def test_baseline_comparison_chart(
    evaluation_data,
    metric
):

    comparison = get_test_metrics_comparison(
        evaluation_data["summary"]
    )

    fig = create_baseline_comparison_chart(
        comparison,
        metric=metric
    )

    assert isinstance(fig, go.Figure)

    assert len(fig.data) == 1

    assert list(fig.data[0].x) == [
        "Persistence",
        "Random Forest"
    ]

    np.testing.assert_allclose(
        fig.data[0].y,
        comparison[metric].to_numpy()
    )


def test_model_development_chart(evaluation_data):

    comparison = evaluation_data["model_comparison"]

    fig = create_model_development_chart(
        comparison,
        metric="RMSE"
    )

    assert isinstance(fig, go.Figure)

    assert len(fig.data[0].x) == len(comparison)

    np.testing.assert_allclose(
        fig.data[0].x,
        comparison["RMSE"].to_numpy()
    )


def test_actual_predicted_chart(evaluation_data):

    predictions = evaluation_data["predictions"]

    fig = create_actual_predicted_chart(
        predictions
    )

    assert isinstance(fig, go.Figure)

    assert len(fig.data) == 2

    np.testing.assert_allclose(
        fig.data[0].x,
        predictions["actual_wh"]
    )

    np.testing.assert_allclose(
        fig.data[0].y,
        predictions["predicted_wh"]
    )

    np.testing.assert_allclose(
        fig.data[1].x,
        fig.data[1].y
    )


def test_test_predictions_chart(evaluation_data):

    predictions = evaluation_data["predictions"]

    peaks = evaluation_data["peak_performance"]

    fig = create_test_predictions_chart(
        predictions,
        show_baseline=True,
        peak_threshold=peaks["threshold_wh"]
    )

    assert len(fig.data) == 3

    for trace, column in zip(
        fig.data,
        [
            "actual_wh",
            "predicted_wh",
            "persistence_wh"
        ]
    ):

        np.testing.assert_allclose(
            trace.y,
            predictions[column]
        )

    assert len(fig.layout.shapes) == 1

    assert fig.layout.shapes[0].y0 == (
        peaks["threshold_wh"]
    )

    without_overlays = create_test_predictions_chart(
        predictions,
        show_baseline=False,
        peak_threshold=None
    )

    assert len(without_overlays.data) == 2

    assert len(without_overlays.layout.shapes) == 0


def test_residual_distribution_chart(evaluation_data):

    predictions = evaluation_data["predictions"]

    fig = create_residual_distribution_chart(
        predictions
    )

    assert fig.data[0].type == "histogram"

    np.testing.assert_allclose(
        fig.data[0].x,
        predictions["residual_wh"]
    )

    assert len(fig.layout.shapes) == 2

    assert fig.layout.shapes[0].x0 == 0

    assert fig.layout.shapes[1].x0 == pytest.approx(
        predictions["residual_wh"].mean()
    )


def test_hourly_error_chart(evaluation_data):

    hourly_errors = calculate_hourly_errors(
        evaluation_data["predictions"]
    )

    for metric in ["MAE", "RMSE"]:

        fig = create_hourly_error_chart(
            hourly_errors,
            metric=metric
        )

        assert len(fig.data[0].x) == 24

        np.testing.assert_allclose(
            fig.data[0].y,
            hourly_errors[metric],
            equal_nan=True
        )


def test_feature_importance_chart(evaluation_data):

    importance = evaluation_data["feature_importance"]

    for method, column in [
        ("Permutation", "permutation_importance_mean"),
        ("Impurity", "impurity_importance")
    ]:

        fig = create_feature_importance_chart(
            importance,
            method=method
        )

        expected = importance.sort_values(
            column,
            ascending=True
        )

        assert list(fig.data[0].y) == (
            expected["feature"].tolist()
        )

        np.testing.assert_allclose(
            fig.data[0].x,
            expected[column]
        )

        if method == "Permutation":

            np.testing.assert_allclose(
                fig.data[0].error_x.array,
                expected["permutation_importance_std"]
            )


def test_peak_confusion_matrix_chart(evaluation_data):

    peaks = evaluation_data["peak_performance"]

    fig = create_peak_confusion_matrix(peaks)

    expected_matrix = [
        [
            peaks["true_negatives"],
            peaks["false_positives"]
        ],
        [
            peaks["false_negatives"],
            peaks["true_positives"]
        ]
    ]

    assert fig.data[0].type == "heatmap"

    np.testing.assert_array_equal(
        fig.data[0].z,
        expected_matrix
    )

    assert list(fig.data[0].x) == [
        "Normal", "Peak"
    ]

    assert list(fig.data[0].y) == [
        "Normal", "Peak"
    ]

