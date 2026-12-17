
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.prediction import load_model

from src.model_integrity import (
    BASE_DIR,
    calculate_file_hash,
    verify_file_hash,
    verify_integrity_manifest
)


def test_file_hash(tmp_path):

    file_path = tmp_path / "example.txt"

    content = b"EnergyLens"

    file_path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert calculate_file_hash(file_path) == expected


def test_modified_file_is_rejected(tmp_path):

    file_path = tmp_path / "example.txt"

    file_path.write_text(
        "Original content",
        encoding="utf-8"
    )

    original_hash = calculate_file_hash(
        file_path
    )

    file_path.write_text(
        "Modified content",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Integrity verification failed"
    ):

        verify_file_hash(
            file_path,
            original_hash
        )


def test_deployed_model_reproduces_test_predictions(
    evaluation_data
):

    features = pd.read_csv(
        BASE_DIR
        / "evaluation"
        / "reference_test_features.csv",
        parse_dates=["date"],
        index_col="date"
    )

    predictions = evaluation_data["predictions"]

    model = load_model()

    assert features.columns.tolist() == list(
        model.feature_names_in_
    )

    pd.testing.assert_index_equal(
        features.index,
        predictions.index
    )

    reproduced = model.predict(features)

    np.testing.assert_allclose(
        reproduced,
        predictions["predicted_wh"].to_numpy(),
        rtol=1e-8,
        atol=1e-8
    )


def test_integrity_manifest():

    assert verify_integrity_manifest() is True

