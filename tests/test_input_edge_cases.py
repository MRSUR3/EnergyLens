
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess_data

from src.data_io import read_consumption_csv

from src.data_quality import (
    generate_data_quality_warnings,
    load_training_range
)


def test_invalid_input_type():

    with pytest.raises(ValueError):

        preprocess_data(None)


def test_empty_dataframe():

    data = pd.DataFrame(
        columns=["date", "Appliances"]
    )

    with pytest.raises(ValueError, match="empty"):

        preprocess_data(data)


def test_duplicate_columns(sample_data):

    data = sample_data.copy()

    data.insert(
        2,
        "Appliances",
        100,
        allow_duplicates=True
    )

    with pytest.raises(
        ValueError,
        match="Duplicate column"
    ):

        preprocess_data(data)


def test_positive_infinity(sample_data):

    data = sample_data.copy()

    data["Appliances"] = (
        data["Appliances"].astype(float)
    )

    data.loc[0, "Appliances"] = np.inf

    with pytest.raises(ValueError):

        preprocess_data(data)


def test_negative_infinity(sample_data):

    data = sample_data.copy()

    data["Appliances"] = (
        data["Appliances"].astype(float)
    )

    data.loc[0, "Appliances"] = -np.inf

    with pytest.raises(ValueError):

        preprocess_data(data)


def test_timezone_aware_timestamps(sample_data):

    data = sample_data.copy()

    data["date"] = (
        data["date"].dt.tz_localize("UTC")
    )

    with pytest.raises(
        ValueError,
        match="Timezone-aware"
    ):

        preprocess_data(data)


def test_mixed_timezone_timestamps(sample_data):

    data = sample_data.copy()

    data["date"] = data["date"].astype(str)

    data.loc[0, "date"] += "+02:00"

    with pytest.raises(
        ValueError,
        match="Timezone-aware"
    ):

        preprocess_data(data)


def test_non_hourly_alignment(sample_data):

    data = sample_data.copy()

    data["date"] += pd.Timedelta(minutes=15)

    with pytest.raises(
        ValueError,
        match="full hours"
    ):

        preprocess_data(data)


def test_excessive_consumption(sample_data):

    data = sample_data.copy()

    data.loc[0, "Appliances"] = 10**12

    with pytest.raises(
        ValueError,
        match="numerical range"
    ):

        preprocess_data(data)


def test_zero_consumption_is_valid(sample_data):

    data = sample_data.copy()

    data["Appliances"] = 0

    result = preprocess_data(data)

    assert len(result) == 24

    assert result["Appliances"].sum() == 0


def test_valid_csv(sample_data):

    file_bytes = (
        sample_data.to_csv(index=False)
        .encode("utf-8")
    )

    result = read_consumption_csv(file_bytes)

    assert len(result) == 24

    assert list(result.columns) == [
        "date",
        "Appliances"
    ]


def test_empty_csv():

    with pytest.raises(ValueError, match="empty"):

        read_consumption_csv(b"")


def test_whitespace_csv():

    with pytest.raises(ValueError, match="empty"):

        read_consumption_csv(b"   \n  ")


def test_header_only_csv():

    with pytest.raises(ValueError, match="no data"):

        read_consumption_csv(
            b"date,Appliances\n"
        )


def test_duplicate_csv_headers():

    content = (
        b"date,Appliances,Appliances\n"
        b"2026-01-01 00:00:00,100,200"
    )

    with pytest.raises(
        ValueError,
        match="Duplicate CSV column"
    ):

        read_consumption_csv(content)


def test_invalid_csv_encoding():

    with pytest.raises(
        ValueError,
        match="encoding"
    ):

        read_consumption_csv(b"\xff\xfe\x00")


def test_csv_with_extra_columns_in_row():

    content = (
        b"date,Appliances\n"
        b"2026-01-01 00:00:00,100,200"
    )

    with pytest.raises(
        ValueError,
        match="inconsistent"
    ):

        read_consumption_csv(content)


def test_csv_with_missing_columns_in_row():

    content = (
        b"date,Appliances\n"
        b"2026-01-01 00:00:00"
    )

    with pytest.raises(
        ValueError,
        match="inconsistent"
    ):

        read_consumption_csv(content)


def test_utf8_bom_csv(sample_data):

    content = (
        sample_data.to_csv(index=False)
        .encode("utf-8-sig")
    )

    result = read_consumption_csv(content)

    assert "date" in result.columns

    assert len(result) == 24


def test_oversized_csv():

    content = b"x" * (
        10 * 1024 * 1024 + 1
    )

    with pytest.raises(
        ValueError,
        match="size limit"
    ):

        read_consumption_csv(content)


def test_short_history_warning(sample_data):

    data = preprocess_data(sample_data)

    warnings = generate_data_quality_warnings(data)

    assert any(
        "seven days" in warning
        for warning in warnings
    )


def test_zero_consumption_warning(sample_data):

    raw = sample_data.copy()

    raw["Appliances"] = 0

    data = preprocess_data(raw)

    warnings = generate_data_quality_warnings(data)

    assert any(
        "zero" in warning
        for warning in warnings
    )


def test_constant_consumption_warning(sample_data):

    raw = sample_data.copy()

    raw["Appliances"] = 300

    data = preprocess_data(raw)

    warnings = generate_data_quality_warnings(data)

    assert any(
        "constant" in warning
        for warning in warnings
    )


def test_above_training_range_warning(sample_data):

    data = preprocess_data(sample_data)

    warnings = generate_data_quality_warnings(
        data,
        training_min=0,
        training_max=200
    )

    assert any(
        "outside" in warning
        for warning in warnings
    )


def test_below_training_range_warning(sample_data):

    data = preprocess_data(sample_data)

    warnings = generate_data_quality_warnings(
        data,
        training_min=200,
        training_max=1000
    )

    assert any(
        "outside" in warning
        for warning in warnings
    )


def test_within_training_range(sample_data):

    data = preprocess_data(sample_data)

    warnings = generate_data_quality_warnings(
        data,
        training_min=0,
        training_max=1000
    )

    assert not any(
        "outside" in warning
        for warning in warnings
    )


def test_missing_training_range(sample_data):

    data = preprocess_data(sample_data)

    warnings = generate_data_quality_warnings(data)

    assert isinstance(warnings, list)


def test_sufficient_history():

    data = pd.DataFrame({
        "date": pd.date_range(
            "2026-01-01",
            periods=168,
            freq="h"
        ),
        "Appliances": np.arange(100, 268)
    })

    clean_data = preprocess_data(data)

    warnings = generate_data_quality_warnings(
        clean_data,
        training_min=0,
        training_max=1000
    )

    assert warnings == []


def test_load_valid_training_range(tmp_path):

    path = tmp_path / "training_range.json"

    path.write_text(
        '{"training_min_wh": 100, '
        '"training_max_wh": 3000}',
        encoding="utf-8"
    )

    assert load_training_range(path) == (
        100.0,
        3000.0
    )


def test_load_invalid_training_range(tmp_path):

    path = tmp_path / "training_range.json"

    path.write_text(
        '{"training_min_wh": 3000, '
        '"training_max_wh": 100}',
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Invalid training"
    ):

        load_training_range(path)
