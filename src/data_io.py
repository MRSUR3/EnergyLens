
import csv
import io

import pandas as pd
from src.config import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB
)


MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024


def read_consumption_csv(file_bytes):

    if not isinstance(file_bytes, bytes):

        raise ValueError(
            "CSV input must contain file bytes."
        )

    if not file_bytes.strip():

        raise ValueError(
            "The uploaded CSV file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:

        raise ValueError(
            f"The CSV file exceeds the "
            f"{MAX_FILE_SIZE_MB} MB size limit."
        )

    # Decode the file, including optional UTF-8 BOM.

    try:

        content = file_bytes.decode("utf-8-sig")

    except UnicodeDecodeError:

        raise ValueError(
            "Unsupported file encoding. "
            "Save your CSV using UTF-8 encoding."
        ) from None

    # Inspect the original CSV header and row structure.

    try:

        reader = csv.reader(
            io.StringIO(content),
            strict=True
        )

        header = next(reader, None)

        if not header:

            raise ValueError(
                "The CSV file does not contain a header."
            )

        if len(header) != len(set(header)):

            raise ValueError(
                "Duplicate CSV column names detected."
            )

        for row in reader:

            if not row:

                continue

            if len(row) != len(header):

                raise ValueError(
                    "Malformed CSV file: inconsistent "
                    "number of columns."
                )

    except csv.Error:

        raise ValueError(
            "Malformed CSV file. Check the file formatting."
        ) from None

    # Convert the validated CSV into a DataFrame.

    try:

        data = pd.read_csv(
            io.StringIO(content),
            on_bad_lines="error"
        )

    except pd.errors.EmptyDataError:

        raise ValueError(
            "The CSV file contains no readable data."
        ) from None

    except pd.errors.ParserError:

        raise ValueError(
            "Malformed CSV file. Check the file formatting."
        ) from None

    if data.empty:

        raise ValueError(
            "The CSV file contains headers but no data."
        )

    return data
