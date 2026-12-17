
import hashlib
import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    BASE_DIR / "evaluation" / "integrity_manifest.json"
)

TRACKED_FILES = (
    "models/random_forest_model.joblib",
    "models/feature_names.joblib",
    "models/metadata.json",
    "evaluation/evaluation_summary_backup.json",
    "evaluation/test_predictions.csv",
    "evaluation/model_comparison.csv",
    "evaluation/feature_importance.csv",
    "evaluation/peak_performance.json",
    "evaluation/reference_test_features.csv"
)


def calculate_file_hash(path):

    path = Path(path)

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def verify_file_hash(path, expected_hash):

    actual_hash = calculate_file_hash(path)

    if actual_hash != expected_hash:

        raise ValueError(
            f"Integrity verification failed: "
            f"{Path(path).name}"
        )

    return True


def create_integrity_manifest():

    manifest = {
        "algorithm": "sha256",
        "files": {
            relative_path: calculate_file_hash(
                BASE_DIR / relative_path
            )
            for relative_path in TRACKED_FILES
        }
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    return manifest


def read_integrity_manifest():

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    if manifest.get("algorithm") != "sha256":

        raise ValueError(
            "Unsupported integrity algorithm."
        )

    if set(manifest["files"]) != set(TRACKED_FILES):

        raise ValueError(
            "Integrity manifest file list is incomplete "
            "or unexpected."
        )

    return manifest


def verify_integrity_manifest():

    manifest = read_integrity_manifest()

    for relative_path in TRACKED_FILES:

        verify_file_hash(
            BASE_DIR / relative_path,
            manifest["files"][relative_path]
        )

    return True

