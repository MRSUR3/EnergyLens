"""Regression tests for trusted model loading without touching real artifacts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib

from src import model_integrity, prediction


class TestVerifiedModelLoading(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.model_path = root / "random_forest_model.joblib"
        self.manifest_path = root / "integrity_manifest.json"

        # This harmless test object stands in for a locally generated artifact.
        joblib.dump({"model": "test"}, self.model_path)
        self.write_manifest(self.model_hash())

        for module, name, value in (
            (prediction, "MODEL_PATH", self.model_path),
            (model_integrity, "MANIFEST_PATH", self.manifest_path),
        ):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        prediction.load_model.cache_clear()
        self.addCleanup(prediction.load_model.cache_clear)

    def model_hash(self):
        return hashlib.sha256(self.model_path.read_bytes()).hexdigest()

    def write_manifest(self, expected_hash, algorithm="sha256"):
        # The model loader only hashes the model, not unrelated artifacts.
        hashes = {
            key: "0" * 64 for key in model_integrity.TRACKED_FILES
        }
        hashes[prediction.MODEL_MANIFEST_KEY] = expected_hash
        self.manifest_path.write_text(
            json.dumps({"algorithm": algorithm, "files": hashes}),
            encoding="utf-8"
        )

    def test_valid_model_loads(self):
        self.assertEqual(prediction.load_model(), {"model": "test"})

    def test_verified_model_is_reused(self):
        with patch.object(
            prediction.joblib, "load", wraps=joblib.load
        ) as deserialize:
            first = prediction.load_model()
            second = prediction.load_model()
        self.assertIs(first, second)
        self.assertEqual(deserialize.call_count, 1)

    def test_corrupt_model_is_rejected_before_deserialisation(self):
        self.model_path.write_bytes(b"not an approved model")
        with patch.object(prediction.joblib, "load") as deserialize:
            with self.assertRaisesRegex(ValueError, "Integrity verification failed"):
                prediction.load_model()
            deserialize.assert_not_called()

    def test_changed_model_invalidates_warm_cache(self):
        prediction.load_model()
        self.model_path.write_bytes(b"changed model with a different size")
        with patch.object(prediction.joblib, "load") as deserialize:
            with self.assertRaisesRegex(ValueError, "Integrity verification failed"):
                prediction.load_model()
            deserialize.assert_not_called()

    def test_missing_model_rejected_even_with_warm_cache(self):
        prediction.load_model()
        self.model_path.unlink()
        with self.assertRaises(FileNotFoundError):
            prediction.load_model()

    def test_missing_manifest_rejected_even_with_warm_cache(self):
        prediction.load_model()
        self.manifest_path.unlink()
        with self.assertRaises(FileNotFoundError):
            prediction.load_model()

    def test_manifest_hash_change_invalidates_warm_cache(self):
        prediction.load_model()
        self.write_manifest("f" * 64)
        with patch.object(prediction.joblib, "load") as deserialize:
            with self.assertRaisesRegex(ValueError, "Integrity verification failed"):
                prediction.load_model()
            deserialize.assert_not_called()

    def test_unsupported_algorithm_is_rejected(self):
        self.write_manifest(self.model_hash(), algorithm="md5")
        with patch.object(prediction.joblib, "load") as deserialize:
            with self.assertRaisesRegex(ValueError, "Unsupported integrity algorithm"):
                prediction.load_model()
            deserialize.assert_not_called()

    def test_approved_replacement_loads_after_verification(self):
        first = prediction.load_model()
        joblib.dump({"model": "approved replacement"}, self.model_path)
        self.write_manifest(self.model_hash())
        second = prediction.load_model()
        self.assertIsNot(first, second)
        self.assertEqual(second, {"model": "approved replacement"})


if __name__ == "__main__":
    unittest.main()
