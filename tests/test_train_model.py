import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if importlib.util.find_spec("sklearn") is None:
    raise unittest.SkipTest("Use .venv-training for classifier tests")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_model import verify_selection
from feature_contract import FEATURE_NAMES
from model_utils import (LABELS, check_probabilities, choose_confidence_threshold,
                         classification_metrics, configure_tensorflow, export_logistic_keras,
                         file_sha256, json_sha256, load_bundle, save_json,
                         training_parameters, validation_loss_weights)


def training_view():
    return {"X": np.repeat(np.array([0.1, 0.1, 0.2, 0.3, 0.4], dtype=np.float32)[:, None], 52, axis=1),
            "y": np.array([0, 0, 1, 2, 3]), "sample_weight": np.array([0.5, 0.5, 1, 1, 1]),
            "development_split": np.array(["train"]*5)}


class ModelUtilityTests(unittest.TestCase):
    def test_normalization_respects_sequence_mass_and_balances_training_classes(self):
        view = training_view()
        parameters = training_parameters(view)
        np.testing.assert_allclose(parameters["mean"], 0.25)
        np.testing.assert_allclose(parameters["variance"], 0.0125, rtol=1e-5)
        weighted_mass = np.bincount(view["y"], weights=parameters["training_weights"], minlength=4)
        np.testing.assert_allclose(weighted_mass, np.repeat(weighted_mass[0], 4))
        self.assertAlmostEqual(float(parameters["training_weights"].mean()), 1)

    def test_normalization_refuses_validation_or_test_rows(self):
        for split in ("validation", "test"):
            view = training_view()
            view["development_split"] = np.array([split]*5)
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "training rows only"):
                training_parameters(view)

    def test_validation_loss_weights_cannot_use_the_test_partition(self):
        train = training_view()
        test = {**train, "development_split": np.array(["test"]*5)}
        with self.assertRaisesRegex(ValueError, "not test"):
            validation_loss_weights(test, training_parameters(train))

    def test_constant_features_have_a_finite_variance_floor(self):
        train = training_view()
        train["X"][:] = 0.2
        parameters = training_parameters(train)
        self.assertTrue(np.all(parameters["variance"] >= 1e-6))
        self.assertTrue(np.isfinite((train["X"]-parameters["mean"])/np.sqrt(parameters["variance"])).all())

    def test_four_class_macro_f1_includes_a_missed_crying_class(self):
        truth = np.array([0, 1, 2, 3])
        predictions = np.array([0, 1, 2, 2])
        probabilities = np.full((4, 4), 0.01)
        probabilities[np.arange(4), predictions] = 0.97
        metrics = classification_metrics(truth, probabilities, np.ones(4))
        self.assertEqual(metrics["per_class"]["crying_face"]["f1"], 0)
        self.assertAlmostEqual(metrics["macro_f1"], (1+1+2/3+0)/4)
        self.assertEqual(metrics["per_class"]["crying_face"]["raw_support"], 1)

    def test_probability_validation_rejects_invalid_outputs(self):
        for invalid in (np.zeros((2, 4)), np.full((2, 4), np.nan), np.ones((2, 3))):
            with self.assertRaises(ValueError):
                check_probabilities(invalid, 2)

    def test_confidence_selection_is_validation_only_and_keeps_coverage(self):
        truth = np.repeat(np.arange(4), 5)
        probabilities = np.full((20, 4), 0.05/3)
        probabilities[np.arange(20), truth] = 0.95
        for i in (0, 5, 10, 15):
            probabilities[i] = 0.15
            probabilities[i, truth[i]] = 0.3
            probabilities[i, (truth[i]+1) % 4] = 0.4
        view = {"y": truth, "sample_weight": np.ones(20), "development_split": np.array(["validation"]*20)}
        result = choose_confidence_threshold(view, probabilities)
        self.assertEqual(result["selected_threshold"], 0.5)
        self.assertAlmostEqual(result["selected"]["weighted_coverage"], 0.8)
        view["development_split"] = np.array(["test"]*20)
        with self.assertRaisesRegex(ValueError, "validation data only"):
            choose_confidence_threshold(view, probabilities)

    def test_frozen_selection_detects_modified_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root/"models"
            directory.mkdir()
            save_json(directory/"training_plan.json", {"frozen": True})
            (directory/"model.bin").write_bytes(b"model")
            selection = {"test_used_for_selection": False, "feature_file_sha256": "features",
                         "feature_configuration_sha256": "configuration",
                         "plan_sha256": file_sha256(directory/"training_plan.json"),
                         "artifacts": {"model": {"path": "models/model.bin", "sha256": file_sha256(directory/"model.bin")}}}
            save_json(directory/"selection.json", selection)
            bundle = SimpleNamespace(file_sha256="features", schema={"configuration_sha256": "configuration"})
            verify_selection(root, directory, bundle)
            (directory/"model.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                verify_selection(root, directory, bundle)


class BundleValidationTests(unittest.TestCase):
    def test_partial_extraction_and_wrong_feature_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root/"data/features"
            directory.mkdir(parents=True)
            (root/"manifest.csv").write_text("provenance", encoding="utf-8")
            manifest_hash = file_sha256(root/"manifest.csv")
            schema = {"features": list(FEATURE_NAMES), "normalization": "none_raw_coefficients"}
            schema["configuration_sha256"] = json_sha256(schema)
            save_json(directory/"feature_schema.json", schema)
            save_json(directory/"extraction_report.json", {"full_input_processed": True, "input_manifest": "manifest.csv", "input_manifest_sha256": manifest_hash})
            truth = np.tile(np.arange(4), 3)
            identifiers = np.array([f"id{i}" for i in range(12)])
            arrays = {"X": np.full((12, 52), 0.2, dtype=np.float32), "y": truth.astype(np.int64),
                      "sample_weight": np.ones(12, dtype=np.float32), "feature_names": np.array(FEATURE_NAMES),
                      "full_input_processed": np.array(True), "configuration_sha256": np.array(schema["configuration_sha256"]),
                      "input_manifest_sha256": np.array(manifest_hash), "sample_id": identifiers, "group_id": identifiers,
                      "source_id": np.array(["source"]*12), "session_id": np.array([""]*12), "sequence_id": np.array([""]*12),
                      "image_sha256": identifiers, "label": np.array(LABELS)[truth], "label_status": np.array(["source_unreviewed"]*12),
                      "development_split": np.repeat(["train", "validation", "test"], 4)}
            np.savez(directory/"features.npz", **arrays)
            bundle = load_bundle(directory, root)
            self.assertEqual(len(bundle.split("train")["X"]), 4)
            arrays["full_input_processed"] = np.array(False)
            np.savez(directory/"features.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "Partial smoke"):
                load_bundle(directory, root)
            arrays["full_input_processed"] = np.array(True)
            arrays["feature_names"] = arrays["feature_names"][::-1]
            np.savez(directory/"features.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "name/order"):
                load_bundle(directory, root)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow tests require .venv-training")
class KerasExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tf = configure_tensorflow()

    def test_logistic_keras_export_preserves_raw_input_predictions_after_reload(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(0, 1, (40, 52)).astype(np.float32)
        y = np.tile(np.arange(4), 10)
        view = {"X": x, "y": y, "sample_weight": np.ones(40), "development_split": np.array(["train"]*40)}
        parameters = training_parameters(view)
        normalizer = StandardScaler().fit(x)
        normalizer.mean_ = parameters["mean"].astype(float)
        normalizer.var_ = parameters["variance"].astype(float)
        normalizer.scale_ = np.sqrt(normalizer.var_)
        classifier = LogisticRegression(max_iter=1000).fit(normalizer.transform(x), y)
        pipeline = Pipeline([("normalization", normalizer), ("classifier", classifier)])
        model = export_logistic_keras(self.tf, pipeline, parameters)
        expected = pipeline.predict_proba(x)
        np.testing.assert_allclose(model(x, training=False), expected, rtol=0, atol=1e-5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"model.keras"
            model.save(path)
            loaded = self.tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(loaded(x, training=False), expected, rtol=0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
