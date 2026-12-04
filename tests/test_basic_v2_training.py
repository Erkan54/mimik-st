import unittest

import numpy as np

try:
    from train_basic_v2 import metrics, parameters, threshold_on_validation
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Training environment required: {error}")


class EightClassTrainingTests(unittest.TestCase):
    def test_forest_export_matches_native_batch_and_camera_prediction(self):
        import tempfile
        from pathlib import Path
        from sklearn.ensemble import ExtraTreesClassifier
        from basic_v2_common import NAMES
        from basic_v2_runtime import BasicV2Classifier, export_forest_arrays
        from feature_contract import FEATURE_NAMES
        raw = np.random.default_rng(42).uniform(size=(128, 52)).astype(np.float32)
        model = ExtraTreesClassifier(n_estimators=5, max_depth=4, random_state=42).fit(raw, np.arange(128) % 8)
        with tempfile.TemporaryDirectory() as temporary:
            arrays = export_forest_arrays(model, Path(temporary)/"forest.npz")
            portable = BasicV2Classifier({"family": "extra_trees", "candidate": "test", "labels": list(NAMES),
                        "feature_names": list(FEATURE_NAMES), "forest_arrays": arrays, "max_depth": 4,
                        "confidence_threshold": .5, "landmarker_sha256": "test"})
            np.testing.assert_allclose(portable.predict_proba(raw), model.predict_proba(raw), atol=1e-12)
            self.assertEqual(portable.classify(raw[0])["index"], int(model.predict_proba(raw[:1]).argmax()))
    def view(self, split):
        return {"X": np.full((8, 52), .2, np.float32), "y": np.arange(8, dtype=np.int64),
                "sample_weight": np.ones(8, dtype=np.float32), "development_split": np.array([split]*8)}

    def test_macro_f1_includes_all_eight_classes_and_failed_crying(self):
        view = self.view("test")
        p = np.eye(8)*.92+.01
        p[3] = .01
        p[3, 0] = .93
        score = metrics(view, p)
        self.assertEqual(len(score["per_class"]), 8)
        self.assertEqual(score["per_class"]["crying_face"]["f1"], 0.)
        self.assertLess(score["weighted_macro_f1"], 1.)

    def test_eight_training_class_weights_and_variance_floor(self):
        values = parameters(self.view("train"))
        self.assertEqual(values["class_weights"].shape, (8,))
        self.assertTrue(np.isfinite(values["variance"]).all())
        self.assertTrue((values["variance"] > 0).all())
        with self.assertRaises(ValueError):
            parameters(self.view("validation"))

    def test_confidence_tuning_refuses_test_data(self):
        with self.assertRaises(ValueError):
            threshold_on_validation(self.view("test"), np.eye(8)*.92+.01)
