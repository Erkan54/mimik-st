import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from basic_v2_common import NAMES, save_json
from basic_v2_runtime import BasicV2Classifier
from feature_contract import FEATURE_NAMES


class PortableEightClassTests(unittest.TestCase):
    def payload(self):
        return {"family": "mlp", "candidate": "test", "labels": list(NAMES), "feature_names": list(FEATURE_NAMES),
                "mean": [0.]*52, "scale": [1.]*52,
                "layers": [{"kernel": np.zeros((52, 8)).tolist(), "bias": [0.]*8}],
                "confidence_threshold": .5, "landmarker_sha256": "test", "frozen_source_sha256": {}}

    def test_eight_outputs_and_uncertain_uniform_prediction(self):
        runtime = BasicV2Classifier(self.payload())
        result = runtime.classify(np.zeros(52, dtype=np.float32))
        self.assertEqual(len(result["probabilities"]), 8)
        self.assertTrue(result["uncertain"])
        np.testing.assert_allclose(result["probabilities"], [.125]*8)

    def test_label_feature_order_and_wrong_output_width_are_rejected(self):
        original = self.payload()
        for field in ("labels", "feature_names"):
            payload = copy.deepcopy(original)
            payload[field] = list(reversed(payload[field]))
            with self.assertRaises(ValueError):
                BasicV2Classifier(payload)
        original["layers"][0] = {"kernel": np.zeros((52, 4)).tolist(), "bias": [0.]*4}
        with self.assertRaises(ValueError):
            BasicV2Classifier(original)

    def test_malformed_inputs_and_nonpositive_scale_fail(self):
        runtime = BasicV2Classifier(self.payload())
        for values in (np.zeros((1, 51)), np.full((1, 52), np.nan), np.full((1, 52), 1.1)):
            with self.assertRaises(ValueError):
                runtime.predict_proba(values)
        payload = self.payload()
        payload["scale"][0] = 0.
        with self.assertRaises(ValueError):
            BasicV2Classifier(payload)

    def test_changed_or_outside_source_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = self.payload()
            payload["frozen_source_sha256"] = {"model.bin": "invalid_checksum"}
            (root/"model.bin").write_bytes(b"changed")
            save_json(root/"runtime.json", payload)
            with self.assertRaises(ValueError):
                BasicV2Classifier.load(root/"runtime.json", root)
            payload["frozen_source_sha256"] = {"../outside.bin": "hash"}
            save_json(root/"runtime.json", payload)
            with self.assertRaises(ValueError):
                BasicV2Classifier.load(root/"runtime.json", root)
