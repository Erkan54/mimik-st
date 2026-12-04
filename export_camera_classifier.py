"""Export the frozen logistic model for the MediaPipe environment without TF."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from camera_classifier import CameraClassifier, LABELS
from feature_contract import FEATURE_NAMES


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    source = root/"models/initial_classifier"
    selection = json.loads((source/"selection.json").read_text(encoding="utf-8"))
    if selection["primary_family"] != "logistic_regression":
        raise ValueError("Portable export requires the frozen primary logistic model")
    source_hashes = {}
    for name in ("logistic_regression.joblib", "normalization.json", "feature_schema.json", "confidence_threshold.json", "labels.json"):
        if checksum(source/name) != selection["artifacts"][name]["sha256"]:
            raise ValueError(f"Frozen artifact changed: {name}")
        source_hashes[(source/name).relative_to(root).as_posix()] = checksum(source/name)
    source_hashes[(source/"selection.json").relative_to(root).as_posix()] = checksum(source/"selection.json")
    pipeline = joblib.load(source/"logistic_regression.joblib")
    classifier = pipeline.named_steps["classifier"]
    normalizer = pipeline.named_steps["normalization"]
    if classifier.classes_.tolist() != list(range(4)):
        raise ValueError("Unexpected logistic label order")
    schema = json.loads((source/"feature_schema.json").read_text(encoding="utf-8"))
    payload = {"schema_version": 1, "candidate": selection["primary_candidate"],
               "feature_names": list(FEATURE_NAMES), "labels": list(LABELS),
               "mean": normalizer.mean_.tolist(), "scale": normalizer.scale_.tolist(),
               "coefficients": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist(),
               "confidence_threshold": selection["confidence_threshold"],
               "landmarker_sha256": schema["model_sha256"], "frozen_source_sha256": source_hashes,
               "input": "raw 52 coefficients, no camera calibration subtraction",
               "trained_on_incoming_v2": False}
    portable = CameraClassifier(payload)
    with np.load(root/"data/features/features.npz", allow_pickle=False) as data:
        raw = data["X"].copy()
    expected, actual = pipeline.predict_proba(raw), portable.predict_proba(raw)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    if not np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1)):
        raise AssertionError("Portable export changed class predictions")
    destination = root/"models/camera_runtime"
    destination.mkdir(exist_ok=True)
    (destination/"classifier.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    # Check the saved payload and source integrity through the camera loader.
    loaded = CameraClassifier.load(destination/"classifier.json", root)
    np.testing.assert_array_equal(loaded.predict_proba(raw), actual)
    report = {"verified_samples": len(raw), "max_absolute_probability_error": float(np.abs(expected-actual).max()),
              "all_class_predictions_identical": True, "candidate": portable.name,
              "original_models_unchanged": all(checksum(root/name) == value for name, value in source_hashes.items()),
              "classifier_sha256": checksum(destination/"classifier.json"), "new_training": False}
    (destination/"export_verification.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
