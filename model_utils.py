"""Data provenance, training-only weighting, and fixed four-class evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)

from feature_contract import FEATURE_NAMES

LABELS = ("neutral", "smile", "sad_face", "crying_face")
CLASS_IDS = np.arange(4)
SPLITS = ("train", "validation", "test")


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def save_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class FeatureBundle:
    arrays: dict
    directory: Path
    file_sha256: str
    schema: dict
    extraction_report: dict

    def split(self, name):
        if name not in SPLITS:
            raise ValueError(f"Unknown split: {name}")
        mask = self.arrays["development_split"] == name
        return {key: value[mask] for key, value in self.arrays.items()
                if value.ndim > 0 and len(value) == len(mask) and key != "feature_names"}


def load_bundle(directory, root):
    directory, root = Path(directory).resolve(), Path(root).resolve()
    schema = json.loads((directory/"feature_schema.json").read_text(encoding="utf-8"))
    schema_contents = {key: value for key, value in schema.items() if key != "configuration_sha256"}
    if json_sha256(schema_contents) != schema["configuration_sha256"]:
        raise ValueError("Feature schema hash mismatch")
    extraction = json.loads((directory/"extraction_report.json").read_text(encoding="utf-8"))
    with np.load(directory/"features.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if any(value.dtype.kind == "O" for value in arrays.values()):
        raise ValueError("Object arrays are not supported")
    if not bool(arrays["full_input_processed"]) or not extraction["full_input_processed"]:
        raise ValueError("Partial smoke extraction cannot be used for training")
    if arrays["feature_names"].tolist() != list(FEATURE_NAMES) or schema["features"] != list(FEATURE_NAMES):
        raise ValueError("Feature name/order mismatch")
    if schema["normalization"] != "none_raw_coefficients":
        raise ValueError("Expected raw coefficients; refusing double normalization")
    if str(arrays["configuration_sha256"]) != schema["configuration_sha256"]:
        raise ValueError("Array/schema configuration mismatch")
    manifest = (root/extraction["input_manifest"]).resolve()
    if not manifest.is_relative_to(root) or file_sha256(manifest) != str(arrays["input_manifest_sha256"]):
        raise ValueError("Input manifest provenance mismatch")
    if extraction["input_manifest_sha256"] != str(arrays["input_manifest_sha256"]):
        raise ValueError("Extraction report provenance mismatch")
    x, y, weights = arrays["X"], arrays["y"], arrays["sample_weight"]
    count = len(x)
    if x.shape != (count, 52) or x.dtype != np.float32 or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Expected finite float32 raw features in [0,1], shape [N,52]")
    if y.shape != (count,) or y.dtype != np.int64 or not np.isin(y, CLASS_IDS).all():
        raise ValueError("Invalid class IDs")
    if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid sequence weights")
    for key in ("sample_id", "source_id", "group_id", "session_id", "sequence_id", "development_split", "label", "label_status"):
        if arrays[key].shape != (count,):
            raise ValueError(f"Misaligned metadata: {key}")
    if len(set(arrays["sample_id"].tolist())) != count:
        raise ValueError("Duplicate sample IDs")
    if not np.array_equal(arrays["label"], np.array(LABELS)[y]):
        raise ValueError("Label names and IDs disagree")
    if not np.isin(arrays["development_split"], SPLITS).all():
        raise ValueError("Unknown development split")
    if np.any(arrays["group_id"] == ""):
        raise ValueError("Missing group IDs")
    for key in ("group_id", "session_id", "image_sha256"):
        seen = defaultdict(set)
        for index, value in enumerate(arrays[key]):
            if value:
                identifier = (str(arrays["source_id"][index]), str(value)) if key == "session_id" else str(value)
                seen[identifier].add(str(arrays["development_split"][index]))
        if any(len(values) > 1 for values in seen.values()):
            raise ValueError(f"Split leakage by {key}")
    bundle = FeatureBundle(arrays, directory, file_sha256(directory/"features.npz"), schema, extraction)
    for split in SPLITS:
        view = bundle.split(split)
        if set(view["y"].tolist()) != set(CLASS_IDS):
            raise ValueError(f"Every class must occur in {split}")
    return bundle


def training_parameters(train, variance_floor=1e-6):
    """Only a training view is accepted; weights balance sequences, then classes."""
    if not np.all(train["development_split"] == "train"):
        raise ValueError("Normalizer and class weights must use training rows only")
    x, y, base = train["X"].astype(np.float64), train["y"], train["sample_weight"].astype(np.float64)
    if len(x) == 0 or not np.isfinite(base).all() or np.any(base <= 0):
        raise ValueError("Empty training data or invalid weights")
    mean = np.average(x, axis=0, weights=base)
    variance = np.maximum(np.average(np.square(x-mean), axis=0, weights=base), variance_floor)
    class_mass = np.bincount(y, weights=base, minlength=4)
    if np.any(class_mass <= 0):
        raise ValueError("Training partition is missing a class")
    class_weights = base.sum()/(4*class_mass)
    combined = base*class_weights[y]
    loss_scale = len(x)/combined.sum()
    return {"mean": mean.astype(np.float32), "variance": variance.astype(np.float32),
            "class_weights": class_weights, "loss_weight_scale": float(loss_scale),
            "training_weights": (combined*loss_scale).astype(np.float32),
            "base_class_weight_mass": class_mass, "variance_floor": variance_floor}


def validation_loss_weights(view, parameters):
    if not np.all(view["development_split"] == "validation"):
        raise ValueError("Expected validation data, not test data")
    return (view["sample_weight"]*parameters["class_weights"][view["y"]]*parameters["loss_weight_scale"]).astype(np.float32)


def check_probabilities(probabilities, size):
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (size, 4) or not np.isfinite(values).all() or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Expected four finite, normalized class probabilities per sample")
    # Remove float32 softmax rounding before statistical log-loss calculations.
    return values/values.sum(axis=1, keepdims=True)


def classification_metrics(y, probabilities, weights):
    y, weights = np.asarray(y), np.asarray(weights, dtype=float)
    probabilities = check_probabilities(probabilities, len(y))
    if len(y) == 0:
        return None
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predictions, labels=CLASS_IDS, sample_weight=weights, zero_division=0)
    present = np.unique(y)
    return {
        "sample_count": len(y), "sum_sequence_weights": float(weights.sum()),
        "macro_f1": float(f1.mean()),
        "macro_f1_present_target_classes": float(f1[present].mean()),
        "accuracy": float(accuracy_score(y, predictions, sample_weight=weights)),
        "unweighted_macro_f1": float(f1_score(y, predictions, labels=CLASS_IDS, average="macro", zero_division=0)),
        "unweighted_accuracy": float(accuracy_score(y, predictions)),
        "log_loss": float(log_loss(y, probabilities, labels=CLASS_IDS, sample_weight=weights)),
        "confusion_matrix": confusion_matrix(y, predictions, labels=CLASS_IDS).tolist(),
        "weighted_confusion_matrix": confusion_matrix(y, predictions, labels=CLASS_IDS, sample_weight=weights).tolist(),
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                              "raw_support": int((y == i).sum()), "predicted_count": int((predictions == i).sum()),
                              "weighted_support": float(support[i])} for i, label in enumerate(LABELS)},
    }


def choose_confidence_threshold(validation, probabilities, minimum_coverage=0.8, minimum_class_coverage=0.5):
    if not np.all(validation["development_split"] == "validation"):
        raise ValueError("Abstention thresholds must be selected on validation data only")
    y, weights = validation["y"], validation["sample_weight"]
    probabilities = check_probabilities(probabilities, len(y))
    trials = []
    for threshold in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        keep = probabilities.max(axis=1) >= threshold
        coverage = float(weights[keep].sum()/weights.sum())
        class_coverage = {label: float(weights[keep & (y == i)].sum()/weights[y == i].sum())
                          for i, label in enumerate(LABELS)}
        if coverage < minimum_coverage or min(class_coverage.values()) < minimum_class_coverage:
            continue
        metrics = classification_metrics(y[keep], probabilities[keep], weights[keep])
        trials.append({"threshold": threshold, "weighted_coverage": coverage, "class_coverage": class_coverage,
                       "accepted_macro_f1": metrics["macro_f1"]})
    selected = max(trials, key=lambda trial: (trial["accepted_macro_f1"], trial["weighted_coverage"], -trial["threshold"]))
    return {"selected_threshold": selected["threshold"], "selected": selected, "eligible_trials": trials,
            "minimum_weighted_coverage": minimum_coverage, "minimum_class_coverage": minimum_class_coverage,
            "note": "Validation-only heuristic; probabilities are not calibrated or an acting score."}


def configure_tensorflow():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    return tf


def keras_normalization(tf, parameters):
    return tf.keras.layers.Normalization(axis=-1, mean=parameters["mean"].tolist(),
                                         variance=parameters["variance"].tolist(), name="training_normalization")


def export_logistic_keras(tf, pipeline, parameters):
    inputs = tf.keras.Input(shape=(52,), dtype="float32", name="face_coefficients")
    normalized = keras_normalization(tf, parameters)(inputs)
    dense = tf.keras.layers.Dense(4, activation="softmax", trainable=False, name="expression_probabilities")
    model = tf.keras.Model(inputs, dense(normalized), name="mimik_logistic_classifier")
    classifier = pipeline.named_steps["classifier"]
    if classifier.classes_.tolist() != CLASS_IDS.tolist():
        raise ValueError("Unexpected logistic class order")
    dense.set_weights([classifier.coef_.T.astype(np.float32), classifier.intercept_.astype(np.float32)])
    return model
