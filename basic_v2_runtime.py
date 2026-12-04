"""NumPy-only runtime for an exported eight-class logistic or small MLP model."""
import json
from pathlib import Path

import numpy as np
import time

from basic_v2_common import NAMES, sha
from feature_contract import FEATURE_NAMES

TITLES = ("Nötr", "Gülümseme", "Üzgün ifade", "Ağlama ifadesi", "Kızgınlık", "Korku", "Tiksinme", "Şaşkınlık")


class BasicV2Classifier:
    titles = TITLES

    def __init__(self, payload):
        if payload["labels"] != list(NAMES) or payload["feature_names"] != list(FEATURE_NAMES):
            raise ValueError("Eight-class runtime schema mismatch")
        if payload["family"] == "extra_trees":
            self.family = "extra_trees"
            self.forest = payload["forest_arrays"]
            self.max_depth = int(payload["max_depth"])
            self.threshold = float(payload["confidence_threshold"])
            self.name = payload["candidate"]
            self.landmarker_sha256 = payload["landmarker_sha256"]
            if not 0 <= self.threshold <= 1 or self.forest["leaf_probabilities"].shape[1] != 8:
                raise ValueError("Invalid portable forest")
            return
        self.mean = np.asarray(payload["mean"], dtype=np.float64 if payload["family"] == "logistic_regression" else np.float32)
        self.scale = np.asarray(payload["scale"], dtype=self.mean.dtype)
        self.family = payload["family"]
        if self.family not in ("logistic_regression", "mlp"):
            raise ValueError("Unsupported runtime family")
        dtype = np.float64 if self.family == "logistic_regression" else np.float32
        self.layers = [(np.asarray(layer["kernel"], dtype=dtype), np.asarray(layer["bias"], dtype=dtype)) for layer in payload["layers"]]
        if self.mean.shape != (52,) or self.scale.shape != (52,) or (self.scale <= 0).any():
            raise ValueError("Invalid normalization")
        width = 52
        for kernel, bias in self.layers:
            if kernel.ndim != 2 or kernel.shape[0] != width or bias.shape != (kernel.shape[1],):
                raise ValueError("Invalid portable layer dimensions")
            width = kernel.shape[1]
        if width != 8 or not self.layers:
            raise ValueError("Portable model must output eight classes")
        for array in [self.mean, self.scale]+[a for pair in self.layers for a in pair]:
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite portable parameters")
        self.threshold = float(payload["confidence_threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        self.name = payload["candidate"]
        self.landmarker_sha256 = payload["landmarker_sha256"]

    @classmethod
    def load(cls, path, root):
        root = Path(root).resolve()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for name, expected in payload["frozen_source_sha256"].items():
            source = (root/name).resolve()
            if not source.is_relative_to(root) or sha(source) != expected:
                raise ValueError(f"V2 model artifact changed: {name}")
        if payload["family"] == "extra_trees":
            arrays_path = (root/payload["forest_arrays_path"]).resolve()
            if not arrays_path.is_relative_to(root) or sha(arrays_path) != payload["forest_arrays_sha256"]:
                raise ValueError("Portable forest array checksum mismatch")
            with np.load(arrays_path, allow_pickle=False) as archive:
                payload["forest_arrays"] = {key: archive[key].copy() for key in archive.files}
        return cls(payload)

    def predict_proba(self, raw):
        x = np.asarray(raw, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 52 or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError("Expected finite raw coefficients [N,52] in [0,1]")
        if self.family == "extra_trees":
            return self.forest_predict(x)
        x = x.copy()
        x -= self.mean
        x /= self.scale
        for index, (kernel, bias) in enumerate(self.layers):
            x = x @ kernel+bias
            if index+1 != len(self.layers):
                x = np.maximum(x, 0)
        x -= x.max(axis=1, keepdims=True)
        exp = np.exp(x)
        return exp/exp.sum(axis=1, keepdims=True)

    def forest_predict(self, x):
        f = self.forest
        result = []
        # Bound temporary node matrices for validation/test batch inference.
        for start in range(0, len(x), 128):
            values = x[start:start+128]
            nodes = np.broadcast_to(f["roots"], (len(values), len(f["roots"]))).copy()
            rows = np.arange(len(values))[:, None]
            for _ in range(self.max_depth+1):
                features = f["feature"][nodes]
                active = features >= 0
                if not active.any():
                    break
                left = values[rows, np.maximum(features, 0)] <= f["threshold"][nodes]
                children = np.where(left, f["left"][nodes], f["right"][nodes])
                nodes = np.where(active, children, nodes)
            leaf = f["leaf_index"][nodes]
            if (leaf < 0).any():
                raise ValueError("Forest traversal did not reach leaves")
            result.append(f["leaf_probabilities"][leaf].mean(axis=1))
        return np.concatenate(result) if result else np.empty((0, 8))

    def classify(self, raw):
        p = self.predict_proba(np.asarray(raw)[None, :])[0]
        index = int(p.argmax())
        return {"probabilities": p, "index": index, "uncertain": float(p[index]) < self.threshold}


def export_forest_arrays(model, path):
    roots, features, thresholds, left, right, leaf_indexes, probabilities = [], [], [], [], [], [], []
    offset = leaf_offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        roots.append(offset)
        features.append(tree.feature.astype(np.int16))
        thresholds.append(tree.threshold)
        left.append(np.where(tree.children_left >= 0, tree.children_left+offset, -1).astype(np.int32))
        right.append(np.where(tree.children_right >= 0, tree.children_right+offset, -1).astype(np.int32))
        leaves = tree.children_left < 0
        indexes = np.full(tree.node_count, -1, dtype=np.int32)
        indexes[leaves] = np.arange(int(leaves.sum()))+leaf_offset
        leaf_indexes.append(indexes)
        values = tree.value[leaves, 0, :].astype(np.float64)
        values /= values.sum(axis=1, keepdims=True)
        probabilities.append(values)
        offset += tree.node_count
        leaf_offset += int(leaves.sum())
    arrays = {"roots": np.asarray(roots, dtype=np.int32), "feature": np.concatenate(features),
              "threshold": np.concatenate(thresholds), "left": np.concatenate(left), "right": np.concatenate(right),
              "leaf_index": np.concatenate(leaf_indexes), "leaf_probabilities": np.concatenate(probabilities)}
    with Path(path).open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    return arrays

