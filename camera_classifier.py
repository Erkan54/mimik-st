"""Portable inference for the frozen four-class logistic model, using NumPy only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from feature_contract import FEATURE_NAMES

LABELS = ("neutral", "smile", "sad_face", "crying_face")
TITLES = ("Nötr", "Gülümseme", "Üzgün ifade", "Ağlama ifadesi")


class CameraClassifier:
    def __init__(self, payload):
        if payload["feature_names"] != list(FEATURE_NAMES) or payload["labels"] != list(LABELS):
            raise ValueError("Camera model feature or label order mismatch")
        self.mean = np.asarray(payload["mean"], dtype=np.float64)
        self.scale = np.asarray(payload["scale"], dtype=np.float64)
        self.coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        self.intercept = np.asarray(payload["intercept"], dtype=np.float64)
        if (self.mean.shape != (52,) or self.scale.shape != (52,) or
                self.coefficients.shape != (4, 52) or self.intercept.shape != (4,)):
            raise ValueError("Invalid camera model dimensions")
        for value in (self.mean, self.scale, self.coefficients, self.intercept):
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite camera model parameters")
        self.threshold = float(payload["confidence_threshold"])
        if (self.scale <= 0).any() or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid camera normalization or confidence threshold")
        self.name = payload["candidate"]
        self.landmarker_sha256 = payload["landmarker_sha256"]

    @classmethod
    def load(cls, path, root):
        path, root = Path(path), Path(root).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        for name, expected in payload["frozen_source_sha256"].items():
            source = (root/name).resolve()
            if not source.is_relative_to(root) or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen classifier source changed: {name}")
        return cls(payload)

    def predict_proba(self, raw):
        # Match StandardScaler's float32 in-place normalization before the
        # original float64 logistic coefficients; never subtract camera baseline.
        values = np.asarray(raw, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 52 or not np.isfinite(values).all():
            raise ValueError("Expected finite raw camera features [N,52]")
        if (values < 0).any() or (values > 1).any():
            raise ValueError("Raw camera coefficients must be in [0,1]")
        normalized = values.copy()
        normalized -= self.mean
        normalized /= self.scale
        logits = normalized @ self.coefficients.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities/probabilities.sum(axis=1, keepdims=True)

    def classify(self, raw):
        probability = self.predict_proba(np.asarray(raw)[None, :])[0]
        index = int(probability.argmax())
        return {"probabilities": probability, "index": index,
                "uncertain": float(probability[index]) < self.threshold}
