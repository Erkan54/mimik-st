"""Expression-only ONNX adapters with explicit class and preprocessing contracts."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from basic_v2_common import LABELS, sha

ROOT = Path(__file__).resolve().parent
CORE = (0, 1, 2, 4, 5, 6, 7)


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values/values.sum(axis=1, keepdims=True)


def keep_local_crying(external, local):
    """External seven-class models cannot invent a crying or contempt mapping."""
    external, local = np.asarray(external), np.asarray(local)
    if external.shape != local.shape or external.ndim != 2 or external.shape[1] != 8:
        raise ValueError("Expected matching [N,8] probabilities")
    result = external.copy()
    result[:, CORE] *= (1-local[:, 3:4])/np.maximum(result[:, CORE].sum(axis=1, keepdims=True), 1e-12)
    result[:, 3] = local[:, 3]
    return result


class GithubExpressionModel:
    def __init__(self, identifier, root=ROOT, gpu=True):
        self.root = Path(root).resolve()
        registry = json.loads((self.root/"models/github/registry.json").read_text(encoding="utf-8"))
        self.spec = next(m for m in registry["models"] if m["id"] == identifier)
        path = (self.root/self.spec["path"]).resolve()
        if not path.is_relative_to(self.root) or sha(path) != self.spec["sha256"]:
            raise ValueError("External expression model checksum mismatch")
        import onnxruntime as ort
        if gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            # PyTorch supplies compatible CUDA 12/cuDNN 9 DLLs on this machine.
            import torch
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(directory=str(Path(torch.__file__).parent/"lib"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu and "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.input = self.session.get_inputs()[0]
        self.provider = self.session.get_providers()[0]
        self.label = {"emotieff_b0": "EmotiEffLib B0", "emotieff_b2": "EmotiEffLib B2", "deepface": "DeepFace"}[identifier]

    def preprocess(self, grey):
        grey = np.asarray(grey)
        if grey.ndim == 4 and grey.shape[1] == 1:
            grey = grey[:, 0]
        if grey.ndim == 2:
            grey = grey[None]
        if grey.ndim != 3 or grey.dtype != np.uint8:
            raise ValueError("Expected uint8 grayscale images [N,H,W]")
        size = self.spec["input_size"]
        resized = np.asarray([cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR) for image in grey])
        if self.spec["normalization"] == "raw_0_255_nhwc":
            return resized[..., None].astype(np.float32)
        rgb = np.repeat(resized[:, None], 3, axis=1).astype(np.float32)/255.
        return (rgb-np.asarray([.485,.456,.406], np.float32)[None,:,None,None])/np.asarray([.229,.224,.225], np.float32)[None,:,None,None]

    def predict(self, grey):
        inputs = self.preprocess(grey)
        size = self.input.shape[0]
        batches = [inputs[i:i+size] for i in range(0, len(inputs), size)] if isinstance(size, int) else [inputs]
        outputs = np.concatenate([self.session.run(None, {self.input.name: values})[0] for values in batches])
        if outputs.ndim != 2 or outputs.shape[1] != len(self.spec["labels"]) or not np.isfinite(outputs).all():
            raise ValueError("External expression output schema mismatch")
        if self.spec["id"] == "deepface":
            probabilities = outputs/np.maximum(outputs.sum(axis=1, keepdims=True), 1e-12)
        else:
            probabilities = softmax(outputs)
        mapped = np.zeros((len(probabilities), 8), np.float64)
        for index, name in enumerate(self.spec["labels"]):
            if name in LABELS:
                mapped[:, LABELS[name]] = probabilities[:, index]
        mapped /= np.maximum(mapped.sum(axis=1, keepdims=True), 1e-12)
        return mapped
