"""Compare the installed upstream APIs with the production ONNX adapters."""
import json
import os
import shutil
from pathlib import Path
import importlib.metadata
import numpy as np
from basic_v2_common import LABELS, save_json
from github_expression_runtime import GithubExpressionModel

ROOT = Path(__file__).resolve().parent
os.environ["DEEPFACE_HOME"] = str(ROOT/"models/github/cache")
os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"


def main():
    from emotiefflib import facial_analysis
    from deepface import DeepFace
    from deepface.models.demography.onnx.Emotion import EmotionClient
    pixels = np.load(ROOT/"data/pixel_v3/processed/images.npy", mmap_mode="r")[:2,0].copy()
    rgb = [np.repeat(image[...,None],3,axis=2) for image in pixels]
    checks = {}
    for name, model_name in (("emotieff_b0", "enet_b0_8_best_vgaf"), ("emotieff_b2", "enet_b2_7")):
        adapter = GithubExpressionModel(name, gpu=False)
        facial_analysis.get_model_path_onnx = lambda model_name, p=ROOT/adapter.spec["path"]: str(p)
        recognizer = facial_analysis.EmotiEffLibRecognizer(engine="onnx", model_name=model_name)
        _, probabilities = recognizer.predict_emotions(rgb, logits=False)
        mapped = np.zeros((len(rgb),8))
        for index,label in enumerate(adapter.spec["labels"]):
            if label in LABELS:
                mapped[:, LABELS[label]] = probabilities[:,index]
        mapped /= mapped.sum(axis=1,keepdims=True)
        actual = adapter.predict(pixels)
        np.testing.assert_allclose(actual,mapped,atol=2e-4,rtol=1e-3)
        checks[name] = {"upstream_api_called": True, "max_abs_difference": float(np.abs(actual-mapped).max())}
    destination = ROOT/"models/github/cache/.deepface/weights/facial_expression_model_weights.onnx"
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/"models/github/deepface_emotion.onnx",destination)
    client = EmotionClient()
    original = np.atleast_2d(client.predict(rgb))
    adapter = GithubExpressionModel("deepface",gpu=False)
    mapped = np.zeros((len(rgb),8))
    for index,label in enumerate(adapter.spec["labels"]):
        mapped[:, LABELS[label]] = original[:,index]
    mapped /= mapped.sum(axis=1,keepdims=True)
    actual = adapter.predict(pixels)
    np.testing.assert_allclose(actual,mapped,atol=1e-5,rtol=1e-4)
    smoke = DeepFace.analyze(rgb[0], actions=("emotion",), detector_backend="skip", align=False, enforce_detection=False, silent=True)
    checks["deepface"] = {"upstream_api_called": True, "analyze_emotion_only_passed": bool(smoke[0]["emotion"]),
                          "max_abs_difference":float(np.abs(actual-mapped).max())}
    report = {"passed":True,"checks":checks,"versions":{n:importlib.metadata.version(n) for n in ("emotiefflib","deepface","cleanlab","onnxruntime")},
              "identity_age_gender_ethnicity_inference_enabled":False}
    save_json(ROOT/"reports/github_integrations/upstream_api_verification.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
