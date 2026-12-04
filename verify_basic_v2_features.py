"""Recompute a source-stratified feature sample without using the detection cache."""
import json
from collections import defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from basic_v2_common import read_csv, save_json, sha
from extract_features import OPTIONS, detect_one


def main():
    root = Path(__file__).resolve().parent
    directory = root/"data/basic_v2/features"
    report = json.loads((directory/"extraction_report.json").read_text(encoding="utf-8"))
    if sha(root/"data/basic_v2/processed/candidates.csv") != report["input_manifest_sha256"]:
        raise ValueError("Feature extraction does not belong to the current candidate manifest")
    by_source = defaultdict(list)
    for row in read_csv(directory/"accepted_samples.csv"):
        by_source[row["source_id"]].append(row)
    selected = []
    for rows in by_source.values():
        selected.extend(rows[i] for i in np.linspace(0, len(rows)-1, min(3, len(rows)), dtype=int))
    with np.load(directory/"features.npz", allow_pickle=False) as bundle:
        x = bundle["X"].copy()
        identifiers = bundle["sample_id"].copy()
    options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(
        model_asset_buffer=(root/"mimik_kamera/models/face_landmarker.task").read_bytes(), delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, **{k: v for k, v in OPTIONS.items() if k != "running_mode"})
    checked = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for row in selected:
            info, vector = detect_one(row, root, landmarker, mp)
            index = int(row["feature_index"])
            if info["status"] != "accepted" or identifiers[index] != row["sample_id"]:
                raise AssertionError("Recomputed geometry status or row alignment changed")
            np.testing.assert_allclose(vector, x[index], atol=1e-6, rtol=1e-5)
            checked.append({"sample_id": row["sample_id"], "source_id": row["source_id"],
                            "maximum_absolute_error": float(np.abs(np.asarray(vector)-x[index]).max())})
    result = {"sample_count": len(checked), "source_count": len(by_source), "feature_file_sha256": sha(directory/"features.npz"),
              "fresh_detection_checks": checked, "all_passed": True}
    save_json(root/"data/basic_v2/reports/fresh_feature_verification.json", result)
    print(json.dumps({"verified_samples": len(checked), "sources": len(by_source), "all_passed": True}), flush=True)


if __name__ == "__main__":
    main()
