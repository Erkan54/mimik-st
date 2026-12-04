"""Finish export and evaluation of the already frozen tree selection; no refit."""
import json
import time
from pathlib import Path

import joblib
import numpy as np

from basic_v2_common import NAMES, assert_frozen, save_json, sha
from basic_v2_runtime import BasicV2Classifier
from train_basic_v2 import load_features, metrics, write_summary


def main():
    root = Path(__file__).resolve().parent
    output, reports = root/"models/basic_v2_extended", root/"reports/basic_v2_extended"
    if (reports/"evaluation_report.json").exists():
        raise ValueError("Frozen test evaluation already exists")
    selection = json.loads((output/"selection.json").read_text(encoding="utf-8"))
    for name, expected in selection["artifacts"].items():
        if sha(output/name) != expected:
            raise ValueError(f"Selected artifact changed: {name}")
    views, extraction, _ = load_features(root)
    model = joblib.load(output/"classifier.joblib")
    portable = BasicV2Classifier.load(output/"runtime.json", root)
    raw = np.concatenate([views["validation"]["X"], views["test"]["X"]])
    expected, actual = model.predict_proba(raw), portable.predict_proba(raw)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    if not np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1)):
        raise AssertionError("Forest export changed class predictions")
    durations = []
    for row in views["validation"]["X"][:200]:
        started = time.perf_counter()
        prediction = portable.classify(row)
        durations.append((time.perf_counter()-started)*1000)
        if len(prediction["probabilities"]) != 8:
            raise AssertionError("Camera prediction must have eight classes")
    save_json(output/"runtime_verification.json", {"verified_samples": len(raw), "max_probability_error": float(np.abs(actual-expected).max()),
              "all_class_predictions_identical": True, "runtime_array_bytes": (output/"forest_arrays.npz").stat().st_size,
              "single_frame_runtime_median_ms": float(np.median(durations)), "single_frame_runtime_p95_ms": float(np.percentile(durations, 95)),
              "finalization_source_sha256": {name: sha(root/name) for name in ("finalize_basic_v2_extended.py", "basic_v2_runtime.py")}})
    test = views["test"]
    p = model.predict_proba(test["X"])
    result = metrics(test, p)
    threshold = selection["confidence_threshold"]
    keep = p.max(axis=1) >= threshold
    prepared = json.loads((root/"data/basic_v2/reports/preparation_report.json").read_text(encoding="utf-8"))
    assert_frozen(root, prepared["v1_artifact_sha256"])
    report = {"candidate": selection["candidate"], "family": "extra_trees", "selection_sha256": sha(output/"selection.json"),
              "feature_file_sha256": extraction["feature_file_sha256"], "test_metrics": result,
              "confidence_threshold": threshold, "raw_confidence_coverage": float(keep.mean()),
              "weighted_confidence_coverage": float(test["sample_weight"][keep].sum()/test["sample_weight"].sum()),
              "test_semantics": prepared["split_semantics"], "subject_independent": False, "camera_validated": False,
              "split_counts": extraction["accepted_splits"], "source_counts": extraction["accepted_sources"],
              "training_seconds": selection["training_seconds"], "v1_frozen_artifacts_unchanged": True,
              "limitations": ["Source labels unreviewed; content-family image holdout, not unseen-person camera accuracy.",
                              "Crying test support is five images.", "Forty rule-based acting profiles are a separate layer, not trained here."]}
    save_json(reports/"evaluation_report.json", report)
    from prepare_dataset import write_csv
    write_csv(reports/"test_predictions.csv", [{"sample_id": str(test["sample_id"][i]), "source_id": str(test["source_id"][i]),
              "true_label": NAMES[int(test["y"][i])], "predicted_label": NAMES[int(p[i].argmax())],
              "confidence": float(p[i].max()), "sample_weight": float(test["sample_weight"][i])} for i in range(len(test["y"]))])
    write_summary(reports, report, extraction)
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(reports/"matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    cm = np.asarray(result["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(8), NAMES, rotation=40, ha="right")
    ax.set_yticks(range(8), NAMES)
    ax.set(xlabel="Predicted", ylabel="Source label", title="Eight-class model: content-family holdout")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(reports/"confusion_matrix.png", dpi=160)
    plt.close(fig)
    save_json(root/"models/active_basic_v2.json", {"runtime_path": (output/"runtime.json").relative_to(root).as_posix(),
              "runtime_sha256": sha(output/"runtime.json"), "selection_scope": "validation only"})
    print(json.dumps({"selected": selection["candidate"], "validation_macro_f1": selection["validation_metrics"]["weighted_macro_f1"],
                      "test_macro_f1": result["weighted_macro_f1"], "test_accuracy": result["weighted_accuracy"],
                      "raw_test_accuracy": result["raw_accuracy"], "per_class": result["per_class"]}), flush=True)


if __name__ == "__main__":
    main()
