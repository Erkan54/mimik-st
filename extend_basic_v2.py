"""Validation-only extension with nonlinear tree candidates; final frozen holdout."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from basic_v2_common import LABELS, NAMES, assert_frozen, save_json, sha
from basic_v2_runtime import BasicV2Classifier, export_forest_arrays
from feature_contract import FEATURE_NAMES
from train_basic_v2 import load_features, metrics, parameters, threshold_on_validation, write_summary


def main():
    root = Path(__file__).resolve().parent
    original = root/"models/basic_v2"
    output = root/"models/basic_v2_extended"
    reports = root/"reports/basic_v2_extended"
    output.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    if (output/"selection.json").exists():
        raise ValueError("Extended selection already frozen")
    baseline = json.loads((original/"selection.json").read_text(encoding="utf-8"))
    views, extraction, schema = load_features(root)
    train, validation = views["train"], views["validation"]
    params = parameters(train)
    configs = [(200, 12, 3, "balanced"), (250, None, 2, "balanced"),
               (250, 16, 3, "sqrt_balanced"), (250, 16, 3, "sequence_only")]
    plan = {"reason": "Logistic and MLP validation Macro-F1 was insufficient; compare nonlinear tree families using validation only.",
            "baseline_validation_macro_f1": baseline["validation_metrics"]["weighted_macro_f1"],
            "candidates": [list(c) for c in configs], "seed": 42, "test_metrics_used_for_decision": False,
            "selection_rule": "Best family-weighted validation Macro-F1 across frozen baseline and these predeclared forest configurations; ties retain baseline.",
            "feature_sha256": extraction["feature_file_sha256"],
            "source_sha256": {name: sha(root/name) for name in ("extend_basic_v2.py", "basic_v2_runtime.py")}}
    save_json(output/"training_plan.json", plan)
    records = []
    best = None
    started = time.perf_counter()
    for trees, depth, leaf, weighting in configs:
        weights = train["sample_weight"].astype(np.float64)
        if weighting == "balanced":
            weights *= params["class_weights"][train["y"]]
        elif weighting == "sqrt_balanced":
            weights *= np.sqrt(params["class_weights"][train["y"]])
        name = f"extra_{trees}_depth{depth}_leaf{leaf}_{weighting}"
        print(f"Training {name}", flush=True)
        model = ExtraTreesClassifier(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, max_features=1., random_state=42, n_jobs=1)
        model.fit(train["X"], train["y"], sample_weight=weights)
        p = model.predict_proba(validation["X"])
        score = metrics(validation, p)
        record = {"candidate": name, "validation_macro_f1": score["weighted_macro_f1"], "validation_metrics": score,
                  "trees": trees, "depth": depth, "min_samples_leaf": leaf, "weighting": weighting}
        records.append(record)
        print(f"{name}: validation weighted Macro-F1={score['weighted_macro_f1']:.4f}", flush=True)
        if best is None or score["weighted_macro_f1"] > best[0]["validation_macro_f1"]:
            best = record, model, p
    save_json(reports/"validation_comparison.json", records)
    if best[0]["validation_macro_f1"] <= baseline["validation_metrics"]["weighted_macro_f1"]:
        save_json(output/"selection.json", {"selected_baseline": True, "baseline_selection_sha256": sha(original/"selection.json"), "plan_sha256": sha(output/"training_plan.json")})
        save_json(root/"models/active_basic_v2.json", {"runtime_path": "models/basic_v2/runtime.json", "runtime_sha256": sha(original/"runtime.json"), "selection_scope": "validation only"})
        print("Baseline retained by validation selection", flush=True)
        return
    record, model, probability = best
    joblib.dump(model, output/"classifier.joblib")
    arrays = export_forest_arrays(model, output/"forest_arrays.npz")
    confidence = threshold_on_validation(validation, probability)
    save_json(output/"confidence_threshold.json", confidence)
    save_json(output/"labels.json", {"schema_version": 2, "labels": LABELS})
    save_json(output/"feature_schema.json", schema)
    selection = {"candidate": record["candidate"], "family": "extra_trees", "validation_metrics": record["validation_metrics"],
                 "confidence_threshold": confidence["selected_threshold"], "test_used_for_selection": False,
                 "plan_sha256": sha(output/"training_plan.json"), "training_seconds": time.perf_counter()-started,
                 "artifacts": {name: sha(output/name) for name in ("classifier.joblib", "forest_arrays.npz", "labels.json", "feature_schema.json", "confidence_threshold.json")}}
    save_json(output/"selection.json", selection)
    payload = {"schema_version": 2, "family": "extra_trees", "candidate": record["candidate"], "labels": list(NAMES),
               "feature_names": list(FEATURE_NAMES), "landmarker_sha256": schema["model_sha256"],
               "max_depth": max(e.tree_.max_depth for e in model.estimators_), "confidence_threshold": confidence["selected_threshold"],
               "forest_arrays_path": (output/"forest_arrays.npz").relative_to(root).as_posix(), "forest_arrays_sha256": sha(output/"forest_arrays.npz"),
               "frozen_source_sha256": {(output/name).relative_to(root).as_posix(): sha(output/name) for name in ("selection.json", "classifier.joblib", "labels.json")}}
    save_json(output/"runtime.json", payload)
    portable = BasicV2Classifier.load(output/"runtime.json", root)
    raw = np.concatenate([validation["X"], views["test"]["X"]])
    expected, actual = model.predict_proba(raw), portable.predict_proba(raw)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    if not np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1)):
        raise AssertionError("Forest export changed class predictions")
    durations = []
    for row in validation["X"][:200]:
        tick = time.perf_counter()
        portable.classify(row)
        durations.append((time.perf_counter()-tick)*1000)
    save_json(output/"runtime_verification.json", {"verified_samples": len(raw), "max_probability_error": float(np.abs(actual-expected).max()),
               "all_class_predictions_identical": True, "runtime_array_bytes": (output/"forest_arrays.npz").stat().st_size,
               "single_frame_runtime_median_ms": float(np.median(durations)), "single_frame_runtime_p95_ms": float(np.percentile(durations, 95))})
    test = views["test"]
    test_probability = model.predict_proba(test["X"])
    result = metrics(test, test_probability)
    prepared = json.loads((root/"data/basic_v2/reports/preparation_report.json").read_text(encoding="utf-8"))
    assert_frozen(root, prepared["v1_artifact_sha256"])
    keep = test_probability.max(axis=1) >= confidence["selected_threshold"]
    report = {"candidate": record["candidate"], "family": "extra_trees", "selection_sha256": sha(output/"selection.json"),
              "feature_file_sha256": extraction["feature_file_sha256"], "test_metrics": result,
              "confidence_threshold": confidence["selected_threshold"], "raw_confidence_coverage": float(keep.mean()),
              "weighted_confidence_coverage": float(test["sample_weight"][keep].sum()/test["sample_weight"].sum()),
              "test_semantics": prepared["split_semantics"], "subject_independent": False, "camera_validated": False,
              "split_counts": extraction["accepted_splits"], "source_counts": extraction["accepted_sources"],
              "training_seconds": selection["training_seconds"], "v1_frozen_artifacts_unchanged": True,
              "limitations": ["Source labels unreviewed; image-domain content-family holdout only, not unseen-person camera accuracy.",
                              "Crying test support is very small.", "Forty rule-based acting profiles are a separate unimplemented layer."]}
    save_json(reports/"evaluation_report.json", report)
    from prepare_dataset import write_csv
    predictions = [{"sample_id": str(test["sample_id"][i]), "source_id": str(test["source_id"][i]),
                    "true_label": NAMES[int(test["y"][i])], "predicted_label": NAMES[int(test_probability[i].argmax())],
                    "confidence": float(test_probability[i].max()), "sample_weight": float(test["sample_weight"][i])} for i in range(len(test["y"]))]
    write_csv(reports/"test_predictions.csv", predictions)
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
    ax.set(xlabel="Predicted", ylabel="Source label", title="Selected eight-class model: content-family holdout")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(reports/"confusion_matrix.png", dpi=160)
    plt.close(fig)
    save_json(root/"models/active_basic_v2.json", {"runtime_path": (output/"runtime.json").relative_to(root).as_posix(),
              "runtime_sha256": sha(output/"runtime.json"), "selection_scope": "validation only"})
    print(json.dumps({"selected": record["candidate"], "validation_macro_f1": record["validation_macro_f1"],
                      "test_macro_f1": result["weighted_macro_f1"], "test_accuracy": result["weighted_accuracy"]}), flush=True)


if __name__ == "__main__":
    main()
