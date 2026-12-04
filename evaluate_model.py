"""Evaluate frozen models on the held-out development test partition once.

These are preliminary dataset results, not an independent actor/camera pilot.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from model_utils import (LABELS, check_probabilities, classification_metrics,
                         configure_tensorflow, file_sha256, load_bundle, save_csv, save_json)


def verify_selection(root, model_directory, bundle):
    path = model_directory/"selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection["test_used_for_selection"]:
        raise ValueError("The selected run reports test-based selection")
    if selection["feature_file_sha256"] != bundle.file_sha256:
        raise ValueError("Frozen run and feature bundle differ")
    if selection["feature_configuration_sha256"] != bundle.schema["configuration_sha256"]:
        raise ValueError("Model and feature extraction schemas differ")
    if file_sha256(model_directory/"training_plan.json") != selection["plan_sha256"]:
        raise ValueError("Training plan changed after selection")
    for artifact in selection["artifacts"].values():
        target = (root/artifact["path"]).resolve()
        if not target.is_relative_to(root.resolve()) or file_sha256(target) != artifact["sha256"]:
            raise ValueError(f"Frozen artifact mismatch: {artifact['path']}")
    return selection


def plots(output, primary_metrics, model_directory, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Nötr", "Gülüş", "Üzgün mimik", "Ağlama mimiği"]
    matrix = np.asarray(primary_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8.5, 7.3), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Purples", vmin=0)
    fig.colorbar(image, ax=ax, label="Örnek sayısı", shrink=0.8)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=names, yticklabels=names,
           xlabel="Model tahmini", ylabel="Kaynak etiketi", title="İlk model · sabit geliştirme testi")
    ax.tick_params(axis="x", rotation=15, labelsize=11)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=17,
                    color="white" if matrix[i, j] > matrix.max()/2 else "#302940")
    fig.savefig(output/"confusion_matrix.png", dpi=180)
    plt.close(fig)
    history_path = model_directory/"candidates"/f"{selection['best_mlp_candidate']}.json"
    history_record = json.loads(history_path.read_text(encoding="utf-8"))
    history = history_record["history"]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    epochs = np.arange(1, len(history["loss"])+1)
    ax.plot(epochs, history["loss"], label="Eğitim", color="#5e448d")
    ax.plot(epochs, history["val_loss"], label="Doğrulama", color="#d4894b")
    ax.axvline(history_record["best_epoch"], color="#a5a0ac", linestyle="--", label="Geri yüklenen epoch")
    ax.set(xlabel="Epoch", ylabel="Ağırlıklı çapraz entropi kaybı", title=f"MLP adayı: {selection['best_mlp_candidate']}")
    ax.legend()
    ax.grid(alpha=0.15)
    fig.savefig(output/"mlp_training_curve.png", dpi=180)
    plt.close(fig)


def write_summary(output, report):
    comparison = report["sequence_weighted_metrics"]
    metrics = comparison["primary"]
    coverage = report["combined_test_coverage"]
    lines = ["MIMIK - ILK SINIFLANDIRICI SONUCLARI", "",
             f"Dogrulamada secilen model: {report['primary_candidate']}",
             f"Test: {report['test_sample_count']} ornek / {report['test_group_count']} goruntu-oturum grubu", "",
             "SABITLENMIS ADAYLARIN TEST KARSILASTIRMASI (dizi agirlikli)",
             f"Lojistik regresyon Macro-F1: {comparison['logistic_regression']['macro_f1']:.4f}",
             f"MLP Macro-F1: {comparison['mlp']['macro_f1']:.4f}",
             "Test skorlarini gordukten sonra ana model veya ayarlar degistirilmedi.", "",
             "DOGRULAMADA SECILEN ANA MODEL", f"Macro-F1: {metrics['macro_f1']:.4f}",
             f"Dogruluk (dizi agirlikli): {metrics['accuracy']:.4f}", ""]
    for label in LABELS:
        item = metrics["per_class"][label]
        lines.append(f"{label}: precision={item['precision']:.3f}, recall={item['recall']:.3f}, F1={item['f1']:.3f}, test_ornegi={item['raw_support']}")
    lines += ["", f"Dogrulamada sabitlenen kararsizlik esigi: {report['fixed_confidence_threshold']}",
              f"Esigi gecen test ornegi: {report['selective_result']['accepted_samples']}/{report['test_sample_count']}",
              f"Yuz uygunlugu dahil kapsama: {coverage['classifier_confidence_accepted_test_samples']}/{coverage['prepared_test_candidates']}", "",
              "Bunlar on gelistirme sonuclaridir; yeni kisilerde kamera basarisi veya oyunculuk puani degildir.",
              f"Testte {metrics['per_class']['crying_face']['raw_support']} aglama etiketli ornek vardir. Kaynak etiketlerinin tam gorsel kontrolu tamamlanmadi.",
              "Model secimi ve kararsizlik esigi test sonucu gorulmeden sabitlendi.",
              "TFLite aktarimi, kamera entegrasyonu ve bagimsiz pilot henuz yapilmadi."]
    (output/"evaluation_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


def evaluate(root, features, model_directory, output):
    root = root.resolve()
    model_directory, output = (root/model_directory).resolve(), (root/output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(root/features, root)
    selection = verify_selection(root, model_directory, bundle)
    selection_hash = file_sha256(model_directory/"selection.json")
    report_path = output/"evaluation_report.json"
    if report_path.exists():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        if prior["selection_sha256"] != selection_hash or prior["feature_file_sha256"] != bundle.file_sha256:
            raise ValueError("An evaluation for a different frozen run already exists here")
        write_summary(output, prior)
        print("Existing evaluation retained; no new test predictions were made.", flush=True)
        return prior
    tf = configure_tensorflow()
    test = bundle.split("test")
    primary = tf.keras.models.load_model(model_directory/"mimik_classifier.keras", compile=False)
    mlp = tf.keras.models.load_model(model_directory/"best_mlp.keras", compile=False)
    logistic = joblib.load(model_directory/"logistic_regression.joblib")
    if primary.input_shape[-1] != 52 or primary.output_shape[-1] != 4 or primary.get_layer("training_normalization") is None:
        raise ValueError("Selected Keras input/output/normalization contract is invalid")
    probabilities = {
        "primary": check_probabilities(primary(test["X"], training=False), len(test["y"])),
        "mlp": check_probabilities(mlp(test["X"], training=False), len(test["y"])),
        "logistic_regression": check_probabilities(logistic.predict_proba(test["X"]), len(test["y"])),
    }
    comparison = {name: classification_metrics(test["y"], proba, test["sample_weight"]) for name, proba in probabilities.items()}
    threshold = selection["confidence_threshold"]
    proba = probabilities["primary"]
    keep = proba.max(axis=1) >= threshold
    selective_metrics = classification_metrics(test["y"][keep], proba[keep], test["sample_weight"][keep])
    predictions = proba.argmax(axis=1)
    source_results = {}
    for source in sorted(set(test["source_id"].tolist())):
        mask = test["source_id"] == source
        source_results[source] = classification_metrics(test["y"][mask], proba[mask], test["sample_weight"][mask])
    original_candidates = root/bundle.extraction_report["input_manifest"]
    with original_candidates.open(encoding="utf-8-sig", newline="") as handle:
        test_candidate_count = sum(row["development_split"] == "test" for row in csv.DictReader(handle))
    records = []
    for index in range(len(test["X"])):
        row = {"sample_id": str(test["sample_id"][index]), "source_id": str(test["source_id"][index]),
               "group_id": str(test["group_id"][index]), "image_path": str(test["image_path"][index]),
               "source_label": LABELS[int(test["y"][index])], "prediction": LABELS[int(predictions[index])],
               "confidence": float(proba[index].max()), "confidence_accepted": bool(keep[index]),
               "correct": bool(predictions[index] == test["y"][index]),
               "label_status": str(test["label_status"][index])}
        row.update({f"p_{label}": float(proba[index, i]) for i, label in enumerate(LABELS)})
        records.append(row)
    fields = list(records[0])
    save_csv(output/"test_predictions.csv", records, fields)
    save_csv(output/"test_errors.csv", (r for r in records if not r["correct"]), fields)
    save_csv(output/"model_comparison.csv", ({"model": name, "macro_f1": metrics["macro_f1"],
                                             "accuracy": metrics["accuracy"], "crying_precision": metrics["per_class"]["crying_face"]["precision"],
                                             "crying_recall": metrics["per_class"]["crying_face"]["recall"]} for name, metrics in comparison.items()),
             ("model", "macro_f1", "accuracy", "crying_precision", "crying_recall"))
    report = {
        "schema_version": 1, "evaluation_scope": "preliminary_grouped_development_test",
        "selection_sha256": selection_hash, "feature_file_sha256": bundle.file_sha256,
        "primary_family": selection["primary_family"], "primary_candidate": selection["primary_candidate"],
        "selection_frozen_before_test": True, "test_used_for_model_selection": False,
        "test_sample_count": len(test["y"]), "test_group_count": len(set(test["group_id"].tolist())),
        "sequence_weighted_metrics": comparison, "primary_source_metrics": source_results,
        "fixed_confidence_threshold": threshold,
        "selective_result": {"accepted_samples": int(keep.sum()), "rejected_as_uncertain": int((~keep).sum()),
                             "raw_coverage_of_feature_accepted_test": float(keep.mean()),
                             "sequence_weighted_coverage": float(test["sample_weight"][keep].sum()/test["sample_weight"].sum()),
                             "metrics_on_accepted": selective_metrics},
        "combined_test_coverage": {"prepared_test_candidates": test_candidate_count,
                                   "feature_accepted_test_samples": len(test["y"]),
                                   "classifier_confidence_accepted_test_samples": int(keep.sum()),
                                   "face_quality_coverage": len(test["y"])/test_candidate_count,
                                   "face_and_confidence_coverage": int(keep.sum())/test_candidate_count},
        "crying_test_groups": len(set(test["group_id"][test["y"] == 3].tolist())),
        "primary_parameter_count": primary.count_params(),
        "camera_validated": False, "new_actor_pilot_completed": False, "tflite_exported": False,
        "limitations": [
            "Source expression labels are not fully visually reviewed ground truth.",
            "Subject IDs are unavailable; grouping by sessions/images cannot guarantee unseen-person evaluation.",
            f"Only {int((test['y'] == 3).sum())} crying-labelled samples survived quality filtering in this test partition; precision and recall are unstable.",
            "Loss uses class balancing; softmax values are not calibrated confidence or an acting/exercise score.",
            "Metrics are conditional on passing face quality checks; total coverage is reported separately.",
            "Test model comparisons do not change the validation-selected primary model.",
            "Camera-domain performance, motion, coaching recommendations, tears and independent actor assessment remain untested.",
        ],
    }
    plots(output, comparison["primary"], model_directory, selection)
    save_json(report_path, report)
    metrics = comparison["primary"]
    write_summary(output, report)
    print(json.dumps({"primary": selection["primary_candidate"], "test_macro_f1": metrics["macro_f1"],
                      "test_accuracy": metrics["accuracy"], "crying": metrics["per_class"]["crying_face"],
                      "confidence_accepted": int(keep.sum()), "test_samples": len(test["y"]), "report": str(report_path)}, ensure_ascii=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--features", type=Path, default=Path("data/features"))
    parser.add_argument("--models", type=Path, default=Path("models/initial_classifier"))
    parser.add_argument("--output", type=Path, default=Path("reports/initial_classifier"))
    args = parser.parse_args()
    evaluate(args.root, args.features, args.models, args.output)


if __name__ == "__main__":
    main()
