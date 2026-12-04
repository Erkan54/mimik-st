"""Train eight-class baselines, freeze validation selection, then evaluate once."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from basic_v2_common import LABELS, NAMES, assert_frozen, read_csv, save_json, sha
from basic_v2_runtime import BasicV2Classifier
from feature_contract import FEATURE_NAMES
from model_utils import configure_tensorflow

CLASS_IDS = np.arange(8)
SEEDS = (42, 43, 44)
ARCHITECTURES = ((64, 32), (128, 64))


def metrics(view, p):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(view["y"]), 8) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid eight-class probabilities")
    p = p/p.sum(axis=1, keepdims=True)
    y, w, predicted = view["y"], view["sample_weight"], p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=CLASS_IDS, sample_weight=w, zero_division=0)
    return {"samples": len(y), "weighted_macro_f1": float(f1.mean()),
            "raw_macro_f1": float(f1_score(y, predicted, labels=CLASS_IDS, average="macro", zero_division=0)),
            "weighted_accuracy": float(accuracy_score(y, predicted, sample_weight=w)),
            "raw_accuracy": float(accuracy_score(y, predicted)), "weighted_log_loss": float(log_loss(y, p, labels=CLASS_IDS, sample_weight=w)),
            "confusion_matrix": confusion_matrix(y, predicted, labels=CLASS_IDS).tolist(),
            "weighted_confusion_matrix": confusion_matrix(y, predicted, labels=CLASS_IDS, sample_weight=w).tolist(),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                  "raw_support": int((y == i).sum()), "weighted_support": float(support[i]),
                                  "predicted_count": int((predicted == i).sum())} for i, name in enumerate(NAMES)}}


def parameters(train):
    if not np.all(train["development_split"] == "train"):
        raise ValueError("Normalizer and class weights require training rows only")
    x, y, w = train["X"].astype(np.float64), train["y"], train["sample_weight"].astype(np.float64)
    mean = np.average(x, axis=0, weights=w)
    variance = np.maximum(np.average((x-mean)**2, axis=0, weights=w), 1e-6)
    mass = np.bincount(y, weights=w, minlength=8)
    if len(mass) != 8 or (mass <= 0).any():
        raise ValueError("Every class must have training examples")
    class_weights = w.sum()/(8*mass)
    weights = w*class_weights[y]
    loss_scale = len(x)/weights.sum()
    return {"mean": mean.astype(np.float32), "variance": variance.astype(np.float32), "class_weights": class_weights,
            "loss_weight_scale": float(loss_scale), "training_weights": (weights*loss_scale).astype(np.float32),
            "class_weight_mass": mass}


def threshold_on_validation(validation, p):
    if not np.all(validation["development_split"] == "validation"):
        raise ValueError("Confidence selection is validation-only")
    trials = []
    for threshold in (0., .4, .5, .6, .7, .8, .9):
        keep = p.max(axis=1) >= threshold
        coverage = float(validation["sample_weight"][keep].sum()/validation["sample_weight"].sum())
        per_class = [float(validation["sample_weight"][keep & (validation["y"] == i)].sum()/validation["sample_weight"][validation["y"] == i].sum()) for i in CLASS_IDS]
        if coverage >= .8 and min(per_class) >= .5:
            view = {k: v[keep] for k, v in validation.items()}
            trials.append({"threshold": threshold, "weighted_coverage": coverage, "minimum_class_coverage": min(per_class),
                           "accepted_macro_f1": metrics(view, p[keep])["weighted_macro_f1"]})
    chosen = max(trials, key=lambda t: (t["accepted_macro_f1"], t["weighted_coverage"], -t["threshold"]))
    return {"selected_threshold": chosen["threshold"], "selected": chosen, "eligible_trials": trials,
            "scope": "validation only; coverage weighted by content/sequence families"}


def load_features(root):
    directory = root/"data/basic_v2/features"
    extraction = json.loads((directory/"extraction_report.json").read_text(encoding="utf-8"))
    schema = json.loads((directory/"feature_schema.json").read_text(encoding="utf-8"))
    if not extraction["full_input_processed"] or sha(directory/"features.npz") != extraction["feature_file_sha256"]:
        raise ValueError("Feature data incomplete or changed")
    if sha(root/"data/basic_v2/processed/candidates.csv") != extraction["input_manifest_sha256"]:
        raise ValueError("Feature input provenance mismatch")
    with np.load(directory/"features.npz", allow_pickle=False) as bundle:
        arrays = {k: bundle[k].copy() for k in bundle.files}
    if arrays["feature_names"].tolist() != list(FEATURE_NAMES) or schema["labels"] != LABELS:
        raise ValueError("Eight-class feature schema mismatch")
    if arrays["X"].dtype != np.float32 or arrays["X"].shape != (len(arrays["y"]), 52) or arrays["y"].dtype != np.int64:
        raise ValueError("Invalid feature dimensions or dtype")
    if not np.isfinite(arrays["X"]).all() or (arrays["X"] < 0).any() or (arrays["X"] > 1).any():
        raise ValueError("Invalid feature coefficients")
    if not np.array_equal(arrays["label"], np.asarray(NAMES)[arrays["y"]]):
        raise ValueError("Class names and IDs disagree")
    seen = {}
    for group, split in zip(arrays["group_id"], arrays["development_split"]):
        if group in seen and seen[group] != split:
            raise ValueError("Content group leakage")
        seen[group] = split
    views = {}
    count = len(arrays["X"])
    for split in ("train", "validation", "test"):
        mask = arrays["development_split"] == split
        views[split] = {k: v[mask] for k, v in arrays.items() if v.ndim == 1 and len(v) == count and k != "feature_names"}
        views[split]["X"] = arrays["X"][mask]
        if set(views[split]["y"].tolist()) != set(CLASS_IDS):
            raise ValueError(f"Missing class in {split}")
    return views, extraction, schema


def train(root, output, epochs):
    output = root/output
    reports = root/"reports/basic_v2"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    if (output/"selection.json").exists():
        raise ValueError("Selection already frozen; use a new output directory for a new experiment")
    prepared = json.loads((root/"data/basic_v2/reports/preparation_report.json").read_text(encoding="utf-8"))
    assert_frozen(root, prepared["v1_artifact_sha256"])
    views, extraction, schema = load_features(root)
    training, validation = views["train"], views["validation"]
    params = parameters(training)
    plan = {"labels": LABELS, "feature_sha256": extraction["feature_file_sha256"],
            "logistic_C": [.1, 1., 10.], "architectures": [list(w) for w in ARCHITECTURES], "seeds": list(SEEDS),
            "final_seed": 42, "epochs": epochs, "batch_size": 128, "dropout": .2, "learning_rate": .001,
            "early_stopping": {"monitor": "val_loss", "patience": 10, "restore_best_weights": True},
            "selection": "Mean weighted validation Macro-F1 selects MLP architecture; fixed seed 42. Compare that MLP to best validation logistic C. Ties favor logistic.",
            "normalization_scope": "weighted training rows only; raw 52-coefficient input",
            "test_used_for_selection": False, "subject_independent": False,
            "source_sha256": {name: sha(root/name) for name in ("train_basic_v2.py", "basic_v2_common.py", "basic_v2_runtime.py", "feature_contract.py")}}
    save_json(output/"training_plan.json", plan)
    save_json(output/"normalization.json", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in params.items() if k != "training_weights"})
    save_json(output/"labels.json", {"schema_version": 2, "labels": LABELS})
    save_json(output/"feature_schema.json", schema)
    candidates = output/"candidates"
    candidates.mkdir(exist_ok=True)
    started = time.perf_counter()
    print(f"Training={len(training['y'])}; validation={len(validation['y'])}; test sealed={len(views['test']['y'])}", flush=True)
    records, logistic = [], []
    for c in (.1, 1., 10.):
        scale = StandardScaler().fit(training["X"], sample_weight=training["sample_weight"])
        scale.mean_, scale.var_ = params["mean"].astype(np.float64), params["variance"].astype(np.float64)
        scale.scale_ = np.sqrt(scale.var_)
        model = LogisticRegression(C=c, max_iter=5000, solver="lbfgs", random_state=42)
        model.fit(scale.transform(training["X"]), training["y"], sample_weight=params["training_weights"])
        if not np.array_equal(model.classes_, CLASS_IDS):
            raise ValueError("Logistic class order mismatch")
        pipeline = Pipeline([("normalization", scale), ("classifier", model)])
        p = pipeline.predict_proba(validation["X"])
        score = metrics(validation, p)
        name = f"logistic_C{c:g}"
        joblib.dump(pipeline, candidates/(name+".joblib"))
        record = {"candidate": name, "family": "logistic_regression", "validation_macro_f1": score["weighted_macro_f1"], "C": c}
        save_json(candidates/(name+".json"), {**record, "validation_metrics": score})
        records.append(record)
        logistic.append((record, pipeline, p))
        print(f"{name}: validation weighted Macro-F1={score['weighted_macro_f1']:.4f}", flush=True)
    best_lr = max(logistic, key=lambda row: row[0]["validation_macro_f1"])
    joblib.dump(best_lr[1], output/"logistic_regression.joblib")
    tf = configure_tensorflow()
    val_weights = (validation["sample_weight"]*params["class_weights"][validation["y"]]*params["loss_weight_scale"]).astype(np.float32)

    def dataset(view, weights, seed=None):
        result = tf.data.Dataset.from_tensor_slices((view["X"], view["y"], weights))
        if seed is not None:
            result = result.shuffle(len(view["y"]), seed=seed, reshuffle_each_iteration=True)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        options.threading.max_intra_op_parallelism = 1
        options.experimental_deterministic = True
        return result.batch(128).with_options(options).prefetch(1)

    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if (epoch+1) % 20 == 0:
                print(f"  epoch {epoch+1}: val_loss={logs['val_loss']:.4f}", flush=True)

    mlps = {}
    for widths in ARCHITECTURES:
        for seed in SEEDS:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            name = f"mlp_{widths[0]}_{widths[1]}_seed{seed}"
            print(f"Training {name}", flush=True)
            inputs = tf.keras.Input(shape=(52,), dtype="float32", name="face_coefficients")
            hidden = tf.keras.layers.Normalization(axis=-1, mean=params["mean"].tolist(), variance=params["variance"].tolist(), name="training_normalization")(inputs)
            hidden = tf.keras.layers.Dense(widths[0], activation="relu")(hidden)
            hidden = tf.keras.layers.Dropout(.2, seed=seed+100)(hidden)
            hidden = tf.keras.layers.Dense(widths[1], activation="relu")(hidden)
            outputs = tf.keras.layers.Dense(8, activation="softmax", name="expression_probabilities")(hidden)
            model = tf.keras.Model(inputs, outputs, name=name)
            model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss=tf.keras.losses.SparseCategoricalCrossentropy())
            stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, min_delta=.0001, restore_best_weights=True)
            history = model.fit(dataset(training, params["training_weights"], seed), validation_data=dataset(validation, val_weights),
                                epochs=epochs, callbacks=[stopping, tf.keras.callbacks.TerminateOnNaN(), Progress()], verbose=0)
            p = np.asarray(model(validation["X"], training=False))
            score = metrics(validation, p)
            model.save(candidates/(name+".keras"))
            record = {"candidate": name, "family": "mlp", "widths": list(widths), "seed": seed,
                      "epochs": len(history.history["loss"]), "validation_macro_f1": score["weighted_macro_f1"], "parameters": model.count_params()}
            save_json(candidates/(name+".json"), {**record, "validation_metrics": score,
                                                "history": {k: [float(v) for v in values] for k, values in history.history.items()}})
            records.append(record)
            mlps[(widths, seed)] = record
            print(f"{name}: validation weighted Macro-F1={score['weighted_macro_f1']:.4f}; epochs={record['epochs']}", flush=True)
    comparisons = [{"widths": list(w), "mean_validation_macro_f1": float(np.mean([mlps[(w, s)]["validation_macro_f1"] for s in SEEDS]))} for w in ARCHITECTURES]
    widths = tuple(max(comparisons, key=lambda c: c["mean_validation_macro_f1"])["widths"])
    mlp_record = mlps[(widths, 42)]
    shutil.copyfile(candidates/(mlp_record["candidate"]+".keras"), output/"best_mlp.keras")
    mlp = tf.keras.models.load_model(output/"best_mlp.keras", compile=False)
    if mlp_record["validation_macro_f1"] > best_lr[0]["validation_macro_f1"]:
        selected, model = mlp_record, mlp
        probability = np.asarray(model(validation["X"], training=False))
    else:
        selected = best_lr[0]
        inputs = tf.keras.Input(shape=(52,), dtype="float32")
        hidden = tf.keras.layers.Normalization(mean=params["mean"].tolist(), variance=params["variance"].tolist())(inputs)
        dense = tf.keras.layers.Dense(8, activation="softmax")
        model = tf.keras.Model(inputs, dense(hidden))
        classifier = best_lr[1].named_steps["classifier"]
        dense.set_weights([classifier.coef_.T.astype(np.float32), classifier.intercept_.astype(np.float32)])
        probability = best_lr[2]
        np.testing.assert_allclose(np.asarray(model(validation["X"], training=False)), probability, atol=1e-5, rtol=1e-4)
    model.save(output/"basic_classifier.keras")
    reloaded = tf.keras.models.load_model(output/"basic_classifier.keras", compile=False)
    np.testing.assert_allclose(np.asarray(reloaded(validation["X"], training=False)), np.asarray(model(validation["X"], training=False)), atol=1e-6, rtol=0)
    confidence = threshold_on_validation(validation, probability)
    save_json(output/"confidence_threshold.json", confidence)
    selection = {"schema_version": 2, "candidate": selected["candidate"], "family": selected["family"], "labels": LABELS,
                 "validation_metrics": metrics(validation, probability), "architecture_comparison": comparisons,
                 "confidence_threshold": confidence["selected_threshold"], "test_used_for_selection": False,
                 "training_seconds": time.perf_counter()-started,
                 "artifacts": {name: sha(output/name) for name in ("basic_classifier.keras", "best_mlp.keras", "logistic_regression.joblib", "normalization.json", "labels.json", "feature_schema.json", "confidence_threshold.json", "training_plan.json")}}
    # This immutable selection is written before test predictions are made.
    save_json(output/"selection.json", selection)
    save_json(reports/"validation_comparison.json", records)
    test = views["test"]
    test_probability = best_lr[1].predict_proba(test["X"]) if selected["family"] == "logistic_regression" else np.asarray(reloaded(test["X"], training=False))
    test_metrics = metrics(test, test_probability)
    keep = test_probability.max(axis=1) >= confidence["selected_threshold"]
    report = {"candidate": selected["candidate"], "family": selected["family"], "selection_sha256": sha(output/"selection.json"),
              "feature_file_sha256": extraction["feature_file_sha256"], "test_metrics": test_metrics,
              "confidence_threshold": confidence["selected_threshold"], "raw_confidence_coverage": float(keep.mean()),
              "weighted_confidence_coverage": float(test["sample_weight"][keep].sum()/test["sample_weight"].sum()),
              "accepted_test_metrics": metrics({k: v[keep] for k, v in test.items()}, test_probability[keep]) if keep.any() else None,
              "test_semantics": prepared["split_semantics"], "subject_independent": False, "camera_validated": False,
              "limitations": ["Source expression labels are not expert reviewed.", "Subject IDs unavailable: content grouping does not establish new-person performance.",
                              "Low-resolution and augmented archive photos differ from live camera images.", "Crying has very few examples and remains a weakly supported class.",
                              "Eight basic expression classes only; forty rule-based acting profiles are not implemented by this training."],
              "split_counts": extraction["accepted_splits"], "source_counts": extraction["accepted_sources"],
              "training_seconds": selection["training_seconds"], "v1_frozen_artifacts_unchanged": True}
    assert_frozen(root, prepared["v1_artifact_sha256"])
    save_json(reports/"evaluation_report.json", report)
    export_runtime(root, output, selected, best_lr[1], reloaded, params, confidence, schema, validation, test)
    predictions = [{"sample_id": str(test["sample_id"][i]), "source_id": str(test["source_id"][i]),
                    "true_label": NAMES[int(test["y"][i])], "predicted_label": NAMES[int(test_probability[i].argmax())],
                    "confidence": float(test_probability[i].max()), "sample_weight": float(test["sample_weight"][i])} for i in range(len(test["y"]))]
    from prepare_dataset import write_csv
    write_csv(reports/"test_predictions.csv", predictions)
    write_summary(reports, report, extraction)
    plot_report(reports, test_metrics, candidates, mlp_record)
    print(json.dumps({"model": str(output/"basic_classifier.keras"), "candidate": selected["candidate"],
                      "test_macro_f1": test_metrics["weighted_macro_f1"], "test_accuracy": test_metrics["weighted_accuracy"]}), flush=True)


def export_runtime(root, output, selected, logistic, keras_model, params, confidence, schema, validation, test):
    if selected["family"] == "logistic_regression":
        normalizer, classifier = logistic.named_steps["normalization"], logistic.named_steps["classifier"]
        mean, scale = normalizer.mean_, normalizer.scale_
        layers = [{"kernel": classifier.coef_.T.tolist(), "bias": classifier.intercept_.tolist()}]
    else:
        mean, scale = params["mean"], np.sqrt(params["variance"])
        layers = []
        for layer in keras_model.layers:
            if layer.__class__.__name__ == "Dense":
                kernel, bias = layer.get_weights()
                layers.append({"kernel": kernel.tolist(), "bias": bias.tolist()})
    payload = {"schema_version": 2, "candidate": selected["candidate"], "family": selected["family"],
               "labels": list(NAMES), "feature_names": list(FEATURE_NAMES), "mean": mean.tolist(), "scale": scale.tolist(),
               "layers": layers, "confidence_threshold": confidence["selected_threshold"], "landmarker_sha256": schema["model_sha256"],
               "frozen_source_sha256": {(output/name).relative_to(root).as_posix(): sha(output/name)
                                        for name in ("selection.json", "basic_classifier.keras", "normalization.json", "labels.json")}}
    portable = BasicV2Classifier(payload)
    raw = np.concatenate([validation["X"], test["X"]])
    expected = logistic.predict_proba(raw) if selected["family"] == "logistic_regression" else np.asarray(keras_model(raw, training=False))
    actual = portable.predict_proba(raw)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    if not np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1)):
        raise AssertionError("Portable export changed class predictions")
    save_json(output/"runtime.json", payload)
    loaded = BasicV2Classifier.load(output/"runtime.json", root)
    np.testing.assert_array_equal(actual, loaded.predict_proba(raw))
    save_json(output/"runtime_verification.json", {"verified_samples": len(raw), "max_probability_error": float(np.abs(actual-expected).max()),
                                                "all_class_predictions_identical": True, "source_model": selected["candidate"]})


def write_summary(reports, report, extraction):
    m = report["test_metrics"]
    lines = ["SEKİZ SINIFLI TEMEL MİMİK MODELİ V2", "",
             f"Yüz kontrolünü geçen toplam kayıt: {extraction['accepted_samples']}",
             f"Eğitim: {sum(report['split_counts']['train'].values())}", f"Doğrulama: {sum(report['split_counts']['validation'].values())}",
             f"Test: {sum(report['split_counts']['test'].values())}", f"Seçilen model: {report['candidate']}",
             f"Test Macro-F1 (aile ağırlıklı): {m['weighted_macro_f1']:.4f}",
             f"Test doğruluk (aile ağırlıklı): {m['weighted_accuracy']:.4f}", f"Test doğruluk (ham kayıt): {m['raw_accuracy']:.4f}", "",
             "Sınıf | Test örneği | Kesinlik | Duyarlılık | F1"]
    for label, item in m["per_class"].items():
        lines.append(f"{label} | {item['raw_support']} | {item['precision']:.3f} | {item['recall']:.3f} | {item['f1']:.3f}")
    lines += ["", "Bu sonuç kişi bağımsız kamera başarısı değildir. Ayrım içerik ve kaynak çoğaltma ailelerine göredir.",
              "Kaynak etiketleri uzman denetiminden geçmedi. Küçük/gerilmiş/döndürülmüş görseller kamera alanından farklıdır.",
              "Ağlama sınıfı az örneklidir; bu sınıfın sonucu ve yanlış pozitifleri ayrıca değerlendirilmelidir.",
              "Eski dört sınıflı model ve test raporu korundu. Yeni sekiz sınıflı ölçümler eski dört sınıflı puanla doğrudan kıyaslanamaz.",
              "Kırk ayrıntılı oyunculuk profili ayrı kural motorunun konusudur; bu eğitim sekiz kaba sınıfı kapsar."]
    (reports/"egitim_sonucu.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


def plot_report(reports, metrics_result, candidates, best_mlp):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(reports/"matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    cm = np.asarray(metrics_result["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(8), NAMES, rotation=40, ha="right")
    ax.set_yticks(range(8), NAMES)
    ax.set(xlabel="Predicted", ylabel="Source label", title="Basic v2: content-family holdout")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(reports/"confusion_matrix.png", dpi=160)
    plt.close(fig)
    history = json.loads((candidates/(best_mlp["candidate"]+".json")).read_text(encoding="utf-8"))["history"]
    fig, ax = plt.subplots()
    ax.plot(history["loss"], label="training")
    ax.plot(history["val_loss"], label="validation")
    ax.set(xlabel="Epoch", ylabel="Weighted cross entropy", title=best_mlp["candidate"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports/"training_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/basic_v2"))
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    train(Path(__file__).resolve().parent, args.output, args.epochs)
