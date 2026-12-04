"""Compare logistic regression and small Keras MLPs using train/validation only.

Run in .venv-training. The test partition is evaluated by evaluate_model.py only
after selection.json and the selected model's hashes have been frozen.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_utils import (CLASS_IDS, LABELS, classification_metrics, choose_confidence_threshold,
                         configure_tensorflow, export_logistic_keras, file_sha256,
                         json_sha256, keras_normalization, load_bundle, save_csv,
                         save_json, training_parameters, validation_loss_weights)

LOGISTIC_C = (0.1, 1.0, 10.0)
ARCHITECTURES = ((32, 16), (64, 32))
SEEDS = (42, 43, 44)
FINAL_SEED = 42
MAX_EPOCHS = 80
BATCH_SIZE = 32


def dataset(tf, view, weights, seed=None):
    data = tf.data.Dataset.from_tensor_slices((view["X"], view["y"], weights))
    if seed is not None:
        data = data.shuffle(len(view["X"]), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True
    return data.batch(BATCH_SIZE).with_options(options).prefetch(1)


def build_mlp(tf, widths, parameters, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(52,), dtype="float32", name="face_coefficients")
    hidden = keras_normalization(tf, parameters)(inputs)
    hidden = tf.keras.layers.Dense(widths[0], activation="relu", name="hidden_1")(hidden)
    hidden = tf.keras.layers.Dropout(0.20, seed=seed+100, name="training_dropout")(hidden)
    hidden = tf.keras.layers.Dense(widths[1], activation="relu", name="hidden_2")(hidden)
    outputs = tf.keras.layers.Dense(4, activation="softmax", name="expression_probabilities")(hidden)
    model = tf.keras.Model(inputs, outputs, name=f"mimik_mlp_{widths[0]}_{widths[1]}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="weighted_accuracy")])
    return model


def train(root, features, output):
    root, output = root.resolve(), (root/output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output/"selection.json"
    if selection_path.exists():
        raise ValueError("This run already has a frozen selection. Use a new --output directory for a new experiment.")
    bundle = load_bundle(root/features, root)
    train_view, validation = bundle.split("train"), bundle.split("validation")
    parameters = training_parameters(train_view)
    validation_weights = validation_loss_weights(validation, parameters)
    tf = configure_tensorflow()
    versions = {package: importlib.metadata.version(package) for package in ("tensorflow", "keras", "numpy", "scikit-learn")}
    plan = {
        "feature_file_sha256": bundle.file_sha256,
        "feature_configuration_sha256": bundle.schema["configuration_sha256"],
        "logistic_C": list(LOGISTIC_C), "mlp_architectures": [list(a) for a in ARCHITECTURES],
        "seeds": list(SEEDS), "predeclared_final_seed": FINAL_SEED,
        "max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE,
        "early_stopping": {"monitor": "val_loss", "patience": 10, "min_delta": 0.0001, "restore_best_weights": True},
        "learning_rate": 0.001, "dropout": 0.20,
        "selection_rule": "Architecture: mean sequence-weighted validation Macro-F1 across three seeds. Final MLP: predeclared seed 42. Primary: best validation Macro-F1 between that MLP and best logistic C; ties favor logistic.",
        "normalization_scope": "training only, sequence-weighted statistics, variance floor 1e-6, embedded in Keras",
        "loss_weighting": "sequence weight * training-derived inverse class mass; rescaled to mean 1 on training",
        "test_partition_used_for_selection": False, "runtime_versions": versions,
        "training_source_sha256": file_sha256(Path(__file__)),
        "utility_source_sha256": file_sha256(root/"model_utils.py"),
    }
    save_json(output/"training_plan.json", plan)
    save_json(output/"normalization.json", {key: value.tolist() if isinstance(value, np.ndarray) else value
                                           for key, value in parameters.items() if key != "training_weights"})
    candidates = output/"candidates"
    candidates.mkdir(exist_ok=True)
    records = []
    best_logistic = None
    started = time.perf_counter()
    print(f"Train={len(train_view['X'])}; validation={len(validation['X'])}; test held out.", flush=True)
    for c in LOGISTIC_C:
        normalizer = StandardScaler().fit(train_view["X"], sample_weight=train_view["sample_weight"])
        normalizer.mean_ = parameters["mean"].astype(np.float64)
        normalizer.var_ = parameters["variance"].astype(np.float64)
        normalizer.scale_ = np.sqrt(normalizer.var_)
        classifier = LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=FINAL_SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(normalizer.transform(train_view["X"]), train_view["y"], sample_weight=parameters["training_weights"])
        if classifier.classes_.tolist() != CLASS_IDS.tolist():
            raise ValueError("Logistic regression lost a class")
        pipeline = Pipeline([("normalization", normalizer), ("classifier", classifier)])
        probability = pipeline.predict_proba(validation["X"])
        metrics = classification_metrics(validation["y"], probability, validation["sample_weight"])
        identifier = f"logistic_C{c:g}"
        model_path = candidates/f"{identifier}.joblib"
        joblib.dump(pipeline, model_path)
        record = {"candidate": identifier, "family": "logistic_regression", "C": c,
                  "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"],
                  "validation_crying_precision": metrics["per_class"]["crying_face"]["precision"],
                  "model_path": model_path.relative_to(root).as_posix(), "model_sha256": file_sha256(model_path)}
        records.append(record)
        save_json(candidates/f"{identifier}.json", {**record, "validation_metrics": metrics})
        if best_logistic is None or record["validation_macro_f1"] > best_logistic["record"]["validation_macro_f1"]:
            best_logistic = {"record": record, "model": pipeline, "probabilities": probability}
        print(f"{identifier}: validation Macro-F1={metrics['macro_f1']:.3f}", flush=True)
    joblib.dump(best_logistic["model"], output/"logistic_regression.joblib")

    class Progress(tf.keras.callbacks.Callback):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def on_epoch_end(self, epoch, logs=None):
            if (epoch+1) % 20 == 0:
                print(f"{self.name}: epoch {epoch+1}, val_loss={logs['val_loss']:.4f}", flush=True)

    mlp_results = {}
    for widths in ARCHITECTURES:
        for seed in SEEDS:
            identifier = f"mlp_{widths[0]}_{widths[1]}_seed{seed}"
            print(f"Training {identifier}...", flush=True)
            model = build_mlp(tf, widths, parameters, seed)
            stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, min_delta=0.0001, restore_best_weights=True)
            history = model.fit(dataset(tf, train_view, parameters["training_weights"], seed),
                                validation_data=dataset(tf, validation, validation_weights),
                                epochs=MAX_EPOCHS, callbacks=[stopping, tf.keras.callbacks.TerminateOnNaN(), Progress(identifier)], verbose=0)
            probability = np.asarray(model(validation["X"], training=False))
            metrics = classification_metrics(validation["y"], probability, validation["sample_weight"])
            model_path = candidates/f"{identifier}.keras"
            model.save(model_path)
            record = {"candidate": identifier, "family": "mlp", "widths": list(widths), "seed": seed,
                      "epochs": len(history.history["loss"]), "best_epoch": int(stopping.best_epoch)+1,
                      "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"],
                      "validation_crying_precision": metrics["per_class"]["crying_face"]["precision"],
                      "parameter_count": model.count_params(),
                      "model_path": model_path.relative_to(root).as_posix(), "model_sha256": file_sha256(model_path)}
            records.append(record)
            mlp_results[(widths, seed)] = record
            save_json(candidates/f"{identifier}.json", {**record, "validation_metrics": metrics,
                                                       "history": {key: [float(v) for v in values] for key, values in history.history.items()}})
            print(f"{identifier}: validation Macro-F1={metrics['macro_f1']:.3f}; epochs={record['epochs']}", flush=True)
    architecture_scores = [{"widths": list(widths),
                            "mean_validation_macro_f1": float(np.mean([mlp_results[(widths, seed)]["validation_macro_f1"] for seed in SEEDS])),
                            "std_validation_macro_f1": float(np.std([mlp_results[(widths, seed)]["validation_macro_f1"] for seed in SEEDS]))}
                           for widths in ARCHITECTURES]
    best_architecture = max(architecture_scores, key=lambda r: r["mean_validation_macro_f1"])
    best_mlp_record = mlp_results[(tuple(best_architecture["widths"]), FINAL_SEED)]
    shutil.copyfile(root/best_mlp_record["model_path"], output/"best_mlp.keras")
    best_mlp = tf.keras.models.load_model(output/"best_mlp.keras", compile=False)
    mlp_probabilities = np.asarray(best_mlp(validation["X"], training=False))
    best_lr_record = best_logistic["record"]
    if best_mlp_record["validation_macro_f1"] > best_lr_record["validation_macro_f1"]:
        primary_family, primary_record = "mlp", best_mlp_record
        primary_model, primary_probability = best_mlp, mlp_probabilities
    else:
        primary_family, primary_record = "logistic_regression", best_lr_record
        primary_model = export_logistic_keras(tf, best_logistic["model"], parameters)
        primary_probability = np.asarray(primary_model(validation["X"], training=False))
        error = float(np.abs(primary_probability-best_logistic["probabilities"]).max())
        if error > 0.0001:
            raise ValueError(f"Logistic Keras conversion differs from sklearn: {error}")
    model_path = output/"mimik_classifier.keras"
    primary_model.save(model_path)
    reloaded = tf.keras.models.load_model(model_path, compile=False)
    np.testing.assert_allclose(reloaded(validation["X"], training=False), primary_probability, rtol=0, atol=1e-6)
    threshold = choose_confidence_threshold(validation, primary_probability)
    shutil.copyfile(bundle.directory/"feature_schema.json", output/"feature_schema.json")
    shutil.copyfile(bundle.directory/"labels.json", output/"labels.json")
    save_json(output/"confidence_threshold.json", threshold)
    save_csv(output/"validation_comparison.csv", records,
             ("candidate", "family", "C", "widths", "seed", "epochs", "best_epoch", "validation_macro_f1", "validation_accuracy", "validation_crying_precision", "parameter_count", "model_path", "model_sha256"))
    # Freeze selection before any test prediction is made.
    if file_sha256(bundle.directory/"features.npz") != bundle.file_sha256:
        raise ValueError("Feature bundle changed during training")
    selection = {
        "schema_version": 1, "plan_sha256": file_sha256(output/"training_plan.json"),
        "feature_file_sha256": bundle.file_sha256, "feature_configuration_sha256": bundle.schema["configuration_sha256"],
        "primary_family": primary_family, "primary_candidate": primary_record["candidate"],
        "primary_validation_metrics": classification_metrics(validation["y"], primary_probability, validation["sample_weight"]),
        "best_logistic_candidate": best_lr_record["candidate"], "best_mlp_candidate": best_mlp_record["candidate"],
        "architecture_comparison": architecture_scores, "selection_rule": plan["selection_rule"],
        "confidence_threshold": threshold["selected_threshold"], "confidence_selection": threshold,
        "test_used_for_selection": False, "training_runtime_seconds": time.perf_counter()-started,
        "artifacts": {name: {"path": (output/name).relative_to(root).as_posix(), "sha256": file_sha256(output/name)}
                      for name in ("mimik_classifier.keras", "best_mlp.keras", "logistic_regression.joblib", "feature_schema.json", "labels.json", "confidence_threshold.json", "normalization.json")},
        "normalization_embedded": True, "classifier_output_semantics": "visible expression class, not emotion or exercise quality",
        "ready_for_mobile": False, "camera_validated": False, "runtime_versions": versions,
    }
    save_json(selection_path, selection)
    print(json.dumps({"primary_family": primary_family, "primary_candidate": primary_record["candidate"],
                      "validation_macro_f1": selection["primary_validation_metrics"]["macro_f1"],
                      "confidence_threshold": threshold["selected_threshold"], "test_evaluated": False,
                      "model": str(model_path)}, ensure_ascii=True), flush=True)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--features", type=Path, default=Path("data/features"))
    parser.add_argument("--output", type=Path, default=Path("models/initial_classifier"))
    args = parser.parse_args()
    train(args.root, args.features, args.output)


if __name__ == "__main__":
    main()
