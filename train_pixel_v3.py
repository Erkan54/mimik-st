"""ImageNet transfer learning on pixels; validation selects models before test."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCH_HOME", str(__import__('pathlib').Path(__file__).resolve().parent/"models/pretrained_cache"))

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

from basic_v2_common import LABELS, NAMES, read_csv, save_json, sha, assert_frozen
from pixel_models import ExpressionCNN, InferenceEnsemble


class PixelDataset(Dataset):
    def __init__(self, path, indices, rows):
        self.path, self.indices = str(path), list(indices)
        self.labels = np.asarray([int(rows[i]["class_id"]) for i in indices], np.int64)
        self.weights = np.asarray([float(rows[i]["sample_weight"]) for i in indices], np.float32)
        self.images = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")
        return torch.from_numpy(self.images[self.indices[index]].copy()), int(self.labels[index]), float(self.weights[index])


def summarize(y, p, weights):
    predicted = np.asarray(p).argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=np.arange(8), sample_weight=weights, zero_division=0)
    return {"samples": len(y), "weighted_macro_f1": float(f1.mean()), "weighted_accuracy": float(accuracy_score(y, predicted, sample_weight=weights)),
            "raw_accuracy": float(accuracy_score(y, predicted)), "raw_macro_f1": float(f1_score(y, predicted, labels=np.arange(8), average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, predicted, labels=np.arange(8)).tolist(),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                  "raw_support": int((y == i).sum()), "weighted_support": float(support[i])} for i, name in enumerate(NAMES)}}


@torch.inference_mode()
def logits_for(model, loader, device):
    model.eval()
    values = []
    for image, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            values.append(model(image.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(values)


def probability(logits, temperature=1.):
    values = logits.astype(np.float64)/temperature
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values/values.sum(axis=1, keepdims=True)


def comparison_indices(root, rows, split):
    reference = np.load(root/"data/basic_v2/features/features.npz", allow_pickle=False)
    mask = reference["development_split"] == split
    by_id = {r["sample_id"]: i for i, r in enumerate(rows)}
    by_pixel = {r["pixel_sha256"]: i for i, r in enumerate(rows)}
    aliases = {r["sample_id"]: r["representative_id"] for r in read_csv(root/"data/pixel_v3/processed/duplicate_aliases.csv")}
    old_rows = {r["sample_id"]: r for r in read_csv(root/"data/basic_v2/features/accepted_samples.csv")}
    found, labels, weights, ids = [], [], [], []
    for identifier, label, weight in zip(reference["sample_id"][mask], reference["y"][mask], reference["sample_weight"][mask]):
        key = str(identifier)
        visited = set()
        while key in aliases and key not in visited:
            visited.add(key)
            key = aliases[key]
        index = by_id.get(key)
        if index is None and old_rows[str(identifier)]["source_id"] == "fer_folder":
            with Image.open(root/old_rows[str(identifier)]["image_path"]) as raw:
                image = ImageOps.fit(raw.convert("RGB"), (128, 128), method=Image.Resampling.LANCZOS).convert("L")
                pixel = hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
            index = by_pixel.get(pixel)
        if index is not None and rows[index]["development_split"] != "train" and int(rows[index]["class_id"]) == int(label):
            # A validation record promoted to test by the official source holdout
            # must not be used for model selection.
            if split == "validation" and rows[index]["development_split"] != "validation":
                continue
            found.append(index)
            labels.append(int(label))
            weights.append(float(weight))
            ids.append(str(identifier))
    return found, np.asarray(labels, np.int64), np.asarray(weights, np.float32), ids


def train(root, epochs, batch):
    base, output, reports = root/"data/pixel_v3", root/"models/pixel_v3", root/"reports/pixel_v3"
    output.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    if (output/"selection.json").exists():
        raise ValueError("Pixel selection already frozen; start a new experiment directory")
    prepared = json.loads((base/"reports/pixel_preparation.json").read_text(encoding="utf-8"))
    if sha(base/"processed/manifest.csv") != prepared["manifest_sha256"] or sha(base/"processed/images.npy") != prepared["images_sha256"]:
        raise ValueError("Pixel training data provenance changed")
    assert_frozen(root, prepared["v1_artifact_sha256"])
    rows = read_csv(base/"processed/manifest.csv")
    splits = {s: [i for i, r in enumerate(rows) if r["development_split"] == s] for s in ("train", "validation", "test")}
    for name, indexes in splits.items():
        if {int(rows[i]["class_id"]) for i in indexes} != set(range(8)):
            raise ValueError(f"Missing classes in {name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU training was requested; CUDA is unavailable")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(42)
    np.random.seed(42)
    train_data = PixelDataset(base/"processed/images.npy", splits["train"], rows)
    val_data = PixelDataset(base/"processed/images.npy", splits["validation"], rows)
    mass = np.bincount(train_data.labels, weights=train_data.weights, minlength=8)
    class_weight = np.clip(np.sqrt(mass.sum()/(8*np.maximum(mass, 1))), .4, 8).astype(np.float32)
    weights = torch.tensor(class_weight, device=device)
    sampler = WeightedRandomSampler(torch.from_numpy(train_data.weights*class_weight[train_data.labels]), len(train_data), replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_data, batch_size=batch, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=batch*2, shuffle=False, num_workers=0, pin_memory=True)
    common_indexes, common_y, common_w, common_ids = comparison_indices(root, rows, "validation")
    common_loader = DataLoader(PixelDataset(base/"processed/images.npy", common_indexes, rows), batch_size=batch*2, shuffle=False, num_workers=0)
    plan = {"architectures": ["resnet18", "mobilenet_v3_small"], "pretraining": "official torchvision ImageNet weights", "seed": 42,
            "epochs": epochs, "patience": 6, "batch_size": batch, "input": "uint8 [N,1,128,128]; internally resized 112, repeated RGB, ImageNet normalization",
            "augmentation": "training-only flip, +/-10 degree affine, scale/translation and brightness", "class_weighting": "sqrt inverse mass capped 8; same factors in weighted sampler and CE loss",
            "label_smoothing": .03, "ensemble_weights": [0., .25, .5, .75, 1.], "temperature_candidates": [.75, 1., 1.25, 1.5, 2.],
            "selection": "0.7 full validation weighted Macro-F1 + 0.3 common eligible camera-like validation Macro-F1; no test selection",
            "feature_manifest_sha256": prepared["manifest_sha256"], "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "common_validation_samples": len(common_indexes), "test_used_for_selection": False,
            "source_sha256": {n: sha(root/n) for n in ("train_pixel_v3.py", "pixel_models.py", "prepare_pixel_v3.py")}}
    save_json(output/"training_plan.json", plan)
    models, val_logits, common_logits, histories = {}, {}, {}, {}
    for architecture in plan["architectures"]:
        torch.manual_seed(42)
        model = ExpressionCNN(architecture, pretrained=True).to(device)
        head = [p for n, p in model.named_parameters() if (".fc." in n or ".classifier." in n)]
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 8e-4}], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda")
        best_score, stale, history = -1., 0, []
        checkpoint = output/(architecture+".pt")
        for epoch in range(epochs):
            started = time.perf_counter()
            model.train()
            for parameter in body:
                parameter.requires_grad_(epoch >= 1)
            if epoch == 0:
                for module in model.modules():
                    if isinstance(module, torch.nn.BatchNorm2d):
                        module.eval()
            running = total = 0.
            for image, label, sample_weight in train_loader:
                image, label, sample_weight = image.to(device, non_blocking=True), label.to(device), sample_weight.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(image)
                    loss = (F.cross_entropy(logits, label, weight=weights, label_smoothing=.03, reduction="none")*sample_weight).sum()/sample_weight.sum().clamp_min(1e-6)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.detach())*len(label)
                total += len(label)
            scheduler.step()
            logits = logits_for(model, val_loader, device)
            common = logits_for(model, common_loader, device)
            full_score = summarize(val_data.labels, probability(logits), val_data.weights)
            common_score = summarize(common_y, probability(common), common_w)
            score = .7*full_score["weighted_macro_f1"]+.3*common_score["weighted_macro_f1"]
            record = {"epoch": epoch+1, "train_loss": running/total, "validation_macro_f1": full_score["weighted_macro_f1"],
                      "common_validation_macro_f1": common_score["weighted_macro_f1"], "selection_score": score,
                      "seconds": time.perf_counter()-started}
            history.append(record)
            print(f"{architecture} epoch {epoch+1}/{epochs}: loss={running/total:.4f} valF1={record['validation_macro_f1']:.4f} commonF1={record['common_validation_macro_f1']:.4f} time={record['seconds']:.1f}s", flush=True)
            if score > best_score+1e-4:
                best_score, stale = score, 0
                torch.save({"architecture": architecture, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch+1,
                            "selection_score": score, "labels": LABELS}, checkpoint)
            else:
                stale += 1
            save_json(reports/(architecture+"_history.json"), history)
            if stale >= 6:
                break
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        model.eval()
        models[architecture] = model
        val_logits[architecture] = logits_for(model, val_loader, device)
        common_logits[architecture] = logits_for(model, common_loader, device)
        histories[architecture] = history
    architectures = plan["architectures"]
    temperatures = {}
    for arch in architectures:
        y, w = val_data.labels, val_data.weights
        temperatures[arch] = min(plan["temperature_candidates"], key=lambda t: float(np.average(-np.log(np.clip(probability(val_logits[arch], t)[np.arange(len(y)), y], 1e-9, 1)), weights=w)))
    trials = []
    for weight in plan["ensemble_weights"]:
        p = weight*probability(val_logits[architectures[0]], temperatures[architectures[0]])+(1-weight)*probability(val_logits[architectures[1]], temperatures[architectures[1]])
        cp = weight*probability(common_logits[architectures[0]], temperatures[architectures[0]])+(1-weight)*probability(common_logits[architectures[1]], temperatures[architectures[1]])
        full, common = summarize(val_data.labels, p, val_data.weights), summarize(common_y, cp, common_w)
        trials.append({"resnet18_weight": weight, "selection_score": .7*full["weighted_macro_f1"]+.3*common["weighted_macro_f1"],
                       "validation_metrics": full, "common_validation_metrics": common})
    selected = max(trials, key=lambda t: (t["selection_score"], t["validation_metrics"]["weighted_accuracy"]))
    selection = {"schema_version": 3, "labels": LABELS, "selected": selected, "temperatures": temperatures,
                 "test_used_for_selection": False, "plan_sha256": sha(output/"training_plan.json"),
                 "checkpoints": {a: sha(output/(a+".pt")) for a in architectures}}
    save_json(output/"selection.json", selection)
    save_json(reports/"validation_comparison.json", trials)
    # No model or ensemble choice changes after this frozen selection.
    test_data = PixelDataset(base/"processed/images.npy", splits["test"], rows)
    test_loader = DataLoader(test_data, batch_size=batch*2, shuffle=False, num_workers=0)
    w = selected["resnet18_weight"]
    tp = w*probability(logits_for(models[architectures[0]], test_loader, device), temperatures[architectures[0]])+(1-w)*probability(logits_for(models[architectures[1]], test_loader, device), temperatures[architectures[1]])
    ci, cy, cw, ids = comparison_indices(root, rows, "test")
    cl = DataLoader(PixelDataset(base/"processed/images.npy", ci, rows), batch_size=batch*2, shuffle=False, num_workers=0)
    cp = w*probability(logits_for(models[architectures[0]], cl, device), temperatures[architectures[0]])+(1-w)*probability(logits_for(models[architectures[1]], cl, device), temperatures[architectures[1]])
    old_predictions = {r["sample_id"]: r for r in read_csv(root/"reports/basic_v2_extended/test_predictions.csv")}
    previous = np.asarray([LABELS[old_predictions[i]["predicted_label"]] for i in ids])
    old_comparison = {"samples": len(cy), "weighted_accuracy": float(accuracy_score(cy, previous, sample_weight=cw)),
                      "weighted_macro_f1": float(f1_score(cy, previous, labels=np.arange(8), average="macro", sample_weight=cw, zero_division=0))}
    result = {"test_metrics": summarize(test_data.labels, tp, test_data.weights), "common_test": {"pixel": summarize(cy, cp, cw), "geometry_v2": old_comparison},
              "selection_sha256": sha(output/"selection.json"), "dataset_splits": prepared["splits"], "dataset_samples": prepared["samples"],
              "subject_independent": False, "camera_validated": False,
              "limitations": ["Source labels are not expert-verified. Photo grouping is approximate; unseen-person performance is not established.",
                              "Crying remains supported by very few examples; 40 detailed profiles are heuristic acting exercises, not CNN output classes."]}
    save_json(reports/"evaluation_report.json", result)
    ensemble = InferenceEnsemble(models[architectures[0]], models[architectures[1]], w, temperatures[architectures[0]], temperatures[architectures[1]]).eval().to("cpu")
    example = torch.from_numpy(np.load(base/"processed/images.npy", mmap_mode="r")[:4].copy())
    with torch.inference_mode():
        traced = torch.jit.trace(ensemble, example)
        traced.save(str(output/"expression_pixels.ts"))
        restored = torch.jit.load(str(output/"expression_pixels.ts"))
        np.testing.assert_allclose(restored(example).numpy(), ensemble(example).numpy(), atol=1e-5, rtol=1e-4)
    save_json(output/"runtime.json", {"schema_version": 3, "labels": list(NAMES), "input_shape": [1, 128, 128], "dtype": "uint8",
              "model_path": "models/pixel_v3/expression_pixels.ts", "model_sha256": sha(output/"expression_pixels.ts"),
              "selection_sha256": sha(output/"selection.json"), "class_count": 8, "preprocessing_embedded": True,
              "validation_score": selected["selection_score"], "common_validation_macro_f1": selected["common_validation_metrics"]["weighted_macro_f1"],
              "model_label": "Görüntü modeli · CNN"})
    assert_frozen(root, prepared["v1_artifact_sha256"])
    save_json(reports/"runtime_verification.json", {"torchscript_reload_passed": True, "test_selection_unchanged": sha(output/"selection.json") == result["selection_sha256"], "v1_unchanged": True})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--wait-for-data", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.wait_for_data:
        deadline = time.monotonic()+1200
        while not (root/"data/pixel_v3/reports/pixel_preparation.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Pixel preparation did not finish")
            time.sleep(2.)
    train(root, args.epochs, args.batch)
