"""Choose external expression integrations on validation, then evaluate once."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from basic_v2_common import LABELS, NAMES, read_csv, save_json, sha
from github_expression_runtime import GithubExpressionModel, keep_local_crying
from train_pixel_v3 import summarize, comparison_indices

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT/"reports/github_integrations"
MODELS = ("emotieff_b0", "emotieff_b2", "deepface")


def measure(rows, indices, output, local_model, external_models, batch=64):
    images = np.load(ROOT/"data/pixel_v3/processed/images.npy", mmap_mode="r")
    predictions = {"local_v3": []} | {name: [] for name in external_models}
    for offset in range(0, len(indices), batch):
        values = np.asarray(images[indices[offset:offset+batch]]).copy()
        with torch.inference_mode():
            local = local_model(torch.from_numpy(values).to("cuda")).float().cpu().numpy()
        predictions["local_v3"].append(local)
        for name, model in external_models.items():
            predictions[name].append(keep_local_crying(model.predict(values), local))
        if offset % (batch*25) == 0:
            print(f"{output}: {offset}/{len(indices)}", flush=True)
    arrays = {name: np.concatenate(values) for name, values in predictions.items()}
    arrays.update(indices=np.asarray(indices), labels=np.asarray([int(rows[i]["class_id"]) for i in indices]),
                  weights=np.asarray([float(rows[i]["sample_weight"]) for i in indices]),
                  sample_ids=np.asarray([rows[i]["sample_id"] for i in indices]))
    np.savez_compressed(REPORTS/(output+"_predictions.npz"), **arrays)
    return arrays


def main():
    REPORTS.mkdir(exist_ok=True, parents=True)
    selected_path = ROOT/"models/github/selection.json"
    if selected_path.exists():
        raise ValueError("GitHub integration selection is frozen; use a separate experiment")
    rows = read_csv(ROOT/"data/pixel_v3/processed/manifest.csv")
    registry_path = ROOT/"models/github/registry.json"
    plan = {"candidates": list(MODELS), "local_weights": [0.,.25,.5,.75,1.],
            "selection": ".7 full validation weighted Macro-F1 + .3 common validation weighted Macro-F1; tie favors local model",
            "external_preprocessing": "The same saved grayscale 128x128 crops, resized/normalized to each upstream input contract",
            "class_contract": "Seven shared labels; contempt discarded and renormalized; crying probability always comes from the local CNN",
            "upstream_training_overlap_unknown": True, "test_used_for_selection": False,
            "registry_sha256": sha(registry_path), "local_export_sha256": sha(ROOT/"models/pixel_v3/expression_pixels.ts"),
            "manifest_sha256": sha(ROOT/"data/pixel_v3/processed/manifest.csv"),
            "code_sha256": {p: sha(ROOT/p) for p in ("benchmark_github_models.py", "github_expression_runtime.py")}}
    save_json(ROOT/"models/github/benchmark_plan.json", plan)
    torch.set_num_threads(2)
    local_model = torch.jit.load(str(ROOT/"models/pixel_v3/expression_pixels.ts"), map_location="cuda").eval()
    external = {name: GithubExpressionModel(name) for name in MODELS}
    val_indices = [i for i,r in enumerate(rows) if r["development_split"] == "validation"]
    validation = measure(rows, val_indices, "validation", local_model, external)
    common_indices, common_y, common_weights, common_ids = comparison_indices(ROOT, rows, "validation")
    position = {index: offset for offset,index in enumerate(val_indices)}
    common_positions = np.asarray([position[i] for i in common_indices])
    trials, summary = [], {}
    for name in ("local_v3",)+MODELS:
        summary[name] = {"validation": summarize(validation["labels"], validation[name], validation["weights"]),
                         "common_validation": summarize(common_y, validation[name][common_positions], common_weights),
                         "provider": "CUDA" if name == "local_v3" else external[name].provider}
        if name == "local_v3":
            continue
        for local_weight in plan["local_weights"]:
            probabilities = local_weight*validation["local_v3"]+(1-local_weight)*validation[name]
            full = summarize(validation["labels"], probabilities, validation["weights"])
            common = summarize(common_y, probabilities[common_positions], common_weights)
            trials.append({"external_model": name, "local_weight": local_weight,
                           "selection_score": .7*full["weighted_macro_f1"]+.3*common["weighted_macro_f1"],
                           "validation": full, "common_validation": common})
    selected = max(trials, key=lambda r: (r["selection_score"], r["local_weight"]))
    save_json(selected_path, {"selected": selected, "test_used_for_selection": False,
                             "benchmark_plan_sha256": sha(ROOT/"models/github/benchmark_plan.json")})
    frozen = sha(selected_path)
    save_json(REPORTS/"validation_comparison.json", {"models": summary, "blend_trials": trials})
    print(json.dumps({"selected": {k:v for k,v in selected.items() if k not in ("validation","common_validation")}}), flush=True)
    test_indices = [i for i,r in enumerate(rows) if r["development_split"] == "test"]
    # No choice changes after seeing test metrics. Save all fixed candidates
    # for transparent comparisons; the frozen winner alone drives deployment.
    testing = measure(rows, test_indices, "test", local_model, external)
    metrics = {name: summarize(testing["labels"], testing[name], testing["weights"]) for name in ("local_v3",)+MODELS}
    name, weight = selected["external_model"], selected["local_weight"]
    final = weight*testing["local_v3"]+(1-weight)*testing[name]
    metrics["selected_blend"] = summarize(testing["labels"], final, testing["weights"])
    ci, cy, cw, _ = comparison_indices(ROOT, rows, "test")
    position = {index: offset for offset,index in enumerate(test_indices)}
    cp = np.asarray([position[i] for i in ci])
    common = {"local_v3": summarize(cy, testing["local_v3"][cp], cw), "selected_blend": summarize(cy, final[cp], cw)}
    assert sha(selected_path) == frozen
    report = {"models": metrics, "common_test": common, "selection_sha256": frozen,
              "test_used_for_selection": False, "camera_accuracy_validated": False, "upstream_training_overlap_unknown": True,
              "limitations": ["External models may have seen some web/FER source images before this experiment; these scores are not evidence of fully independent generalization.",
                              "No external model has a crying class. Its probability remains the original local model output.",
                              "The 40 detailed acting profiles are still heuristic movement exercises."]}
    save_json(REPORTS/"evaluation_report.json", report)
    runtime = {"schema_version": 1, "external_model": name, "local_weight": weight,
               "labels": list(NAMES), "class_count": 8, "selection_sha256": frozen,
               "registry_sha256": sha(registry_path), "local_export_sha256": plan["local_export_sha256"],
               "validation_score": selected["selection_score"], "model_label": "GitHub ifade modeli + yerel ağlama başlığı",
               "input_color": "replicated_grayscale", "research_provenance_review": "reports/github_integrations/research_inventory.json"}
    save_json(ROOT/"models/github/runtime.json", runtime)
    print(json.dumps({"local_test_f1":metrics["local_v3"]["weighted_macro_f1"], "selected_test_f1":metrics["selected_blend"]["weighted_macro_f1"],
                      "local_test_accuracy":metrics["local_v3"]["weighted_accuracy"],"selected_test_accuracy":metrics["selected_blend"]["weighted_accuracy"]}),flush=True)


if __name__ == "__main__":
    main()
