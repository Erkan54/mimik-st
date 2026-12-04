"""Use FER+ votes and Cleanlab without changing frozen training/test artifacts."""
from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from basic_v2_common import LABELS, read_csv, save_json, sha, protected_hashes, assert_frozen

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    frozen = protected_hashes(ROOT)
    manifest_path = ROOT/"data/pixel_v3/processed/manifest.csv"
    manifest_sha = sha(manifest_path)
    rows = read_csv(manifest_path)
    by_id = {r["sample_id"]: r for r in rows}
    aliases = {r["sample_id"]: r["representative_id"] for r in read_csv(ROOT/"data/pixel_v3/processed/duplicate_aliases.csv")}
    annotation_path = ROOT/"third_party/github/sources/microsoft__FERPlus/fer2013new.csv"
    annotations = read_csv(annotation_path)
    assert len(annotations) == 35887
    # The upstream image filename counter skips "not a face" rows. Only the
    # CSV row order aligns with original FER2013, as documented by Microsoft.
    with (ROOT/"data/pixel_v3/raw/fer_csv/fer2013.csv").open(encoding="utf-8-sig", newline="") as handle:
        original = csv.DictReader(handle)
        matched = 0
        for annotation, record in zip(annotations, original):
            if annotation["Usage"] != record["Usage"]:
                raise ValueError("FER+ original-row usage alignment mismatch")
            matched += 1
        assert matched == len(annotations) and next(original, None) is None
    names = ("neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF")
    mapping = {"happiness": "smile", "sadness": "sad_face"}
    training, heldout, counts = [], [], Counter()
    for index, annotation in enumerate(annotations):
        identifier = f"fer_csv:{index}"
        representative = aliases.get(identifier, identifier)
        row = by_id.get(representative)
        if row is None:
            counts["not_in_frozen_corpus"] += 1
            continue
        votes = np.asarray([int(annotation[k]) for k in names])
        assert (votes >= 0).all()
        dominant = names[int(votes.argmax())]
        candidate = mapping.get(dominant, dominant)
        quality = float(votes.max()/max(votes.sum(), 1))
        allowed = candidate in LABELS and quality >= .6
        probabilities = np.zeros(8)
        for column, value in zip(names, votes):
            label = mapping.get(column, column)
            if label in LABELS:
                probabilities[LABELS[label]] += value
        if probabilities.sum():
            probabilities /= probabilities.sum()
        record = {"sample_id": identifier, "representative_id": representative, "development_split": row["development_split"],
                  "group_id": row["group_id"], "source_label": row["label"], "ferplus_candidate": candidate,
                  "vote_fraction": quality, "eligible_for_training_review": allowed,
                  "label_disagrees": candidate != row["label"], "basic_class_vote_distribution": json.dumps(probabilities.tolist()),
                  "image_path": row["image_path"], "origin_row": index}
        if row["development_split"] == "train":
            training.append(record)
            counts["training_matched"] += 1
            counts["training_confident_in_scope"] += int(allowed)
            counts["training_confident_disagreement"] += int(allowed and record["label_disagrees"])
        else:
            heldout.append(record)
            counts["heldout_reference_only"] += 1
    fields = list(training[0])
    write_csv(ROOT/"data/ferplus_overlay/training_label_suggestions.csv", training, fields)
    write_csv(ROOT/"data/ferplus_overlay/heldout_reference_only.csv", heldout, fields)
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores
    with np.load(ROOT/"reports/github_integrations/validation_predictions.npz", allow_pickle=False) as archive:
        labels = archive["labels"].copy()
        probabilities = archive["local_v3"].copy()
        identifiers = archive["sample_ids"].copy()
    assert probabilities.shape == (len(labels), 8) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-5)
    issues = find_label_issues(labels=labels, pred_probs=probabilities, return_indices_ranked_by="self_confidence", n_jobs=1)
    quality = get_label_quality_scores(labels=labels, pred_probs=probabilities)
    inverse = {v:k for k,v in LABELS.items()}
    review = []
    for index in issues:
        row = by_id[str(identifiers[index])]
        assert row["development_split"] == "validation"
        prediction = int(probabilities[index].argmax())
        review.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "image_path": row["image_path"],
                       "origin_row": row["origin_row"], "current_label": row["label"], "model_candidate": inverse[prediction],
                       "label_quality": float(quality[index]), "current_label_probability": float(probabilities[index,labels[index]]),
                       "candidate_probability": float(probabilities[index,prediction]),
                       "action": "human_review_only; frozen benchmark labels are unchanged"})
    write_csv(ROOT/"reports/github_integrations/label_review.csv", review, list(review[0]))
    assert sha(manifest_path) == manifest_sha
    assert_frozen(ROOT, frozen)
    result = {"ferplus_source": "https://github.com/microsoft/FERPlus", "ferplus_sha256": sha(annotation_path),
              "ferplus_annotations": len(annotations), "ferplus_counts": dict(counts), "new_independent_images_added": 0,
              "ferplus_join": "Original CSV row order; never the filename counter, which skips NF rows",
              "cleanlab": {"version": "2.9.0", "validation_samples": len(labels), "review_candidates": len(review),
                           "probability_source": "local V3 model predictions on held-out validation images", "test_used_for_review": False,
                           "automatic_relabeling": False}, "frozen_manifest_unchanged": True, "v1_unchanged": True,
              "next_training_input": "data/ferplus_overlay/training_label_suggestions.csv"}
    save_json(ROOT/"reports/github_integrations/data_quality_report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
