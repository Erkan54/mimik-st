"""Verify saved corpus splits, checksums and frozen model provenance."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from basic_v2_common import LABELS, read_csv, save_json, sha, assert_frozen


def main():
    root = Path(__file__).resolve().parent
    base = root/"data/pixel_v3"
    report = json.loads((base/"reports/pixel_preparation.json").read_text(encoding="utf-8"))
    assert sha(base/"processed/manifest.csv") == report["manifest_sha256"]
    assert sha(base/"processed/images.npy") == report["images_sha256"]
    rows = read_csv(base/"processed/manifest.csv")
    pixels = np.load(base/"processed/images.npy", mmap_mode="r")
    assert pixels.shape == (len(rows), 1, 128, 128) and pixels.dtype == np.uint8
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert len({r["pixel_sha256"] for r in rows}) == len(rows)
    splits = {key: defaultdict(set) for key in ("group_id", "visual_family", "pixel_sha256")}
    for index, row in enumerate(rows):
        assert int(row["pixel_index"]) == index
        assert int(row["class_id"]) == LABELS[row["label"]]
        assert row["development_split"] in ("train", "validation", "test")
        assert hashlib.sha256(pixels[index, 0].tobytes()).hexdigest() == row["pixel_sha256"]
        assert 0 < float(row["sample_weight"]) <= 1
        if row["source_id"] in ("phone_faces", "gffd_raw"):
            assert row["development_split"] == "train"
        for key in splits:
            splits[key][row[key]].add(row["development_split"])
    assert all(len(values) == 1 for table in splits.values() for values in table.values())
    output = root/"models/pixel_v3"
    plan = json.loads((output/"training_plan.json").read_text(encoding="utf-8"))
    selection = json.loads((output/"selection.json").read_text(encoding="utf-8"))
    runtime = json.loads((output/"runtime.json").read_text(encoding="utf-8"))
    evaluation = json.loads((root/"reports/pixel_v3/evaluation_report.json").read_text(encoding="utf-8"))
    assert not selection["test_used_for_selection"]
    assert sha(output/"selection.json") == runtime["selection_sha256"] == evaluation["selection_sha256"]
    assert sha(output/"training_plan.json") == selection["plan_sha256"]
    assert all(sha(root/name) == expected for name, expected in plan["source_sha256"].items())
    assert all(sha(output/(name+".pt")) == expected for name, expected in selection["checkpoints"].items())
    assert sha(root/runtime["model_path"]) == runtime["model_sha256"]
    assert_frozen(root, report["v1_artifact_sha256"])
    result = {"passed": True, "samples_verified": len(rows), "splits": dict(Counter(r["development_split"] for r in rows)),
              "known_group_cross_split_overlap": 0, "exact_pixel_duplicates": 0, "all_pixel_hashes_verified": True,
              "checkpoints_and_export_verified": True, "selection_frozen_before_test": True, "v1_unchanged": True,
              "subject_independent": False, "note": "Known content groups are disjoint; this does not prove unseen-person independence."}
    save_json(root/"reports/pixel_v3/integrity_verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
