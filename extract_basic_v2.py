"""Parallel, resumable MediaPipe feature extraction for the eight-class corpus."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from basic_v2_common import LABELS, assert_frozen, read_csv, save_json, sha
from extract_features import (AUDIT_FIELDS, MODEL_SHA256, OPTIONS, POLICY, build_audit_row,
                              detect_one, json_hash, load_cache, make_quality_sheet, runtime_versions,
                              sample_cache_key, save_npz)
from feature_contract import FEATURE_NAMES, policy_dict
from prepare_dataset import write_csv

_worker = threading.local()


def initialize_worker(root):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    cv2.setNumThreads(1)
    _worker.root = Path(root)
    _worker.mp = mp
    _worker.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_buffer=(_worker.root/"mimik_kamera/models/face_landmarker.task").read_bytes(),
                                        delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, **{k: v for k, v in OPTIONS.items() if k != "running_mode"}))


def worker_detect(row):
    info, vector = detect_one(row, _worker.root, _worker.landmarker, _worker.mp)
    return row["sample_id"], info, vector if info["status"] == "accepted" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-compatible-cache", action="store_true", help="Reuse older detections only when all core geometry settings and source hashes agree")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Use 1 to 8 workers")
    root = Path(__file__).resolve().parent
    base = root/"data/basic_v2"
    output = base/"features"
    output.mkdir(exist_ok=True)
    prepared = json.loads((base/"reports/preparation_report.json").read_text(encoding="utf-8"))
    assert_frozen(root, prepared["v1_artifact_sha256"])
    rows = read_csv(base/"processed/candidates.csv")
    if sha(base/"processed/candidates.csv") != prepared["manifest_sha256"]:
        raise ValueError("Prepared manifest changed")
    if sha(root/"mimik_kamera/models/face_landmarker.task") != MODEL_SHA256:
        raise ValueError("Landmarker model hash changed")
    for row in rows:
        if row["label"] not in LABELS or int(row["class_id"]) != LABELS[row["label"]]:
            raise ValueError("Eight-class label mismatch")
    config = {"schema_version": 2, "features": list(FEATURE_NAMES), "feature_count": 52,
              "labels": LABELS, "normalization": "none_raw_coefficients", "model_sha256": MODEL_SHA256,
              "quality_policy": policy_dict(POLICY), "detector_options": OPTIONS,
              "source_sha256": {name: sha(root/name) for name in ("extract_basic_v2.py", "extract_features.py", "feature_contract.py")},
              "rgb_unmirrored": True, "photo_mode": "IMAGE", "runtime_versions": runtime_versions(),
              "reused_features": "Previously audited accepted rows with identical 52-name contract and geometry policy."}
    config["configuration_sha256"] = json_hash(config)
    compatible_hash = None
    previous_schema = output/"feature_schema.json"
    if args.reuse_compatible_cache and previous_schema.exists():
        previous = json.loads(previous_schema.read_text(encoding="utf-8"))
        def core_configuration(value):
            result = {k: v for k, v in value.items() if k != "configuration_sha256"}
            result["source_sha256"] = {k: v for k, v in result["source_sha256"].items() if k != "extract_basic_v2.py"}
            return result
        if core_configuration(previous) != core_configuration(config):
            raise ValueError("Old detection cache has a different geometry configuration")
        compatible_hash = previous["configuration_sha256"]
    cache_path = output/"detection_cache.jsonl"
    cache = load_cache(cache_path)
    detections, pending = {}, []
    bundles = {}
    reused = cache_hits = 0
    for row in rows:
        key = sample_cache_key(row, config["configuration_sha256"])
        if row.get("reuse_bundle"):
            path = row["reuse_bundle"]
            if path not in bundles:
                with np.load(root/path, allow_pickle=False) as bundle:
                    bundles[path] = {k: bundle[k].copy() for k in ("X", "sample_id", "y", "feature_names")}
                bundles[path]["audits"] = {r["sample_id"]: r for r in read_csv((root/path).parent/"accepted_samples.csv")}
            bundle = bundles[path]
            index = int(row["reuse_index"])
            if bundle["sample_id"][index] != row["sample_id"] or int(bundle["y"][index]) != int(row["class_id"]) or bundle["feature_names"].tolist() != list(FEATURE_NAMES):
                raise ValueError("Reused feature index, label or schema mismatch")
            original_audit = bundle["audits"][row["sample_id"]]
            original_info = {field: original_audit.get(field, "") for field in AUDIT_FIELDS}
            original_info.update(status="accepted", reasons=[], warnings=list(filter(None, original_audit.get("quality_warnings", "").split(";")))+["reused_previous_audit"])
            detections[row["sample_id"]] = (original_info, bundle["X"][index].tolist(), True)
            reused += 1
        elif key in cache or (compatible_hash and sample_cache_key(row, compatible_hash) in cache):
            if sha(root/row["image_path"]) != row["image_sha256"]:
                raise ValueError("Cached source image changed")
            item = cache[key] if key in cache else cache[sample_cache_key(row, compatible_hash)]
            detections[row["sample_id"]] = (item["info"], item["vector"], True)
            cache_hits += 1
        else:
            pending.append(row)
    print(f"Candidates={len(rows)}; reused={reused}; resumed={cache_hits}; new detections={len(pending)}; workers={args.workers}", flush=True)
    started = time.perf_counter()
    lookup = {r["sample_id"]: r for r in pending}
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=(str(root),)) as pool, cache_path.open("a", encoding="utf-8") as checkpoint:
            checkpoint.write("\n")
            for count, (identifier, info, vector) in enumerate(pool.map(worker_detect, pending, chunksize=16)):
                row = lookup[identifier]
                detections[identifier] = (info, vector, False)
                checkpoint.write(json.dumps({"cache_key": sample_cache_key(row, config["configuration_sha256"]),
                                             "sample_id": identifier, "info": info, "vector": vector})+"\n")
                if (count+1) % 100 == 0:
                    checkpoint.flush()
                if (count+1) % 1000 == 0 or count+1 == len(pending):
                    print(f"Detected {count+1}/{len(pending)}; elapsed={time.perf_counter()-started:.1f}s", flush=True)
    audits, vectors = [], []
    for row in rows:
        info, vector, hit = detections[row["sample_id"]]
        audit = build_audit_row(row, info, hit)
        audits.append(audit)
        if info["status"] == "accepted":
            if vector is None:
                raise AssertionError("Accepted sample has no feature vector")
            audit["feature_index"] = len(vectors)
            vectors.append(vector)
    accepted = [r for r in audits if r["feature_status"] == "accepted"]
    rejected = [r for r in audits if r["feature_status"] != "accepted"]
    sequences = Counter((r["source_id"], r["sequence_id"]) for r in accepted if r["sequence_id"])
    for row in accepted:
        row["sample_weight"] = 1/sequences[(row["source_id"], row["sequence_id"])] if row["sequence_id"] else 1.0
    x = np.asarray(vectors, dtype=np.float32).reshape(-1, 52)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Invalid raw feature values")
    for field in ("group_id", "image_pixel_sha256", "face_pixel_sha256"):
        seen = {}
        for row in accepted:
            value = row[field]
            if value and value in seen and seen[value] != row["development_split"]:
                raise AssertionError(f"Split leakage in {field}")
            seen[value] = row["development_split"]
    arrays = {"X": x, "y": np.asarray([int(r["class_id"]) for r in accepted], dtype=np.int64),
              "feature_names": np.array(FEATURE_NAMES), "sample_weight": np.asarray([float(r["sample_weight"]) for r in accepted], dtype=np.float32),
              "configuration_sha256": np.array(config["configuration_sha256"]),
              "full_input_processed": np.array(True), "input_manifest_sha256": np.array(prepared["manifest_sha256"])}
    for field in ("sample_id", "source_id", "group_id", "subject_id", "session_id", "sequence_id", "development_split", "label", "label_status", "image_path", "image_sha256"):
        arrays[field] = np.asarray([str(r[field]) for r in accepted], dtype=str)
    save_npz(output/"features.npz", arrays)
    fields = list(dict.fromkeys(list(rows[0])+list(AUDIT_FIELDS)))
    write_csv(output/"accepted_samples.csv", accepted, fields)
    write_csv(output/"rejected_samples.csv", rejected, fields)
    save_json(output/"feature_schema.json", config)
    save_json(output/"labels.json", {"schema_version": 2, "labels": LABELS})
    report = {"input_candidate_count": len(rows), "full_input_processed": True,
              "accepted_samples": len(accepted), "rejected_samples": len(rejected), "feature_shape": list(x.shape),
              "accepted_labels": dict(Counter(r["label"] for r in accepted)),
              "accepted_splits": {s: dict(Counter(r["label"] for r in accepted if r["development_split"] == s)) for s in ("train", "validation", "test")},
              "accepted_sources": dict(Counter(r["source_id"] for r in accepted)),
              "rejection_reasons": dict(Counter(reason for r in rejected for reason in r["rejection_reasons"].split(";") if reason)),
              "reused_accepted": reused, "resumed_cache_hits": cache_hits, "elapsed_seconds": time.perf_counter()-started,
              "compatible_previous_configuration_sha256": compatible_hash,
              "input_manifest_sha256": prepared["manifest_sha256"], "configuration_sha256": config["configuration_sha256"],
              "feature_file_sha256": sha(output/"features.npz"), "subject_independent": False,
              "expression_labels_expert_verified": False}
    for split, counts in report["accepted_splits"].items():
        if set(counts) != set(LABELS):
            raise ValueError(f"Missing classes after quality filtering in {split}: {counts}")
    assert_frozen(root, prepared["v1_artifact_sha256"])
    save_json(output/"extraction_report.json", report)
    # Original metadata remains available in accepted/rejected CSVs; review a
    # small deterministic sample without pretending every label was verified.
    fresh_audits = [r for r in audits if not r.get("reuse_bundle")]
    make_quality_sheet(fresh_audits, root, output/"accepted_preview.jpg", "accepted")
    make_quality_sheet(fresh_audits, root, output/"rejected_preview.jpg", "rejected")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
