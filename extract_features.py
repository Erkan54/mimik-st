"""Extract named raw MediaPipe coefficients and geometry audit for prepared images.

Run with .venv-features/Scripts/python.exe extract_features.py. This does not open
the webcam, infer feelings, approve source labels, or train a classifier.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from feature_contract import FEATURE_NAMES, QualityPolicy, assess_result, policy_dict
from prepare_dataset import LABELS, SPLITS, assert_no_leakage, sha_file, write_csv

MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
POLICY = QualityPolicy()
OPTIONS = {
    "running_mode": "IMAGE", "num_faces": 2,
    "output_face_blendshapes": True, "output_facial_transformation_matrixes": True,
    "min_face_detection_confidence": 0.5, "min_face_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}
CROP_MARGIN = 0.20
MAX_IMAGE_SIDE = 1600
AUDIT_FIELDS = (
    "feature_index", "feature_status", "rejection_reasons", "quality_warnings",
    "detected_face_count", "selected_face_index", "face_width_ratio",
    "face_width_pixels", "face_height_pixels", "yaw_degrees", "roll_degrees",
    "pitch_degrees", "secondary_to_primary_area", "face_left", "face_top",
    "face_right", "face_bottom", "roi_left", "roi_top", "roi_right", "roi_bottom",
    "input_width", "input_height", "inference_ms", "cache_hit",
    "source_exif_orientation", "input_orientation_action",
)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_candidates(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Candidate manifest is empty")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs in candidate manifest")
    for row in rows:
        if row["selection_status"] != "candidate" or row["label"] not in LABELS:
            raise ValueError(f"Noncandidate or unmapped label: {row['sample_id']}")
        if int(row["class_id"]) != LABELS[row["label"]] or row["development_split"] not in SPLITS:
            raise ValueError(f"Invalid class ID or development split: {row['sample_id']}")
        if not row["group_id"] or not row["image_sha256"]:
            raise ValueError("Candidate is missing provenance or grouping information")
    assert_no_leakage(rows)
    return rows


def prepare_rgb(row, root):
    """COCO face + 20% context; unboxed sequence frames use the full stored image."""
    path = (root/row["image_path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Image path is outside the workspace")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image changed since dataset preparation: {row['image_path']}")
    with Image.open(io.BytesIO(data)) as original:
        original.load()
        stored_size = original.size
        orientation = original.getexif().get(274, 1)
        allow_exif = row.get("orientation_policy", "") == "exif_transpose_unannotated"
        if allow_exif and row["bbox_width"]:
            raise ValueError("EXIF transpose requires an unannotated image; existing boxes would need coordinate conversion")
        if orientation != 1 and not allow_exif:
            return None, {"status": "rejected", "reasons": ["exif_orientation_requires_review"],
                          "warnings": [], "detected_face_count": 0, "selected_face_index": None,
                          "source_exif_orientation": orientation, "input_orientation_action": "rejected"}
        image = (ImageOps.exif_transpose(original) if allow_exif else original).convert("RGB")
    if stored_size != (int(row["width"]), int(row["height"])):
        raise ValueError("Image size differs from prepared manifest")
    if row["bbox_width"]:
        x, y, width, height = (float(row[f"bbox_{k}"]) for k in ("x", "y", "width", "height"))
        bounds = (max(0, math.floor(x-CROP_MARGIN*width)), max(0, math.floor(y-CROP_MARGIN*height)),
                  min(image.width, math.ceil(x+(1+CROP_MARGIN)*width)),
                  min(image.height, math.ceil(y+(1+CROP_MARGIN)*height)))
    else:
        bounds = (0, 0, image.width, image.height)
    image = image.crop(bounds)
    if max(image.size) > MAX_IMAGE_SIDE:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    metadata = dict(zip(("roi_left", "roi_top", "roi_right", "roi_bottom"), bounds))
    metadata.update(input_width=image.width, input_height=image.height,
                    source_exif_orientation=orientation,
                    input_orientation_action="exif_transpose" if allow_exif and orientation != 1 else "stored_pixels")
    return np.ascontiguousarray(image, dtype=np.uint8), metadata


def runtime_versions():
    packages = ("mediapipe", "numpy", "Pillow", "opencv-contrib-python", "protobuf")
    return {"python": platform.python_version(), "system": platform.platform(),
            "packages": {package: importlib.metadata.version(package) for package in packages}}


def load_cache(path):
    cache = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A terminated run may leave its final cache line incomplete.
                cache[item["cache_key"]] = item
    return cache


def sample_cache_key(row, configuration_hash):
    keys = ("image_sha256", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "width", "height")
    return json_hash({"configuration_sha256": configuration_hash, "orientation_policy": row.get("orientation_policy", ""),
                      **{k: row[k] for k in keys}})


def detect_one(row, root, landmarker, mp):
    rgb, metadata = prepare_rgb(row, root)
    if rgb is None:
        return metadata, None
    started = time.perf_counter()
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    inference_ms = (time.perf_counter()-started)*1000
    info, vector = assess_result(result, rgb.shape[1], rgb.shape[0], POLICY)
    info.update(metadata, inference_ms=inference_ms)
    return info, vector.tolist() if vector is not None else None


def build_audit_row(row, info, cache_hit):
    audit = dict(row)
    audit.update({field: info.get(field, "") for field in AUDIT_FIELDS})
    audit.update(feature_status=info["status"],
                 rejection_reasons=";".join(info["reasons"]),
                 quality_warnings=";".join(info["warnings"]), cache_hit=cache_hit,
                 feature_index="")
    return audit


def save_npz(path, arrays):
    temporary = path.with_name(path.name+".part")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def export_results(root, output, rows, audits, vectors, configuration, run_metadata):
    accepted = [r for r in audits if r["feature_status"] == "accepted"]
    rejected = [r for r in audits if r["feature_status"] != "accepted"]
    # Quality filtering changes frame counts: each retained sequence still has total weight 1.
    per_sequence = Counter((r["source_id"], r["sequence_id"]) for r in accepted if r["sequence_id"])
    for row in accepted:
        if row["sequence_id"]:
            row["sample_weight"] = 1/per_sequence[(row["source_id"], row["sequence_id"])]
    # Assign explicitly after filtering; rejected metadata must never point into X.
    for index, row in enumerate(accepted):
        row["feature_index"] = index
    x = np.asarray(vectors, dtype=np.float32).reshape((-1, len(FEATURE_NAMES)))
    if len(x) != len(accepted) or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise AssertionError("Invalid feature array or audit/index alignment")
    for key in ("group_id", "session_id", "image_pixel_sha256", "face_pixel_sha256"):
        groups = defaultdict(set)
        for row in accepted:
            if row[key]:
                groups[(row["source_id"], row[key]) if key == "session_id" else row[key]].add(row["development_split"])
        if any(len(values) > 1 for values in groups.values()):
            raise AssertionError(f"Split leakage after quality filtering: {key}")
    arrays = {
        "X": x, "y": np.array([int(r["class_id"]) for r in accepted], dtype=np.int64),
        "feature_names": np.array(FEATURE_NAMES, dtype=str),
        "sample_weight": np.array([float(r["sample_weight"]) for r in accepted], dtype=np.float32),
        "configuration_sha256": np.array(configuration["configuration_sha256"]),
        "input_manifest_sha256": np.array(run_metadata["input_manifest_sha256"]),
        "full_input_processed": np.array(run_metadata["full_input_processed"], dtype=np.bool_),
    }
    for field in ("sample_id", "source_id", "group_id", "subject_id", "session_id", "sequence_id",
                  "development_split", "original_split", "label", "label_status", "image_path", "image_sha256"):
        arrays[field] = np.array([str(r[field]) for r in accepted], dtype=str)
    fields = list(rows[0])+list(AUDIT_FIELDS)
    fields = list(dict.fromkeys(fields))
    write_csv(output/"feature_manifest.csv", audits, fields)
    write_csv(output/"accepted_samples.csv", accepted, fields)
    write_csv(output/"rejected_samples.csv", rejected, fields)
    save_npz(output/"features.npz", arrays)
    (output/"feature_schema.json").write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"labels.json").write_text(json.dumps({"schema_version": 1, "labels": LABELS}, indent=2), encoding="utf-8")
    breakdown = {}
    for source in sorted({r["source_id"] for r in audits}):
        source_rows = [r for r in audits if r["source_id"] == source]
        breakdown[source] = {}
        for label in LABELS:
            samples = [r for r in source_rows if r["label"] == label]
            if samples:
                passed = sum(r["feature_status"] == "accepted" for r in samples)
                breakdown[source][label] = {"input": len(samples), "accepted": passed,
                                            "rejected": len(samples)-passed, "coverage": passed/len(samples)}
    times = [float(r["inference_ms"]) for r in audits if r["inference_ms"] != ""]
    report = {
        **run_metadata, "configuration_sha256": configuration["configuration_sha256"],
        "processed_samples": len(audits), "accepted_samples": len(accepted), "rejected_samples": len(rejected),
        "coverage": len(accepted)/len(audits), "feature_shape": list(x.shape), "feature_dtype": str(x.dtype),
        "accepted_labels": dict(Counter(r["label"] for r in accepted)),
        "accepted_splits": {split: dict(Counter(r["label"] for r in accepted if r["development_split"] == split)) for split in SPLITS},
        "source_class_coverage": breakdown,
        "rejection_reasons": dict(Counter(reason for r in rejected for reason in r["rejection_reasons"].split(";") if reason)),
        "quality_warnings": dict(Counter(w for r in audits for w in r["quality_warnings"].split(";") if w)),
        "detected_face_counts": dict(Counter(str(r["detected_face_count"]) for r in audits)),
        "recorded_pc_inference_ms": {"median": float(np.median(times)) if times else None,
                                     "p95": float(np.percentile(times, 95)) if times else None,
                                     "note": "Recorded CPU model calls only; not phone or camera pipeline latency."},
        "classifier_trained": False, "expression_labels_fully_reviewed": False,
        "checks_passed": ["52_named_coefficients", "float32_finite_unit_interval", "label_id_alignment",
                           "audit_index_alignment", "whole_groups_and_sessions", "no_exact_content_leakage"],
        "limitations": [
            "Source labels remain unreviewed; geometry acceptance does not establish expression correctness.",
            "No reliable subject IDs: session/content grouping cannot guarantee unseen-person evaluation.",
            "Image mode is used for every still frame; supplied CSV timestamps are not real frame times.",
            "Pitch is recorded but not gated. Occlusion, face visibility, and tears are not fully verified by these checks.",
            "COCO boxes use 20% context padding; camera inputs use full RGB frames. Domain parity needs camera tests.",
            "The audit detector returns at most two faces; a small secondary face may be retained as background.",
            "Runtime camera plan uses num_faces=1 and VIDEO/LIVE_STREAM: temporal behavior requires separate validation.",
        ],
    }
    (output/"extraction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["MIMIK - OZELLIK CIKARMA RAPORU", "", f"Islenen aday: {len(audits)}",
             f"52 katsayi icin kabul edilen: {len(accepted)}", f"Ayrilan: {len(rejected)}", "",
             *(f"{label}: {report['accepted_labels'].get(label, 0)}" for label in LABELS), "",
             "Gecen orneklerin etiketleri kaynaklardan alinmistir; tam gorsel onay anlamina gelmez.",
             "Kisi bagimsizligi, el ile kapanma, goz yasi ve kamera performansi henuz dogrulanmamistir.",
             "Siniflandirici modeli bu adimda egitilmedi."]
    (output/"extraction_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def make_quality_sheet(audits, root, path, status):
    selected, counts = [], Counter()
    for row in audits:
        if row["feature_status"] != status:
            continue
        key = (row["source_id"], row["label"], row["rejection_reasons"] if status != "accepted" else "")
        if counts[key] < 3 and len(selected) < 36:
            selected.append(row)
            counts[key] += 1
    if not selected:
        return
    font_path = root/"mimik_kamera/assets/Roboto.ttf"
    font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()
    width, height, columns = 190, 225, 6
    canvas = Image.new("RGB", (columns*width, math.ceil(len(selected)/columns)*height), "#f4f4f4")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(selected):
        rgb, _ = prepare_rgb(row, root)
        if rgb is None:
            continue
        image = Image.fromarray(rgb)
        if row.get("face_left", "") != "":
            painter = ImageDraw.Draw(image)
            painter.rectangle((float(row["face_left"])*image.width, float(row["face_top"])*image.height,
                               float(row["face_right"])*image.width, float(row["face_bottom"])*image.height),
                              outline="#388a52" if status == "accepted" else "#d25b43", width=max(1, image.width//200))
        image = ImageOps.contain(image, (180, 155))
        x, y = index % columns*width, index//columns*height
        canvas.paste(image, (x+(width-image.width)//2, y))
        texts = [f"{index+1} | {row['label']}", row["source_id"], (row["rejection_reasons"] or row["quality_warnings"] or "geometry_accepted")[:29]]
        for line, text in enumerate(texts):
            draw.text((x+5, y+160+line*17), text, font=font, fill="#333333")
    canvas.save(path, quality=90)
    write_csv(path.with_suffix(".csv"), ({"sheet_position": i+1, "sample_id": row["sample_id"], "image_path": row["image_path"], "status": row["feature_status"], "reasons": row["rejection_reasons"]} for i, row in enumerate(selected)))


def run(args):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mimik_kamera.mimik_kamera import ensure_model, MODEL_SHA256 as PROTOTYPE_MODEL_SHA256

    root = args.root.resolve()
    manifest = (root/args.manifest).resolve()
    output = (root/args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_rows = read_candidates(manifest)
    rows = all_rows
    if args.limit:
        if output == root/"data/features":
            raise ValueError("Use a separate --output directory for a partial smoke run")
        rows = [all_rows[index] for index in np.linspace(0, len(all_rows)-1, min(args.limit, len(all_rows)), dtype=int)]
    if MODEL_SHA256 != PROTOTYPE_MODEL_SHA256:
        raise ValueError("Extractor and camera prototype reference different MediaPipe model hashes")
    model = ensure_model(root/"mimik_kamera/models/face_landmarker.task")
    if sha_file(model) != MODEL_SHA256:
        raise ValueError("Model hash verification failed")
    versions = runtime_versions()
    configuration = {
        "schema_version": 1, "features": list(FEATURE_NAMES), "feature_count": 52,
        "input_dtype": "float32", "value_range": [0, 1], "normalization": "none_raw_coefficients",
        "model_sha256": MODEL_SHA256, "detector_options": OPTIONS,
        "quality_policy": policy_dict(POLICY), "rgb_unmirrored": True,
        "left_right_convention": "subject_anatomical_left_right",
        "photo_orientation": "stored pixels by default; explicit exif_transpose_unannotated allowed only without boxes",
        "roi_coordinate_space": "EXIF-oriented image when explicitly requested, otherwise stored pixels",
        "annotated_face_context_padding_per_side": CROP_MARGIN, "maximum_input_side_pixels": MAX_IMAGE_SIDE,
        "frame_timing": "IMAGE mode; no synthetic video timestamps",
        "resize": "Pillow LANCZOS, preserve aspect ratio; never upscale",
        "runtime_versions": versions,
        "extractor_source_sha256": sha_file(Path(__file__)),
        "feature_contract_source_sha256": sha_file(root/"feature_contract.py"),
        "planned_camera_runtime": {"num_faces": 1, "running_mode": "VIDEO_or_LIVE_STREAM", "parity_verified": False},
    }
    configuration["configuration_sha256"] = json_hash(configuration)
    cache_path = output/"detection_cache.jsonl"
    cache = load_cache(cache_path)
    landmarker_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_buffer=model.read_bytes(), delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE,
        **{key: value for key, value in OPTIONS.items() if key != "running_mode"},
    )
    audits, vectors = [], []
    started = time.perf_counter()
    print(f"Processing {len(rows)}/{len(all_rows)} candidates in IMAGE mode...", flush=True)
    with vision.FaceLandmarker.create_from_options(landmarker_options) as landmarker, cache_path.open("a", encoding="utf-8") as checkpoint:
        # Preserve a valid separator after a previously interrupted JSONL write.
        checkpoint.write("\n")
        for index, row in enumerate(rows):
            key = sample_cache_key(row, configuration["configuration_sha256"])
            hit = key in cache
            # Check source integrity even for resumed detections.
            if hit:
                if sha_file(root/row["image_path"]) != row["image_sha256"]:
                    raise ValueError(f"Cached image changed: {row['image_path']}")
                detection = cache[key]
                info, vector = detection["info"], detection["vector"]
            else:
                info, vector = detect_one(row, root, landmarker, mp)
                detection = {"cache_key": key, "sample_id": row["sample_id"], "info": info, "vector": vector}
                checkpoint.write(json.dumps(detection, ensure_ascii=True)+"\n")
                checkpoint.flush()
            audits.append(build_audit_row(row, info, hit))
            if info["status"] == "accepted":
                if vector is None:
                    raise AssertionError("Accepted record lacks feature vector")
                vectors.append(vector)
            if (index+1) % 100 == 0 or index+1 == len(rows):
                print(f"{index+1}/{len(rows)} processed; accepted={len(vectors)}; elapsed={time.perf_counter()-started:.1f}s", flush=True)
    run_metadata = {
        "input_manifest": manifest.relative_to(root).as_posix(), "input_manifest_sha256": sha_file(manifest),
        "input_candidate_count": len(all_rows), "full_input_processed": len(rows) == len(all_rows),
        "runtime_versions": versions, "elapsed_seconds": time.perf_counter()-started,
        "cache_hits": sum(bool(row["cache_hit"]) for row in audits),
    }
    report = export_results(root, output, rows, audits, vectors, configuration, run_metadata)
    make_quality_sheet(audits, root, output/"accepted_preview.jpg", "accepted")
    make_quality_sheet(audits, root, output/"rejected_preview.jpg", "rejected")
    print(json.dumps({"processed": len(rows), "accepted": report["accepted_samples"], "rejected": report["rejected_samples"],
                      "labels": report["accepted_labels"], "reasons": report["rejection_reasons"], "output": str(output)}, ensure_ascii=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/training_candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/features"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke run size; requires a separate --output")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Feature extraction stopped: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
