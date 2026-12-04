"""Inspect the supplied HET v5 and GFFD raw photos in an isolated intake folder.

New candidates are a provisional training pool, never a new independent test.
Existing data/features and frozen model/evaluation files are left unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

from prepare_dataset import FIELDS, LABELS, Groups, dhash, exclude, inside_file, rgb_hash, sha_file, write_csv

SOURCES = {
    "het_v5": {"url": "https://universe.roboflow.com/pratikkumardungano/human-emotions-tracker",
               "license": "CC BY 4.0", "license_basis": "embedded README.dataset.txt",
               "scope_note": "Original stock/web photo provenance and product usage remain unverified."},
    "gffd_raw": {"url": "https://data.mendeley.com/datasets/wmfd4p3z32/1", "license": "CC BY 4.0",
                 "license_basis": "provider data card; no license or subject table embedded in Raw.zip",
                 "scope_note": "Genuine/Fake labels are provider metadata, not a verified psychological judgment."},
}
EXTRA_FIELDS = ("orientation_policy", "source_exif_orientation", "source_authenticity_label",
                "source_noise_augmented", "source_augmentation_family", "intended_usage")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_members(archive, destination):
    destination = destination.resolve()
    members = archive.infolist()
    for item in members:
        target = (destination/item.filename.replace("\\", "/")).resolve()
        if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
            raise ValueError(f"Unsafe ZIP entry: {item.filename}")
    return members


def stream_extract(archive_path, destination, receipt_path):
    """Bounded-memory extraction with CRC validation and SHA receipts; protect edits."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    destination = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = safe_members(archive, destination)
        files = [item for item in members if not item.is_dir()]
        for index, item in enumerate(files):
            target = (destination/item.filename.replace("\\", "/")).resolve()
            cached = receipt.get(item.filename)
            if target.exists() and cached and cached["crc32"] == item.CRC and cached["bytes"] == item.file_size:
                if target.stat().st_size != item.file_size or sha_file(target) != cached["sha256"]:
                    raise ValueError(f"Previously extracted file was modified: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+".part")
            checksum = hashlib.sha256()
            size = 0
            # ZipExtFile validates its CRC when read through EOF.
            with archive.open(item) as source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(1024*1024), b""):
                    output.write(block)
                    checksum.update(block)
                    size += len(block)
            if size != item.file_size:
                raise ValueError("Incomplete ZIP extraction")
            if target.exists():
                if sha_file(target) != checksum.hexdigest():
                    raise ValueError(f"Refusing overwrite of changed raw file: {target}")
                temporary.unlink()
            else:
                os.replace(temporary, target)
            receipt[item.filename] = {"bytes": size, "sha256": checksum.hexdigest(), "crc32": item.CRC}
            if (index+1) % 200 == 0:
                save_json(receipt_path, receipt)
                print(f"{archive_path.name}: extracted {index+1}/{len(files)}", flush=True)
        save_json(receipt_path, receipt)
        return {"files": len(files), "expanded_bytes": sum(item.file_size for item in files)}


def mapped_label(source_label):
    # Mental-state labels such as Depressed are never silently converted to sad_face.
    return {"Neutral": "neutral", "Happy": "smile", "Sad": "sad_face", "crying": "crying_face"}.get(source_label, "")


def record(source, identifier, path, root, source_label):
    row = {key: "" for key in (*FIELDS, *EXTRA_FIELDS)}
    label = mapped_label(source_label)
    row.update(sample_id=identifier, source_id=source, source_url=SOURCES[source]["url"],
               declared_license=SOURCES[source]["license"], image_path=path.relative_to(root).as_posix(),
               original_file_name=path.name, source_label=source_label, label=label,
               class_id=LABELS[label] if label else "", label_status="source_unreviewed",
               review_required=True, selection_status="candidate", quality_status="pending_file_check",
               development_split="train", sample_weight=1.0, intended_usage="provisional_training_pool_only",
               orientation_policy="exif_transpose_unannotated" if source == "gffd_raw" else "stored_pixels")
    row["_flags"] = ["subject_id_unavailable", "source_label_needs_visual_review"]
    if not label:
        exclude(row, "auxiliary_class_not_mapped")
    if source == "gffd_raw":
        # Missing participant IDs make random image splitting unsuitable here.
        row.update(group_id="gffd_raw_source_block", group_basis="whole_source_block_subject_ids_unavailable")
        row["_flags"].append("source_authenticity_label_unverified")
    return row


def parse_het(directory, root):
    rows = []
    for annotation in sorted(directory.glob("*/_annotations.coco.json")):
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        categories = {item["id"]: item["name"] for item in data["categories"]}
        images = {item["id"]: item for item in data["images"]}
        layouts = defaultdict(list)
        for ann in data["annotations"]:
            layouts[ann["image_id"]].append((categories[ann["category_id"]], tuple(ann["bbox"])))
        represented = set()
        for ann in data["annotations"]:
            image = images[ann["image_id"]]
            path = inside_file(annotation.parent, image["file_name"])
            represented.add(image["id"])
            row = record("het_v5", f"het_v5:{annotation.parent.name}:{ann['id']}", path, root, categories[ann["category_id"]])
            row.update(annotation_path=annotation.relative_to(root).as_posix(), source_image_id=image["id"],
                       source_annotation_id=ann["id"], original_split=annotation.parent.name,
                       source_noise_augmented=annotation.parent.name == "train")
            row["_bbox"] = ann["bbox"]
            row["_declared_size"] = (image["width"], image["height"])
            row["_layout"] = repr(sorted(layouts[image["id"]]))
            row["_base"] = re.sub(r"\.rf\.[0-9a-f]+", "", path.stem)
            if annotation.parent.name == "train":
                row["_flags"].append("salt_pepper_augmented_source")
            rows.append(row)
        for image_id, image in images.items():
            if image_id not in represented:
                path = inside_file(annotation.parent, image["file_name"])
                row = record("het_v5", f"het_v5:{annotation.parent.name}:unlabelled:{image_id}", path, root, "unlabelled")
                row.update(original_split=annotation.parent.name, label_status="unlabelled")
                exclude(row, "no_annotation")
                row["_base"] = path.stem
                row["_layout"] = "unlabelled"
                rows.append(row)
    return rows


def parse_gffd(directory, root):
    rows = []
    for path in sorted(directory.rglob("*.jpg")):
        parts = path.relative_to(directory).parts
        if len(parts) != 4 or parts[0] != "Raw":
            raise ValueError(f"Unexpected raw GFFD directory layout: {path}")
        _, emotion, authenticity, filename = parts
        row = record("gffd_raw", f"gffd_raw:{emotion}:{authenticity}:{filename}", path, root, emotion)
        row["source_authenticity_label"] = authenticity
        rows.append(row)
    return rows


def inspect(rows, root):
    by_path = defaultdict(list)
    for row in rows:
        by_path[row["image_path"]].append(row)
    images = {}
    for position, (relative, samples) in enumerate(sorted(by_path.items())):
        path = root/relative
        checksum = sha_file(path)
        try:
            with Image.open(path) as original:
                original.load()
                stored_size = original.size
                orientation = original.getexif().get(274, 1)
                rgb = (ImageOps.exif_transpose(original) if samples[0]["source_id"] == "gffd_raw" else original).convert("RGB")
            pixel_hash = rgb_hash(rgb)
            images[relative] = {"pixel_hash": pixel_hash, "dhash": dhash(rgb),
                                "thumbnail": np.asarray(rgb.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.int16)}
        except (OSError, ValueError, Image.DecompressionBombError):
            for row in samples:
                row.update(image_sha256=checksum, quality_status="unreadable_image")
                exclude(row, "unreadable_image")
            continue
        for row in samples:
            row.update(width=stored_size[0], height=stored_size[1], image_sha256=checksum,
                       image_pixel_sha256=pixel_hash, source_exif_orientation=orientation,
                       quality_status="file_decodable_face_unverified")
            if row.get("_declared_size") and row["_declared_size"] != stored_size:
                exclude(row, "annotation_size_mismatch")
            crop = rgb
            if "_bbox" in row:
                box = row["_bbox"]
                if len(box) != 4 or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in box) or box[2] <= 0 or box[3] <= 0:
                    exclude(row, "invalid_bbox")
                    continue
                x, y, w, h = box
                left, top = max(0, math.floor(x)), max(0, math.floor(y))
                right, bottom = min(rgb.width, math.ceil(x+w)), min(rgb.height, math.ceil(y+h))
                if right <= left or bottom <= top:
                    exclude(row, "bbox_outside_image")
                    continue
                row.update(bbox_x=left, bbox_y=top, bbox_width=right-left, bbox_height=bottom-top)
                crop = rgb.crop((left, top, right, bottom))
                if min(crop.size) < 64:
                    row["_flags"].append("small_annotated_face")
            row["face_pixel_sha256"] = rgb_hash(crop)
        if (position+1) % 200 == 0:
            print(f"Decoded {position+1}/{len(by_path)} images...", flush=True)
    return images


def collapse_noise_variants(rows, images):
    paths = sorted({r["image_path"] for r in rows if r["source_id"] == "het_v5" and r["image_path"] in images})
    index = {path: i for i, path in enumerate(paths)}
    groups = Groups(len(paths))
    buckets = defaultdict(set)
    for row in rows:
        if row["source_id"] == "het_v5" and row["original_split"] == "train" and row["image_path"] in images:
            buckets[(row["_base"], row["_layout"])].add(row["image_path"])
    pairs = []
    for bucket in buckets.values():
        ordered = sorted(bucket)
        for i, first in enumerate(ordered):
            a = images[first]
            for second in ordered[i+1:]:
                b = images[second]
                distance = (a["dhash"]^b["dhash"]).bit_count()
                if distance <= 6:
                    mae = float(np.abs(a["thumbnail"]-b["thumbnail"]).mean())
                    if mae <= 12:
                        groups.join(index[first], index[second])
                        pairs.append({"first": first, "second": second, "dhash_distance": distance, "rgb_mae": mae})
    members = defaultdict(list)
    for path in paths:
        members[groups.find(index[path])].append(path)
    family = {}
    for bucket in members.values():
        identifier = "het_family_"+hashlib.sha256("\n".join(sorted(bucket)).encode()).hexdigest()[:16]
        for path in bucket:
            family[path] = identifier
    seen = {}
    for row in rows:
        if row["source_id"] != "het_v5":
            continue
        identifier = family.get(row["image_path"], "het_unreadable_"+row["sample_id"])
        row.update(group_id=identifier, group_basis="annotation_layout_and_visual_noise_variant_family",
                   source_augmentation_family=identifier)
        if row["selection_status"] == "candidate":
            key = (identifier, row["label"], row.get("bbox_x"), row.get("bbox_y"), row.get("bbox_width"), row.get("bbox_height"))
            if key in seen:
                row["duplicate_of"] = seen[key]
                exclude(row, "source_noise_variant")
            else:
                seen[key] = row["sample_id"]
    return pairs, len(members)


def deduplicate_and_check_v1(rows, root):
    exact_groups = defaultdict(list)
    for row in rows:
        if row["face_pixel_sha256"]:
            exact_groups[row["face_pixel_sha256"]].append(row)
    for bucket in exact_groups.values():
        semantic_labels = {row["label"] or "aux:"+row["source_label"].lower() for row in bucket}
        if len(semantic_labels) > 1:
            for row in bucket:
                exclude(row, "identical_content_conflicting_labels")
                row["_flags"].append("exact_label_conflict")
        else:
            eligible = [row for row in bucket if row["selection_status"] == "candidate"]
            for row in eligible[1:]:
                row["duplicate_of"] = eligible[0]["sample_id"]
                exclude(row, "exact_duplicate")
    with (root/"data/processed/manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        old = list(csv.DictReader(handle))
    lookup = {}
    for row in old:
        for key in ("image_sha256", "image_pixel_sha256", "face_pixel_sha256"):
            if row[key]:
                lookup[row[key]] = row
    overlaps = []
    for row in rows:
        match = next((lookup.get(row[key]) for key in ("image_sha256", "image_pixel_sha256", "face_pixel_sha256") if lookup.get(row[key])), None)
        if match:
            row["duplicate_of"] = match["sample_id"]
            exclude(row, "exact_overlap_v1")
            overlaps.append({"new_sample_id": row["sample_id"], "v1_sample_id": match["sample_id"],
                             "v1_split": match["development_split"], "new_image": row["image_path"]})
    return overlaps


def main():
    root = Path(__file__).resolve().parent
    incoming = root/"data/incoming_v2"
    reports, processed = incoming/"reports", incoming/"processed"
    reports.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    protected_names = ("data/processed/manifest.csv", "data/features/features.npz", "models/initial_classifier/selection.json",
                       "models/initial_classifier/mimik_classifier.keras", "models/initial_classifier/best_mlp.keras",
                       "reports/initial_classifier/evaluation_report.json")
    before = {name: sha_file(root/name) for name in protected_names}
    het_zip = root/"Human Emotions Tracker.v5i.coco.zip"
    outer_zip = root/"Genuine and Fake Facial Emotion Dataset (GFFD-2025.zip"
    raw_zip = incoming/"raw_archives/GFFD_Raw.zip"
    if not raw_zip.exists():
        raw_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(outer_zip) as archive:
            entry = next(item for item in archive.infolist() if item.filename.endswith("/Raw.zip"))
            checksum = hashlib.sha256()
            with archive.open(entry) as source, raw_zip.with_suffix(".zip.part").open("wb") as output:
                for block in iter(lambda: source.read(1024*1024), b""):
                    output.write(block)
                    checksum.update(block)
            os.replace(raw_zip.with_suffix(".zip.part"), raw_zip)
    print("Extracting original photo files; cropped/augmented GFFD ZIP stays unused.", flush=True)
    het_info = stream_extract(het_zip, incoming/"raw/het_v5", incoming/"receipts/het_v5.json")
    gffd_info = stream_extract(raw_zip, incoming/"raw/gffd_raw", incoming/"receipts/gffd_raw.json")
    rows = parse_het(incoming/"raw/het_v5", root)+parse_gffd(incoming/"raw/gffd_raw", root)
    rows.sort(key=lambda row: row["sample_id"])
    print(f"Inspecting {len(rows)} sample records...", flush=True)
    images = inspect(rows, root)
    noise_pairs, het_groups = collapse_noise_variants(rows, images)
    overlaps = deduplicate_and_check_v1(rows, root)
    for row in rows:
        row["review_flags"] = ";".join(sorted(set(row.pop("_flags"))))
    candidates = [row for row in rows if row["selection_status"] == "candidate"]
    fields = (*FIELDS, *EXTRA_FIELDS)
    write_csv(processed/"manifest.csv", rows, fields)
    write_csv(processed/"training_candidates.csv", candidates, fields)
    write_csv(processed/"excluded_samples.csv", (r for r in rows if r["selection_status"] != "candidate"), fields)
    write_csv(processed/"auxiliary_samples.csv", (r for r in rows if not r["label"]), fields)
    write_csv(reports/"source_noise_variant_pairs.csv", noise_pairs, ("first", "second", "dhash_distance", "rgb_mae"))
    write_csv(reports/"exact_v1_overlaps.csv", overlaps, ("new_sample_id", "v1_sample_id", "v1_split", "new_image"))
    per_source = {}
    for source in SOURCES:
        source_rows = [r for r in rows if r["source_id"] == source]
        selected = [r for r in candidates if r["source_id"] == source]
        per_source[source] = {
            "image_files": len({r["image_path"] for r in source_rows}), "annotation_records": len(source_rows),
            "source_label_counts": dict(sorted(Counter(r["source_label"] for r in source_rows).items())),
            "mapped_before_filtering": dict(Counter(r["label"] for r in source_rows if r["label"])),
            "candidate_counts": dict(Counter(r["label"] for r in selected)), "candidate_samples": len(selected),
            "known_subject_count": None,
        }
    report = {
        "sources": per_source, "source_license_declarations": SOURCES,
        "archive_inventory": {"het_v5": het_info, "gffd_raw": gffd_info,
                              "gffd_cropped_augmented": {"used": False, "reason": "derived_images_not_independent_new_data"}},
        "archive_sha256": {"het_v5": sha_file(het_zip), "gffd_download": sha_file(outer_zip), "gffd_raw": sha_file(raw_zip)},
        "image_files": len({r["image_path"] for r in rows}), "sample_records": len(rows),
        "candidate_samples": len(candidates), "candidate_label_counts": dict(Counter(r["label"] for r in candidates)),
        "exclusion_reasons": dict(Counter(reason for row in rows for reason in row["exclusion_reason"].split(";") if reason)),
        "het_visual_family_count": het_groups, "het_noise_variant_pairs": len(noise_pairs),
        "exact_v1_overlap_records": len(overlaps),
        "gffd_source_orientation_counts": dict(Counter(str(r["source_exif_orientation"]) for r in rows if r["source_id"] == "gffd_raw")),
        "intended_usage": "provisional training pool only; no new independent test split created",
        "v1_frozen_artifacts_unchanged": all(sha_file(root/name) == checksum for name, checksum in before.items()),
        "v1_artifact_sha256": before, "classifier_trained_on_incoming": False,
        "limitations": ["Source labels and Genuine/Fake tags are not expert-verified ground truth.",
                        "GFFD has no crying class and no participant/session table; keep its entire source block out of new validation/test partitions.",
                        "Noise families use same filename stem, annotation layout and image similarity; filenames alone are not treated as duplicate evidence.",
                        "Exact content overlap with v1 is screened; resized/cropped overlap and person independence still require further review.",
                        "All new candidates use development_split=train solely as a provisional intake convention. Original source split is preserved separately.",
                        "Auxiliary emotions are preserved outside the four-class candidate pool; they are not relabelled neutral or sad."]}
    if not report["v1_frozen_artifacts_unchanged"]:
        raise AssertionError("A frozen v1 artifact changed during intake")
    save_json(reports/"intake_report.json", report)
    lines = ["YENI FOTOGRAF PAKETI - ILK ENVANTER", "", f"Goruntu dosyasi: {report['image_files']}",
             f"Yuz/goruntu kaydi: {len(rows)}", f"Dort sinif icin aday: {len(candidates)}", "",
             *(f"{label}: {report['candidate_label_counts'].get(label, 0)}" for label in LABELS), "",
             "GFFD'de ayri aglama sinifi yoktur. Etiketler kaynaklardan alinmis, henuz tam gorsel kontrolden gecmemistir.",
             "GFFD'de kisi kodu bulunmuyor; yeni bagimsiz test olusturulmadi.",
             "Eski veri, model ve test sonuclari degistirilmedi. Bu adimda yeni model egitilmedi."]
    (reports/"intake_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"candidate_samples": len(candidates), "labels": report["candidate_label_counts"],
                      "exclusions": report["exclusion_reasons"], "v1_unchanged": True}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
