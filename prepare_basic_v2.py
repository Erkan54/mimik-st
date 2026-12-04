"""Prepare eight-class data with content/lineage grouping and preserved v1 splits."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from basic_v2_common import ALIASES, LABELS, assert_frozen, protected_hashes, read_csv, save_json, sha
from prepare_dataset import FIELDS, Groups, inside_file, rgb_hash, write_csv

EXTRA = ("orientation_policy", "source_exif_orientation", "source_authenticity_label",
         "source_family", "content_family_id", "fixed_split", "force_train", "reuse_bundle", "reuse_index")


def exclude(row, reason):
    row["selection_status"] = "excluded"
    reasons = set(filter(None, row.get("exclusion_reason", "").split(";")))
    row["exclusion_reason"] = ";".join(sorted(reasons | {reason}))


def fresh(source, identifier, path, root, source_label, split=""):
    row = {key: "" for key in (*FIELDS, *EXTRA)}
    label = ALIASES.get(source_label.strip().lower(), "")
    row.update(sample_id=identifier, source_id=source, image_path=path.relative_to(root).as_posix(),
               original_file_name=path.name, source_label=source_label, label=label,
               class_id=LABELS[label] if label else "", original_split=split,
               selection_status="candidate", label_status="source_unreviewed", quality_status="pending",
               review_required=True, review_flags="subject_ids_unavailable;expression_label_unreviewed",
               sample_weight=1.0, orientation_policy="stored_pixels")
    if not label:
        exclude(row, "unmapped_label")
    return row


def lineage(filename):
    return re.sub(r"\.rf\.[0-9a-f]+", "", Path(filename).stem)


def parse_sources(root):
    base = root/"data/basic_v2/raw"
    rows = []
    # Preserve the original benchmark partitions without overwriting its files.
    old_accepted = {r["sample_id"]: r for r in read_csv(root/"data/features/accepted_samples.csv")}
    for original in read_csv(root/"data/processed/manifest.csv"):
        row = {key: "" for key in (*FIELDS, *EXTRA)}
        row.update(original)
        row["fixed_split"] = original["development_split"] if original["development_split"] in ("train", "validation", "test") else ""
        if row["sample_id"] in old_accepted:
            row.update(selection_status="candidate", exclusion_reason="", reuse_bundle="data/features/features.npz",
                       reuse_index=old_accepted[row["sample_id"]]["feature_index"])
        else:
            exclude(row, "v1_not_geometry_accepted_reference_only")
        rows.append(row)

    incoming_accepted = {r["sample_id"]: r for r in read_csv(root/"data/incoming_v2/features/accepted_samples.csv")}
    incoming_rejected = {r["sample_id"] for r in read_csv(root/"data/incoming_v2/features/rejected_samples.csv")}
    held = {r["source_augmentation_family"] for r in read_csv(root/"data/incoming_v2/processed/held_photo_overlap.csv")}
    for original in read_csv(root/"data/incoming_v2/processed/manifest.csv"):
        label = ALIASES.get(original["source_label"].lower(), "")
        if not label:
            continue
        previous_reasons = set(filter(None, original["exclusion_reason"].split(";")))
        if previous_reasons - {"auxiliary_class_not_mapped"}:
            continue
        row = {key: "" for key in (*FIELDS, *EXTRA)}
        row.update({k: v for k, v in original.items() if k in row})
        row.update(label=label, class_id=LABELS[label], selection_status="candidate", exclusion_reason="",
                   fixed_split="", force_train="True", development_split="")
        row["source_family"] = original.get("source_augmentation_family", "")
        if original.get("source_augmentation_family") in held:
            exclude(row, "previously_confirmed_v1_photo_overlap")
        if row["sample_id"] in incoming_rejected:
            exclude(row, "previous_geometry_rejection")
        if row["sample_id"] in incoming_accepted:
            row.update(reuse_bundle="data/incoming_v2/features/features.npz", reuse_index=incoming_accepted[row["sample_id"]]["feature_index"])
        rows.append(row)

    for path in sorted((base/"fer_folder").glob("*/*/*.png")):
        split, category, filename = path.relative_to(base/"fer_folder").parts
        row = fresh("fer_folder", f"fer:{split}:{category}:{filename}", path, root, category, split)
        row.update(declared_license="not_embedded_in_supplied_archive", source_url="user_supplied_archive_19")
        rows.append(row)

    for classes in sorted((base/"emocam").glob("*/_classes.csv")):
        with classes.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, skipinitialspace=True)
            for entry in reader:
                active = [key.strip() for key, value in entry.items() if key.strip() != "filename" and value.strip() == "1"]
                name = entry["filename"].strip()
                row = fresh("emocam", f"emocam:{classes.parent.name}:{name}", inside_file(classes.parent, name), root,
                            active[0] if len(active) == 1 else "ambiguous_onehot", classes.parent.name)
                row.update(source_family="emocam:"+lineage(name), declared_license="CC BY 4.0 (provider declaration)",
                           source_url="https://universe.roboflow.com/tenifayo/emocam")
                row["review_flags"] += ";source_rotated_augmented;effective_resolution_unverified"
                rows.append(row)

    for annotation in sorted((base/"emotion_coco").glob("*/_annotations.coco.json")):
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        categories = {c["id"]: c["name"] for c in data["categories"]}
        images = {i["id"]: i for i in data["images"]}
        annotations_per_image = Counter(a["image_id"] for a in data["annotations"])
        for ann in data["annotations"]:
            image = images[ann["image_id"]]
            name = image["file_name"]
            row = fresh("emotion_coco", f"emotion:{annotation.parent.name}:{ann['id']}", inside_file(annotation.parent, name), root,
                        categories[ann["category_id"]], annotation.parent.name)
            row.update(annotation_path=annotation.relative_to(root).as_posix(), source_image_id=image["id"], source_annotation_id=ann["id"],
                       source_family="emotion_coco:"+lineage(name), declared_license="CC BY 4.0 (provider declaration)",
                       source_url="https://universe.roboflow.com/face-recognition-ixqtg/emotion-detection-cwq4g")
            row["_bbox"] = ann["bbox"]
            row["_declared_size"] = (image["width"], image["height"])
            row["review_flags"] += ";source_crop_rotation_augmented"
            if annotations_per_image[ann["image_id"]] >= 5:
                # Reviewed examples are 4x4 face collages with reused source
                # portraits. Their crop/resize lineage cannot be recovered
                # reliably for a clean holdout, so omit this crowded domain.
                exclude(row, "crowded_or_mosaic_image_outside_camera_domain")
            if row["source_label"] == "Natural":
                row["review_flags"] += ";provisional_Natural_to_neutral_alias"
            rows.append(row)
    return rows


def phash(image):
    grey = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    values = cv2.dct(grey)[:8, :8].ravel()
    value = int.from_bytes(np.packbits(values > np.median(values[1:])).tobytes(), "big")
    return value, grey.astype(np.int16)


def quarantine_overlapping_labels(rows):
    eligible = [r for r in rows if r["selection_status"] == "candidate" and r.get("bbox_width")]
    for i, first in enumerate(eligible):
        ax, ay, aw, ah = [float(first[f"bbox_{k}"]) for k in ("x", "y", "width", "height")]
        for second in eligible[i+1:]:
            if first["label"] == second["label"]:
                continue
            bx, by, bw, bh = [float(second[f"bbox_{k}"]) for k in ("x", "y", "width", "height")]
            intersection = max(0, min(ax+aw, bx+bw)-max(ax, bx))*max(0, min(ay+ah, by+bh)-max(ay, by))
            union = aw*ah+bw*bh-intersection
            if union > 0 and intersection/union >= .65:
                exclude(first, "overlapping_face_conflicting_labels")
                exclude(second, "overlapping_face_conflicting_labels")


def inspect_file(item, root):
    relative, rows = item
    path = root/relative
    try:
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        known = rows[0]
        if known.get("image_sha256") and checksum != known["image_sha256"]:
            raise ValueError("Prepared raw image was modified")
        with Image.open(path) as original:
            stored_size = original.size
            orientation = original.getexif().get(274, 1)
            known_hash = next((r.get("image_pixel_sha256") for r in rows if r.get("image_pixel_sha256")), "")
            if known_hash and max(stored_size) > 1600:
                original.draft("RGB", (512, 512))
            rgb = (ImageOps.exif_transpose(original) if known.get("orientation_policy") == "exif_transpose_unannotated" else original).convert("RGB")
        pixel = known_hash or rgb_hash(rgb)
        perceptual, thumbnail = phash(rgb)
        faces = {}
        for row in rows:
            row.update(width=stored_size[0], height=stored_size[1], image_sha256=checksum,
                       image_pixel_sha256=pixel, source_exif_orientation=orientation)
            if "_declared_size" in row and tuple(row["_declared_size"]) != stored_size:
                exclude(row, "annotation_dimension_mismatch")
            if "_bbox" in row:
                box = row["_bbox"]
                if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) or min(box[2:]) <= 0:
                    exclude(row, "invalid_bbox")
                    continue
                x, y, w, h = box
                left, top, right, bottom = max(0, math.floor(x)), max(0, math.floor(y)), min(rgb.width, math.ceil(x+w)), min(rgb.height, math.ceil(y+h))
                if right <= left or bottom <= top:
                    exclude(row, "bbox_outside_image")
                    continue
                row.update(bbox_x=left, bbox_y=top, bbox_width=right-left, bbox_height=bottom-top)
                crop = rgb.crop((left, top, right, bottom))
                row["face_pixel_sha256"] = rgb_hash(crop)
            elif not row.get("face_pixel_sha256"):
                row["face_pixel_sha256"] = pixel
            if min(stored_size) < 64:
                row["review_flags"] += ";native_low_resolution"
        return relative, {"sha": checksum, "pixel": pixel, "phash": perceptual, "thumb": thumbnail}, rows
    except (OSError, Image.DecompressionBombError):
        for row in rows:
            exclude(row, "unreadable_image")
        return relative, None, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-inspection", action="store_true", help="Reuse decoded pixel metadata after rechecking all raw file hashes")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    base = root/"data/basic_v2"
    if not (base/"reports/archive_inventory.json").exists():
        raise ValueError("Run unpack_basic_v2.py to completion first")
    protected = protected_hashes(root)
    assert_frozen(root, protected)
    rows = parse_sources(root)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample identifiers")
    by_path = defaultdict(list)
    for row in rows:
        by_path[row["image_path"]].append(row)
    print(f"Inspecting {len(by_path)} physical images and {len(rows)} records", flush=True)
    images = {}
    cv2.setNumThreads(1)
    cached_pairs = None
    if args.reuse_inspection:
        previous = {r["sample_id"]: r for r in read_csv(base/"processed/manifest.csv")}
        if set(previous) != {r["sample_id"] for r in rows}:
            raise ValueError("Inspection reuse requires the same raw record identifiers")
        cached_pairs = read_csv(base/"reports/near_photo_pairs.csv")
        metadata = ("width", "height", "bbox_x", "bbox_y", "bbox_width", "bbox_height",
                    "image_sha256", "image_pixel_sha256", "face_pixel_sha256", "source_exif_orientation")
        for row in rows:
            cached = previous[row["sample_id"]]
            for field in metadata:
                row[field] = cached[field]
            for reason in cached["exclusion_reason"].split(";"):
                if reason in ("invalid_bbox", "bbox_outside_image", "unreadable_image", "annotation_dimension_mismatch"):
                    exclude(row, reason)
            if "native_low_resolution" in cached["review_flags"]:
                row["review_flags"] += ";native_low_resolution"
        def recheck(item):
            relative, samples = item
            sample = samples[0]
            if sha(root/relative) != sample["image_sha256"]:
                raise ValueError(f"Cached inspected image changed: {relative}")
            return relative, {"sha": sample["image_sha256"], "pixel": sample["image_pixel_sha256"]}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for relative, info in pool.map(recheck, sorted(by_path.items())):
                images[relative] = info
        print("Raw hashes rechecked; reusing prior pixel inspection and photo-similarity pairs", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for position, (relative, info, _) in enumerate(pool.map(lambda item: inspect_file(item, root), sorted(by_path.items()))):
                if info:
                    images[relative] = info
                if (position+1) % 2000 == 0:
                    print(f"Image integrity: {position+1}/{len(by_path)}", flush=True)
    paths = sorted(by_path)
    for samples in by_path.values():
        quarantine_overlapping_labels(samples)
    positions = {p: i for i, p in enumerate(paths)}
    groups = Groups(len(paths))
    seen, bands = {}, defaultdict(list)
    near_pairs = []
    for path in paths:
        if path not in images:
            continue
        info, index = images[path], positions[path]
        for key in ("sha", "pixel"):
            value = (key, info[key])
            if value in seen:
                groups.join(index, seen[value])
            else:
                seen[value] = index
        # Approximate four-band lookup; strong photo-similarity matches are
        # grouped conservatively, not deleted or interpreted as person identity.
        if cached_pairs is not None:
            continue
        candidates = set()
        for band in range(4):
            candidates.update(bands[(band, (info["phash"] >> (band*16)) & 65535)])
        for other in candidates:
            old = images[paths[other]]
            distance = (info["phash"] ^ old["phash"]).bit_count()
            if distance <= 6:
                mae = float(np.abs(info["thumb"]-old["thumb"]).mean())
                if mae <= 10:
                    groups.join(index, other)
                    near_pairs.append({"first": path, "second": paths[other], "phash_distance": distance, "grey_mae": mae})
        for band in range(4):
            bands[(band, (info["phash"] >> (band*16)) & 65535)].append(index)
    if cached_pairs is not None:
        near_pairs = cached_pairs
        for pair in near_pairs:
            groups.join(positions[pair["first"]], positions[pair["second"]])
    # Declared augmentation lineage is a conservative split family. Filename
    # collisions are not evidence for deleting photos or for participant IDs.
    lineage_lookup = {}
    for row in rows:
        family = row.get("source_family")
        if family:
            index = positions[row["image_path"]]
            key = (row["source_id"], family)
            if key in lineage_lookup:
                groups.join(index, lineage_lookup[key])
            else:
                lineage_lookup[key] = index
    for row in rows:
        row["content_family_id"] = f"content_{groups.find(positions[row['image_path']]):07}"
    # Original session groups and the whole GFFD source are split constraints,
    # separate from the content families used for augmentation weight caps.
    split_constraints = {}
    for row in rows:
        constraint = row.get("group_id") if row["source_id"] in ("faces", "korean_smile", "gffd_raw") else ""
        if constraint:
            key = (row["source_id"], constraint)
            index = positions[row["image_path"]]
            if key in split_constraints:
                groups.join(index, split_constraints[key])
            else:
                split_constraints[key] = index

    buckets = defaultdict(list)
    for row in rows:
        if row.get("face_pixel_sha256") and row.get("label"):
            buckets[row["face_pixel_sha256"]].append(row)
    for bucket in buckets.values():
        labels = {r["label"] for r in bucket}
        if len(labels) > 1:
            for row in bucket:
                exclude(row, "exact_face_conflicting_labels")
        else:
            eligible = [r for r in bucket if r["selection_status"] == "candidate"]
            for row in eligible[1:]:
                row["duplicate_of"] = eligible[0]["sample_id"]
                exclude(row, "exact_face_duplicate")
    components = defaultdict(list)
    for row in rows:
        index = groups.find(positions[row["image_path"]])
        row.update(group_id=f"split_{index:07}", group_basis="content_lineage_and_inherited_constraints")
        components[index].append(row)
    free = []
    conflicts = []
    for component, members in components.items():
        fixed = {r["fixed_split"] for r in members if r.get("fixed_split")}
        force_train = any(r.get("force_train") == "True" for r in members)
        if len(fixed) > 1 or (force_train and fixed & {"validation", "test"}):
            conflicts.append({"component": component, "fixed_splits": sorted(fixed), "rows": len(members)})
            for row in members:
                exclude(row, "conflicting_fixed_split_component")
        elif fixed or force_train:
            split = next(iter(fixed)) if fixed else "train"
            for row in members:
                row["development_split"] = split
        else:
            free.extend(r for r in members if r["selection_status"] == "candidate")
    # A stratified group assignment is a content/lineage holdout, not a claim of
    # unseen participant evaluation. Unavailable subject IDs remain unavailable.
    if free:
        free_groups = defaultdict(list)
        for row in free:
            free_groups[row["group_id"]].append(row)
        population = np.bincount([int(r["class_id"]) for r in free], minlength=8).astype(float)
        population = np.maximum(population, 1)
        order = list(free_groups)
        np.random.default_rng(42).shuffle(order)
        histograms = {g: np.bincount([int(r["class_id"]) for r in free_groups[g]], minlength=8) for g in order}
        order.sort(key=lambda g: -float(np.max(histograms[g]/population)))
        fold_counts = np.zeros((10, 8))
        for group in order:
            counts = histograms[group]
            costs = (((fold_counts+counts)/population)**2-(fold_counts/population)**2).sum(axis=1)
            fold = min(range(10), key=lambda k: (costs[k], fold_counts[k].sum(), k))
            fold_counts[fold] += counts
            split = "test" if fold == 0 else "validation" if fold == 1 else "train"
            for row in free_groups[group]:
                row["development_split"] = split
    candidates = [r for r in rows if r["selection_status"] == "candidate"]
    for row in candidates:
        if row["source_id"] in ("fer_folder", "emocam", "emotion_coco", "het_v5"):
            row["sequence_id"] = row["content_family_id"]+":"+row["label"]
        row["sample_weight"] = 1.0
    fields = (*FIELDS, *EXTRA)
    write_csv(base/"processed/manifest.csv", rows, fields)
    write_csv(base/"processed/candidates.csv", candidates, fields)
    write_csv(base/"reports/near_photo_pairs.csv", near_pairs, ("first", "second", "phash_distance", "grey_mae"))
    counts = {split: dict(Counter(r["label"] for r in candidates if r["development_split"] == split)) for split in ("train", "validation", "test")}
    report = {"physical_images_inspected": len(by_path), "sample_records": len(rows), "candidates": len(candidates),
              "candidate_labels": dict(Counter(r["label"] for r in candidates)), "candidate_splits": counts,
              "sources": dict(Counter(r["source_id"] for r in candidates)),
              "exclusion_reasons": dict(Counter(reason for row in rows for reason in row["exclusion_reason"].split(";") if reason)),
              "near_photo_pairs": len(near_pairs), "fixed_split_conflicts": conflicts,
              "subject_independent": False, "split_semantics": "content/augmentation-family holdout with original v1 splits inherited",
              "license_note": "Provider declarations recorded; raw FER archive contains no embedded license; no claim of commercial rights verification.",
              "limitations": ["Approximate pHash screen does not find every cropped, rotated or relit copy.",
                              "Source labels are not expert-verified; Natural-to-neutral is provisional.",
                              "Crowded/mosaic COCO images with at least five annotations are excluded from the single-person camera corpus.",
                              "Low-resolution originals and upscaled derivatives may yield noisy landmarks.",
                              "Training sources without subject IDs cannot establish unseen-person accuracy."],
              "v1_artifact_sha256": protected, "manifest_sha256": sha(base/"processed/candidates.csv")}
    assert_frozen(root, protected)
    save_json(base/"reports/preparation_report.json", report)
    print(json.dumps({k: report[k] for k in ("candidates", "candidate_splits", "exclusion_reasons")}), flush=True)


if __name__ == "__main__":
    main()
