"""Audit the supplied FACES COCO and Korean smile archives without training a model.

Original archives and labels are preserved. Development splits protect recording
sessions and matching images, but cannot guarantee unseen people without subject IDs.
Run: python prepare_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

LABELS = {"neutral": 0, "smile": 1, "sad_face": 2, "crying_face": 3}
SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)
SOURCE_INFO = {
    "faces": {
        "url": "https://universe.roboflow.com/siddhants-workspace-q154k/faces-syxvu-a6l03",
        "declared_license": "CC BY 4.0",
        "usage_note": "Archive declaration retained; original photo provenance and product usage not independently verified.",
    },
    "korean_smile": {
        "url": "https://www.kaggle.com/datasets/yangonebin/smile-detection-sequences",
        "declared_license": "CC BY 4.0",
        "usage_note": "Archive README declaration retained; source labels have not been fully visually reviewed.",
    },
}
FIELDS = (
    "sample_id", "source_id", "source_url", "declared_license", "image_path",
    "original_file_name", "annotation_path", "source_image_id", "source_annotation_id",
    "source_label", "label", "class_id", "label_status", "subject_id",
    "session_id", "sequence_id", "frame_index", "source_record_timestamp", "timestamp_ms",
    "original_split", "development_split", "group_id", "group_basis",
    "width", "height", "bbox_x", "bbox_y", "bbox_width", "bbox_height",
    "image_sha256", "image_pixel_sha256", "face_pixel_sha256",
    "quality_status", "selection_status", "exclusion_reason", "duplicate_of",
    "review_required", "review_flags", "sample_weight",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def extract_archive(archive, destination):
    """Validate all paths before writing; never silently replace changed raw files."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        for item in members:
            target = (destination / item.filename.replace("\\", "/")).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP entry: {item.filename}")
        for item in members:
            target = (destination / item.filename.replace("\\", "/")).resolve()
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            data = z.read(item)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha_file(target) != digest(data):
                    raise ValueError(f"Raw file differs from archive; refusing overwrite: {target}")
            else:
                target.write_bytes(data)
        return {
            "archive_name": archive.name, "archive_sha256": sha_file(archive),
            "archive_bytes": archive.stat().st_size,
            "expanded_bytes": sum(i.file_size for i in members),
            "archive_files": sum(not i.is_dir() for i in members),
        }


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def inside_file(directory, value):
    result = (directory / value).resolve()
    if not result.is_relative_to(directory.resolve()):
        raise ValueError(f"Metadata points outside source directory: {value}")
    return result


def map_faces_label(label):
    if label.endswith("_mask"):
        return ""
    for original, mapped in (("plain", "neutral"), ("smile", "smile"),
                             ("sad", "sad_face"), ("crying", "crying_face")):
        if label in (f"face_man_{original}_nomask", f"face_woman_{original}_nomask"):
            return mapped
    return ""


def base_record(source_id, sample_id, path, root):
    row = {field: "" for field in FIELDS}
    row.update(
        sample_id=sample_id, source_id=source_id,
        source_url=SOURCE_INFO[source_id]["url"],
        declared_license=SOURCE_INFO[source_id]["declared_license"],
        image_path=path.relative_to(root).as_posix(),
        label_status="source_unreviewed", quality_status="pending_file_check",
        selection_status="candidate", review_required=True, sample_weight=1.0,
    )
    row["_flags"] = ["subject_id_unavailable", "face_visibility_not_fully_reviewed"]
    return row


def exclude(row, reason):
    row["selection_status"] = "excluded"
    reasons = set(filter(None, row["exclusion_reason"].split(";")))
    reasons.add(reason)
    row["exclusion_reason"] = ";".join(sorted(reasons))


def parse_faces(directory, root):
    rows = []
    represented = set()
    annotations = sorted(directory.glob("*/_annotations.coco.json"))
    if not annotations:
        raise ValueError("FACES archive contains no split/_annotations.coco.json")
    for path in annotations:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        images = {im["id"]: im for im in data["images"]}
        categories = {cat["id"]: cat["name"] for cat in data["categories"]}
        for ann in data["annotations"]:
            im = images[ann["image_id"]]
            image_path = inside_file(path.parent, im["file_name"])
            represented.add(image_path)
            label = categories[ann["category_id"]]
            row = base_record("faces", f"faces:{path.parent.name}:{ann['id']}", image_path, root)
            row.update(
                original_file_name=im.get("extra", {}).get("name", im["file_name"]),
                annotation_path=path.relative_to(root).as_posix(), source_image_id=im["id"],
                source_annotation_id=ann["id"], source_label=label,
                original_split=path.parent.name, label=map_faces_label(label),
            )
            row["_source_bbox"] = ann.get("bbox")
            row["_source_size"] = (im.get("width"), im.get("height"))
            row["_flags"].append("visible_expression_label_needs_review")
            if not row["label"]:
                exclude(row, "masked_class_out_of_scope" if label.endswith("_mask") else "unmapped_class")
            rows.append(row)
    for image_path in sorted(directory.rglob("*.jpg")):
        if image_path.resolve() not in represented:
            row = base_record("faces", f"faces:unannotated:{image_path.relative_to(directory)}", image_path, root)
            row["label_status"] = "unlabelled"
            exclude(row, "no_annotation")
            rows.append(row)
    return rows


def parse_korean(directory, root):
    annotations = directory / "labels.csv"
    sequences = csv_rows(annotations)
    seen_sequences, represented, rows = set(), set(), []
    for sequence in sequences:
        sequence_id, session = sequence["sequence_id"], sequence["session_id"]
        if sequence_id in seen_sequences or not session:
            raise ValueError(f"Duplicate sequence or missing session: {sequence_id}")
        seen_sequences.add(sequence_id)
        for index in range(5):
            image_path = inside_file(directory / "images", sequence[f"frame_{index}"])
            if image_path in represented:
                raise ValueError(f"Frame referenced more than once: {image_path}")
            represented.add(image_path)
            row = base_record("korean_smile", f"korean_smile:{sequence_id}:{index}", image_path, root)
            row.update(
                original_file_name=sequence[f"frame_{index}"],
                annotation_path=annotations.relative_to(root).as_posix(),
                source_label=sequence["label"], label={"non_smile": "neutral", "smile": "smile"}.get(sequence["label"], ""),
                session_id=session, sequence_id=sequence_id, frame_index=index,
                source_record_timestamp=sequence.get("timestamp", ""),
            )
            row["_flags"].append("frame_time_unknown_image_mode_only")
            if not row["label"]:
                exclude(row, "unmapped_class")
            rows.append(row)
    for image_path in sorted(directory.rglob("*.jpg")):
        if image_path.resolve() not in represented:
            row = base_record("korean_smile", f"korean_smile:unlabelled:{image_path.name}", image_path, root)
            row.update(original_file_name=image_path.name, label_status="unlabelled")
            row["_flags"].append("absent_from_current_labels_csv")
            exclude(row, "not_in_current_labels")
            rows.append(row)
    backup = directory / "labels.csv.backup"
    return rows, {
        "labelled_sequences": len(sequences),
        "labelled_sessions": len({s["session_id"] for s in sequences}),
        "backup_sequences_not_used": len(csv_rows(backup)) if backup.exists() else 0,
        "timestamp_note": "CSV timestamps are retained as source metadata, not treated as video frame times.",
    }


def rgb_hash(image):
    return digest(f"{image.width}x{image.height}:RGB:".encode() + image.tobytes())


def dhash(image):
    values = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(values[:, 1:] > values[:, :-1]).tobytes(), "big")


def inspect_images(rows, root):
    by_path = defaultdict(list)
    for row in rows:
        by_path[row["image_path"]].append(row)
    for relative, samples in sorted(by_path.items()):
        try:
            data = (root / relative).read_bytes()
            with Image.open(io.BytesIO(data)) as original:
                original.load()
                # COCO boxes refer to stored pixel coordinates: do not auto-rotate here.
                image = original.convert("RGB")
                exif_orientation = original.getexif().get(274, 1)
            image_digest, pixels = digest(data), rgb_hash(image)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            for row in samples:
                row["quality_status"] = "unreadable_image"
                row["_flags"].append(type(exc).__name__)
                exclude(row, "unreadable_image")
            continue
        for row in samples:
            row.update(width=image.width, height=image.height, image_sha256=image_digest,
                       image_pixel_sha256=pixels, quality_status="file_decodable_face_unverified")
            if exif_orientation != 1:
                row["_flags"].append("exif_orientation_requires_review")
            if row.get("_source_size") and row["_source_size"] != image.size:
                row["_flags"].append("annotation_image_size_mismatch")
                exclude(row, "annotation_image_size_mismatch")
            box = row.get("_source_bbox")
            crop = image
            if row["source_id"] == "faces" and row["label_status"] != "unlabelled":
                if not isinstance(box, list) or len(box) != 4 or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in box) or box[2] <= 0 or box[3] <= 0:
                    exclude(row, "invalid_bbox")
                    row["quality_status"] = "invalid_bbox"
                    continue
                x, y, w, h = box
                bounds = (max(0, math.floor(x)), max(0, math.floor(y)),
                          min(image.width, math.ceil(x + w)), min(image.height, math.ceil(y + h)))
                left, top, right, bottom = bounds
                if right <= left or bottom <= top:
                    exclude(row, "bbox_outside_image")
                    row["quality_status"] = "invalid_bbox"
                    continue
                if x < 0 or y < 0 or x + w > image.width or y + h > image.height:
                    row["_flags"].append("bbox_clipped_to_image")
                row.update(bbox_x=left, bbox_y=top, bbox_width=right-left, bbox_height=bottom-top)
                crop = image.crop(bounds)
                if min(crop.size) < 64:
                    row["_flags"].append("small_annotated_face")
            if row["label_status"] != "unlabelled":
                row["face_pixel_sha256"] = rgb_hash(crop)
            if row["label"]:
                row["class_id"] = LABELS[row["label"]]
            if row["source_id"] == "faces" and row["selection_status"] == "candidate":
                row["_dhash"] = dhash(crop)
                row["_thumbnail"] = np.asarray(crop.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.int16)


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, first, second):
        a, b = self.find(first), self.find(second)
        self.parent[max(a, b)] = min(a, b)


def group_and_deduplicate(rows):
    groups = Groups(len(rows))
    for key in ("image_path", "image_pixel_sha256", "face_pixel_sha256", "session_id"):
        seen = {}
        for index, row in enumerate(rows):
            value = row[key]
            if not value:
                continue
            # Session IDs are source-local; hashes are intentionally cross-source.
            value = (row["source_id"], value) if key == "session_id" else value
            if value in seen:
                groups.join(index, seen[value])
            else:
                seen[value] = index
    exact = defaultdict(list)
    for index, row in enumerate(rows):
        if row["selection_status"] == "candidate" and row["face_pixel_sha256"]:
            exact[row["face_pixel_sha256"]].append(index)
    duplicates = []
    for indexes in exact.values():
        if len(indexes) < 2:
            continue
        conflicting = len({rows[i]["label"] for i in indexes}) > 1
        for position, index in enumerate(indexes):
            row = rows[index]
            duplicates.append({"sample_id": row["sample_id"], "canonical_sample_id": rows[indexes[0]]["sample_id"],
                               "label": row["label"], "conflicting_labels": conflicting})
            if conflicting:
                exclude(row, "identical_content_conflicting_labels")
                row["_flags"].append("conflicting_labels")
            elif position:
                row["duplicate_of"] = rows[indexes[0]]["sample_id"]
                exclude(row, "exact_duplicate")
    near = []
    indexes = [i for i, r in enumerate(rows) if "_dhash" in r]
    for position, first in enumerate(indexes):
        a = rows[first]
        for second in indexes[position+1:]:
            b = rows[second]
            if a["image_path"] == b["image_path"] or a["face_pixel_sha256"] == b["face_pixel_sha256"]:
                continue
            distance = (a["_dhash"] ^ b["_dhash"]).bit_count()
            if distance > 4:
                continue
            mae = float(np.abs(a["_thumbnail"] - b["_thumbnail"]).mean())
            if mae > 8.0:
                continue
            # Suspected matches are grouped conservatively, never auto-deleted.
            groups.join(first, second)
            a["_flags"].append("near_duplicate_review")
            b["_flags"].append("near_duplicate_review")
            near.append({"sample_a": a["sample_id"], "sample_b": b["sample_id"],
                         "dhash_distance": distance, "rgb_mae_64": round(mae, 4),
                         "label_a": a["label"], "label_b": b["label"],
                         "action": "same_development_group_manual_review_required"})
    members = defaultdict(list)
    for index in range(len(rows)):
        members[groups.find(index)].append(index)
    for indexes in members.values():
        sample_ids = sorted(rows[i]["sample_id"] for i in indexes)
        identifier = "group_" + digest("\n".join(sample_ids).encode())[:16]
        has_session = any(rows[i]["session_id"] for i in indexes)
        for i in indexes:
            rows[i]["group_id"] = identifier
            rows[i]["group_basis"] = "recording_session_and_content" if has_session else "image_and_content_similarity"
    return duplicates, near


def apply_content_reviews(rows, near_pairs, review_path):
    """Apply explicit, auditable visual duplicate decisions; do not approve labels."""
    if not review_path.exists():
        return 0
    reviews = csv_rows(review_path)
    by_id = {row["sample_id"]: index for index, row in enumerate(rows)}
    detected = {frozenset((pair["sample_a"], pair["sample_b"])): pair for pair in near_pairs}
    joined = Groups(len(rows))
    reviewed_indexes = set()
    for review in reviews:
        first, second = review["sample_a"], review["sample_b"]
        if review["decision"] != "same_photo_variant" or first == second:
            raise ValueError("Unsupported visual content review decision")
        if first not in by_id or second not in by_id:
            raise ValueError("Visual review refers to a missing sample")
        a, b = rows[by_id[first]], rows[by_id[second]]
        if a["label"] != b["label"] or not a["label"]:
            raise ValueError("Different labels require label review, not duplicate removal")
        pair = detected.get(frozenset((first, second)))
        if pair is None or a["group_id"] != b["group_id"]:
            raise ValueError("Visual review does not match the detected content pair")
        pair["action"] = "visually_confirmed_duplicate_variant"
        pair["reviewer"] = review.get("reviewer", "")
        pair["review_evidence"] = review.get("evidence", "")
        joined.join(by_id[first], by_id[second])
        reviewed_indexes.update((by_id[first], by_id[second]))
    components = defaultdict(list)
    for index in sorted(reviewed_indexes):
        components[joined.find(index)].append(index)
    removed = 0
    for indexes in components.values():
        eligible = sorted((i for i in indexes if rows[i]["selection_status"] == "candidate"), key=lambda i: rows[i]["sample_id"])
        if not eligible:
            continue
        canonical = rows[eligible[0]]["sample_id"]
        for position, index in enumerate(eligible):
            row = rows[index]
            row["_flags"].append("content_duplicate_visually_reviewed")
            if position:
                exclude(row, "reviewed_visual_duplicate")
                row["duplicate_of"] = canonical
                removed += 1
    return removed


def assign_development_splits(rows, seed=42, trials=1200):
    """Search reproducible whole-group assignments, balancing source and class counts."""
    candidates = [r for r in rows if r["selection_status"] == "candidate"]
    if not candidates:
        raise ValueError("No candidates after structural checks")
    by_group = defaultdict(list)
    for row in candidates:
        by_group[row["group_id"]].append(row)
    identifiers = sorted(by_group)
    strata = sorted({(r["source_id"], r["label"]) for r in candidates})
    matrix = np.array([[sum((r["source_id"], r["label"]) == s for r in by_group[g]) for s in strata] for g in identifiers], dtype=float)
    totals = matrix.sum(axis=0)
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        assignment = rng.choices(range(3), weights=RATIOS, k=len(identifiers))
        actual = np.array([matrix[np.array(assignment) == split].sum(axis=0) for split in range(3)])
        fractions = actual / totals
        score = float(np.square(fractions - np.array(RATIOS)[:, None]).sum())
        # Every present source/class stratum should occur in each development split.
        score += 10.0 * int(np.count_nonzero(actual == 0))
        if best is None or score < best[0]:
            best = (score, assignment)
    assigned = dict(zip(identifiers, (SPLITS[i] for i in best[1])))
    sequence_counts = Counter((r["source_id"], r["sequence_id"]) for r in candidates if r["sequence_id"])
    for row in rows:
        row["development_split"] = assigned.get(row["group_id"], "") if row["selection_status"] == "candidate" else "excluded"
        if row["sequence_id"] and row["selection_status"] == "candidate":
            row["sample_weight"] = round(1 / sequence_counts[(row["source_id"], row["sequence_id"])], 8)
    return {"seed": seed, "search_trials": trials, "target_ratios": dict(zip(SPLITS, RATIOS)),
            "balance_score": round(best[0], 8), "candidate_groups": len(identifiers)}


def assert_no_leakage(rows):
    candidates = [r for r in rows if r["selection_status"] == "candidate"]
    for key in ("group_id", "session_id", "image_path", "image_pixel_sha256", "face_pixel_sha256"):
        buckets = defaultdict(set)
        for row in candidates:
            if row[key]:
                value = (row["source_id"], row[key]) if key == "session_id" else row[key]
                buckets[value].add(row["development_split"])
        if any(len(splits) > 1 for splits in buckets.values()):
            raise AssertionError(f"Data leakage by {key}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise AssertionError("Duplicate sample ID")
    for row in candidates:
        if row["label"] not in LABELS or row["development_split"] not in SPLITS:
            raise AssertionError("Unmapped label or split in candidates")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields or (list(rows[0]) if rows else ["sample_id"]))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_contact_sheet(rows, root, output):
    font_path = root / "mimik_kamera/assets/Roboto.ttf"
    font = ImageFont.truetype(str(font_path), 13) if font_path.exists() else ImageFont.load_default()
    items = []
    rng = random.Random(42)
    for source in SOURCE_INFO:
        for label in LABELS:
            available = [r for r in rows if r["source_id"] == source and r["label"] == label and r["selection_status"] == "candidate"]
            items.extend(rng.sample(available, min(6, len(available))))
    width, height, columns = 180, 205, 6
    canvas = Image.new("RGB", (width*columns, height*math.ceil(len(items)/columns)), "#f3f3f3")
    draw = ImageDraw.Draw(canvas)
    index_rows = []
    for index, row in enumerate(items):
        with Image.open(root/row["image_path"]) as image:
            image = image.convert("RGB")
            if row["bbox_width"]:
                x, y, w, h = (row[f"bbox_{key}"] for key in ("x", "y", "width", "height"))
                image = image.crop((x, y, x+w, y+h))
            image = ImageOps.contain(image, (170, 160))
        x, y = index % columns * width, index // columns * height
        canvas.paste(image, (x+(width-image.width)//2, y))
        draw.text((x+5, y+163), f"{index+1} | {row['label']}", font=font, fill="#222222")
        draw.text((x+5, y+183), row["source_id"], font=font, fill="#555555")
        index_rows.append({"sheet_position": index+1, "sample_id": row["sample_id"], "image_path": row["image_path"], "label": row["label"]})
    canvas.save(output, quality=90)
    write_csv(output.with_suffix(".csv"), index_rows)


def build_inventory(root, faces_zip, smile_zip):
    raw, processed, reports = root/"data/raw", root/"data/processed", root/"reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    sources = {}
    for source, archive in (("faces", faces_zip), ("korean_smile", smile_zip)):
        print(f"Checking archive: {archive.name}", flush=True)
        sources[source] = {**SOURCE_INFO[source], **extract_archive(archive, raw/source)}
    rows = parse_faces(raw/"faces", root)
    korean, korean_metadata = parse_korean(raw/"korean_smile", root)
    rows.extend(korean)
    rows.sort(key=lambda row: row["sample_id"])
    print(f"Checking {len(rows)} sample records and image contents...", flush=True)
    inspect_images(rows, root)
    duplicates, near = group_and_deduplicate(rows)
    reviewed_duplicate_count = apply_content_reviews(rows, near, root/"data/reviews/content_reviews.csv")
    split_info = assign_development_splits(rows)
    assert_no_leakage(rows)
    names = defaultdict(list)
    for row in rows:
        if row["source_id"] == "faces":
            names[row["original_file_name"]].append(row)
    collisions = []
    for name, records in sorted(names.items()):
        paths = {r["image_path"] for r in records}
        if len(paths) > 1:
            collisions.append({"original_file_name": name, "distinct_files": len(paths),
                               "source_labels": ";".join(sorted({r["source_label"] for r in records})),
                               "note": "Nonunique original name; not used as identity or duplicate evidence."})
    for row in rows:
        row["review_flags"] = ";".join(sorted(set(row.pop("_flags"))))
    candidates = [r for r in rows if r["selection_status"] == "candidate"]
    excluded = [r for r in rows if r["selection_status"] != "candidate"]
    write_csv(processed/"manifest.csv", rows, FIELDS)
    write_csv(processed/"training_candidates.csv", candidates, FIELDS)
    write_csv(processed/"excluded_samples.csv", excluded, FIELDS)
    priority = lambda r: ("near_duplicate_review" not in r["review_flags"], r["label"] not in ("crying_face", "sad_face"), r["sample_id"])
    write_csv(processed/"review_queue.csv", sorted(candidates, key=priority), FIELDS)
    for split in SPLITS:
        write_csv(processed/"development_splits"/f"{split}.csv", (r for r in candidates if r["development_split"] == split), FIELDS)
    write_csv(reports/"duplicate_groups.csv", duplicates, ("sample_id", "canonical_sample_id", "label", "conflicting_labels"))
    write_csv(reports/"near_duplicate_pairs.csv", near, ("sample_a", "sample_b", "dhash_distance", "rgb_mae_64", "label_a", "label_b", "action", "reviewer", "review_evidence"))
    write_csv(reports/"filename_collisions.csv", collisions, ("original_file_name", "distinct_files", "source_labels", "note"))
    (processed/"labels.json").write_text(json.dumps({"schema_version": 1, "labels": LABELS, "classification_target": "visible_facial_expression"}, indent=2), encoding="utf-8")
    (processed/"sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")
    per_source = {}
    for source in SOURCE_INFO:
        source_rows = [r for r in rows if r["source_id"] == source]
        selected = [r for r in candidates if r["source_id"] == source]
        per_source[source] = {
            "image_files": len({r["image_path"] for r in source_rows}), "sample_records": len(source_rows),
            "source_label_counts": dict(sorted(Counter(r["source_label"] or "unlabelled" for r in source_rows).items())),
            "mapped_counts_before_filtering": dict(sorted(Counter(r["label"] for r in source_rows if r["label"]).items())),
            "candidate_counts": dict(sorted(Counter(r["label"] for r in selected).items())),
            "candidate_samples": len(selected), "excluded_samples": len(source_rows)-len(selected),
            "exclusion_reasons": dict(Counter(reason for r in source_rows for reason in r["exclusion_reason"].split(";") if reason)),
            "known_subject_count": None,
        }
    per_source["korean_smile"].update(korean_metadata)
    split_counts = {s: {label: sum(r["development_split"] == s and r["label"] == label for r in candidates) for label in LABELS} for s in SPLITS}
    inventory = {
        "schema_version": 1, "sample_records": len(rows), "image_files": len({r["image_path"] for r in rows}),
        "candidate_samples": len(candidates), "excluded_samples": len(excluded),
        "candidate_label_counts": dict(sorted(Counter(r["label"] for r in candidates).items())),
        "per_source": per_source, "development_splits": split_counts, "split_configuration": split_info,
        "exact_duplicate_records": sum("exact_duplicate" in r["exclusion_reason"] for r in rows),
        "reviewed_visual_duplicate_records": reviewed_duplicate_count,
        "near_duplicate_pairs_detected": len(near),
        "near_duplicate_pairs_pending_review": sum(p["action"] != "visually_confirmed_duplicate_variant" for p in near),
        "nonunique_original_filename_groups": len(collisions),
        "unreadable_images": len({r["image_path"] for r in rows if r["quality_status"] == "unreadable_image"}),
        "source_labels_fully_reviewed": False, "face_tracking_validated": False, "model_trained": False,
        "checks_passed": ["unique_sample_ids", "mapped_candidate_labels", "whole_group_split", "whole_session_split", "no_exact_image_content_leakage", "no_exact_crop_content_leakage"],
        "limitations": [
            "Candidates have source labels, not fully reviewed ground truth; no production accuracy claim is possible.",
            "Subject IDs are unavailable. Session and content grouping does not guarantee unseen-person testing.",
            "Near-duplicate detection is heuristic and limited to FACES crops; explicit visual content reviews are stored in data/reviews/content_reviews.csv. Other duplicates may remain.",
            "Original FACES split names are retained for provenance; new development splits are not an official benchmark.",
            "Nonunique original filenames are not person IDs and are not sufficient duplicate evidence.",
            "Unlabelled Korean images and labels.csv.backup are not silently promoted into the current labelled dataset.",
            "File decoding and bounding boxes do not verify pose, face visibility, labels, or MediaPipe suitability.",
            "Five-frame sequence positions and CSV record timestamps do not establish real video frame timing.",
        ],
    }
    (reports/"dataset_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    count_rows = [{"source_id": source, "label": label, "candidate_samples": per_source[source]["candidate_counts"].get(label, 0)} for source in SOURCE_INFO for label in LABELS]
    write_csv(reports/"class_counts.csv", count_rows)
    make_contact_sheet(rows, root, reports/"candidate_contact_sheet.jpg")
    summary = [
        "MIMIK - VERI ENVANTERI", "",
        f"Gercek goruntu dosyasi: {inventory['image_files']}",
        f"Yuz/kare kaydi: {len(rows)}", f"Ilk egitim adayi: {len(candidates)}", f"Ayrilan kayit: {len(excluded)}", "",
        *(f"{label}: {inventory['candidate_label_counts'].get(label, 0)}" for label in LABELS), "",
        "Bu sayilar temizlenmis ve onaylanmis egitim ornegi sayisi degildir.",
        "Etiketler kaynaklardan alinmistir. Tum adaylar gorsel inceleme gerektirir.",
        "Kisi kimlikleri yoktur; farkli kisilerde basari henuz olculmemistir.",
        "Oturum, ayni goruntu ve supheli gorsel kopyalar gelistirme bolumleri arasinda ayrilmamistir.",
        "Model egitimi ve kamera uygunlugu testi henuz yapilmamistir.", "",
        "Yeniden hazirlamak icin: python prepare_dataset.py",
    ]
    (reports/"dataset_summary.txt").write_text("\n".join(summary)+"\n", encoding="utf-8")
    print(json.dumps({"candidates": len(candidates), "excluded": len(excluded), "labels": inventory["candidate_label_counts"], "exact_duplicates": inventory["exact_duplicate_records"], "reviewed_visual_duplicates": reviewed_duplicate_count, "near_pairs": len(near), "splits": split_counts}, ensure_ascii=True), flush=True)
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--faces-zip", type=Path, default=Path("FACES.v1i.coco.zip"))
    parser.add_argument("--smile-zip", type=Path, default=Path("archive (18).zip"))
    args = parser.parse_args()
    root = args.root.resolve()
    build_inventory(root, (root/args.faces_zip).resolve(), (root/args.smile_zip).resolve())


if __name__ == "__main__":
    main()
