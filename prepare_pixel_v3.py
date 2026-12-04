"""Build a grayscale pixel corpus, preserving holdouts and grouping duplicates."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import threading
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import pillow_heif

from basic_v2_common import ALIASES, LABELS, read_csv, save_json, sha, assert_frozen, protected_hashes
from prepare_dataset import Groups, rgb_hash, write_csv

SIZE = 128
_state = threading.local()
FER_LABELS = {0: "anger", 1: "disgust", 2: "fear", 3: "smile", 4: "sad_face", 5: "surprise", 6: "neutral"}
HARD_REASONS = {"masked_class_out_of_scope", "reviewed_visual_duplicate", "annotation_image_size_mismatch",
                "not_in_current_labels", "exact_face_conflicting_labels", "overlapping_face_conflicting_labels",
                "crowded_or_mosaic_image_outside_camera_domain", "annotation_dimension_mismatch", "invalid_bbox",
                "bbox_outside_image", "unreadable_image", "previously_confirmed_v1_photo_overlap", "conflicting_fixed_split_component"}


def canonical_phash(grey):
    small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].ravel()
    value = int.from_bytes(np.packbits(dct > np.median(dct[1:])).tobytes(), "big")
    return value, small.astype(np.int16)


def square_face(image, bbox=None, padding=.18):
    if bbox is None:
        return ImageOps.fit(image, (SIZE, SIZE), method=Image.Resampling.LANCZOS)
    x, y, width, height = bbox
    side = max(width, height)*(1+2*padding)
    cx, cy = x+width/2, y+height/2
    left, top = max(0, math.floor(cx-side/2)), max(0, math.floor(cy-side/2))
    right, bottom = min(image.width, math.ceil(cx+side/2)), min(image.height, math.ceil(cy+side/2))
    if right <= left or bottom <= top:
        raise ValueError("Empty face crop")
    return ImageOps.fit(image.crop((left, top, right, bottom)), (SIZE, SIZE), method=Image.Resampling.LANCZOS)


def worker(row):
    root = _state.root
    try:
        if "_pixels" in row:
            image = Image.fromarray(row.pop("_pixels"), mode="L").convert("RGB")
            native = (48, 48)
        else:
            path = root/row["image_path"]
            with Image.open(path) as raw:
                native = raw.size
                if row.get("orientation_policy") == "exif_transpose_unannotated" or row["source_id"] == "phone_faces":
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                else:
                    if raw.getexif().get(274, 1) not in (0, 1):
                        return row, None, "orientation_requires_review"
                    image = raw.convert("RGB")
        bbox = None
        if row.get("bbox_width"):
            bbox = [float(row[f"bbox_{k}"]) for k in ("x", "y", "width", "height")]
        elif row["source_id"] in ("gffd_raw", "phone_faces"):
            # Detection crops the face but does not require 478 valid landmarks;
            # native FER 48x48 inputs bypass this path entirely.
            preview = ImageOps.contain(image, (640, 640))
            detected = _state.detector.process(np.asarray(preview))
            if detected.detections:
                detections = sorted(detected.detections, key=lambda d: -(d.location_data.relative_bounding_box.width*d.location_data.relative_bounding_box.height))
                box = detections[0].location_data.relative_bounding_box
                bbox = (box.xmin*image.width, box.ymin*image.height, box.width*image.width, box.height*image.height)
            elif max(native) > 256:
                return row, None, "no_face_in_unannotated_large_image"
        grey = np.asarray(square_face(image, bbox).convert("L"), dtype=np.uint8)
        if float(grey.std()) < 5:
            return row, None, "blank_or_low_contrast"
        row["native_width"], row["native_height"] = native
        row["pixel_sha256"] = hashlib.sha256(grey.tobytes()).hexdigest()
        return row, grey, ""
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return row, None, "image_decode_or_crop_failure"


def initialize(root):
    import mediapipe as mp
    pillow_heif.register_heif_opener()
    cv2.setNumThreads(1)
    _state.root = Path(root)
    _state.detector = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=.5)


def main():
    root = Path(__file__).resolve().parent
    base = root/"data/pixel_v3"
    if not (base/"reports/new_archive_inventory.json").exists():
        raise ValueError("Run unpack_pixel_v3.py first")
    protected = protected_hashes(root)
    assert_frozen(root, protected)
    old = read_csv(root/"data/basic_v2/processed/manifest.csv")
    accepted = {r["sample_id"] for r in read_csv(root/"data/basic_v2/features/accepted_samples.csv")}
    group_splits = defaultdict(set)
    pixel_to_group = {}
    for row in old:
        if row["development_split"] in ("train", "validation", "test"):
            group_splits[row["group_id"]].add(row["development_split"])
        if row.get("image_pixel_sha256"):
            pixel_to_group[row["image_pixel_sha256"]] = row["group_id"]
    rows, excluded = [], Counter()
    for original in old:
        label = original.get("label", "")
        if label not in LABELS:
            continue
        if set(original["exclusion_reason"].split(";")) & HARD_REASONS:
            excluded["legacy_label_or_content_quarantine"] += 1
            continue
        if original["source_id"] == "fer_folder":
            continue  # The canonical FER CSV contains the originals, including low-resolution rejects.
        if original["source_id"] == "emocam" and original["original_split"] == "train" and original["sample_id"] not in accepted:
            excluded["unresolved_rotated_emocam_training_derivative"] += 1
            continue
        if "exact_face_duplicate" in original["exclusion_reason"] and original["sample_id"] not in accepted:
            continue
        row = {k: original.get(k, "") for k in ("sample_id", "source_id", "image_path", "label", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "orientation_policy")}
        row.update(class_id=LABELS[label], legacy_group=original["group_id"], source_usage=original["original_split"],
                   reserved_split="test" if "test" in group_splits[original["group_id"]] else "validation" if "validation" in group_splits[original["group_id"]] else "train",
                   common_v2=original["sample_id"] in accepted, training_source_block=original["source_id"] in ("gffd_raw", "het_v5"))
        rows.append(row)
    csv_path = base/"raw/fer_csv/fer2013.csv"
    fer_originals = []
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for index, record in enumerate(csv.DictReader(handle)):
            pixels = np.fromstring(record["pixels"], sep=" ", dtype=np.uint8)
            if pixels.shape != (2304,):
                raise ValueError("Invalid FER pixel row")
            pixels = pixels.reshape(48, 48)
            image = Image.fromarray(pixels).convert("RGB")
            content = rgb_hash(image)
            legacy_group = pixel_to_group.get(content, "")
            usage = record["Usage"]
            splits = set(group_splits.get(legacy_group, set()))
            # Keep both the official source holdouts and all prior benchmark
            # holdouts outside training. Test membership takes precedence.
            if usage == "PrivateTest":
                splits.add("test")
            elif usage == "PublicTest":
                splits.add("validation")
            split = "test" if "test" in splits else "validation" if "validation" in splits else "train"
            row = {"sample_id": f"fer_csv:{index}", "source_id": "fer_csv", "image_path": csv_path.relative_to(root).as_posix(),
                   "origin_row": index, "label": FER_LABELS[int(record["emotion"])], "class_id": LABELS[FER_LABELS[int(record["emotion"])]] ,
                   "source_usage": usage, "legacy_group": legacy_group, "reserved_split": split,
                   "common_v2": False, "training_source_block": False, "_pixels": pixels}
            rows.append(row)
            fer_originals.append((row["label"], pixels))
    # The JPEG archive contains two mirrored directory trees. Check bytes and
    # decoded pixels, retaining only genuinely unmatched photos.
    jpeg_audit = Counter()
    with zipfile.ZipFile(root/"archive (23).zip") as archive:
        seen_bytes = set()
        for item in archive.infolist():
            if item.is_dir() or not item.filename.lower().endswith(".jpg"):
                continue
            raw = archive.read(item)
            checksum = hashlib.sha256(raw).digest()
            if checksum in seen_bytes:
                jpeg_audit["byte_duplicate"] += 1
                continue
            seen_bytes.add(checksum)
            parts = item.filename.split("/")
            label = ALIASES.get(parts[-2].lower(), "")
            try:
                index = int(Path(item.filename).stem)
            except ValueError:
                index = -1
            with Image.open(io.BytesIO(raw)) as image:
                pixels = np.asarray(image.convert("L").resize((48, 48)), dtype=np.int16)
            if 0 <= index < len(fer_originals):
                original_label, original_pixels = fer_originals[index]
                if float(np.abs(pixels-original_pixels.astype(np.int16)).mean()) <= 8:
                    jpeg_audit["fer_csv_derivative"] += 1
                    if label != original_label:
                        jpeg_audit["derivative_label_conflict"] += 1
                    continue
            if label:
                target = base/"raw/fer_jpeg_unmatched"/(checksum.hex()+".jpg")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(raw)
                rows.append({"sample_id": "fer_jpeg:"+checksum.hex(), "source_id": "fer_jpeg", "image_path": target.relative_to(root).as_posix(),
                             "label": label, "class_id": LABELS[label], "legacy_group": "", "reserved_split": "train",
                             "common_v2": False, "training_source_block": True})
                jpeg_audit["unmatched_retained_train_only"] += 1
    phone_root = base/"raw/phone_faces/Emotion Detection Dataset/emotion_dataset"
    for path in sorted(phone_root.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".heic", ".png"):
            continue
        label = ALIASES.get(path.parent.name.lower())
        if label:
            rows.append({"sample_id": "phone:"+path.relative_to(phone_root).as_posix(), "source_id": "phone_faces", "image_path": path.relative_to(root).as_posix(),
                         "label": label, "class_id": LABELS[label], "legacy_group": "", "reserved_split": "train",
                         "common_v2": False, "training_source_block": True})
    print(f"Pixel candidates={len(rows)}; JPEG audit={dict(jpeg_audit)}", flush=True)
    processed, images = [], []
    with ThreadPoolExecutor(max_workers=6, initializer=initialize, initargs=(str(root),)) as pool:
        for count, (row, grey, reason) in enumerate(pool.map(worker, rows)):
            if reason:
                excluded[reason] += 1
            else:
                processed.append(row)
                images.append(grey)
            if (count+1) % 3000 == 0:
                print(f"Pixels prepared {count+1}/{len(rows)}; usable={len(images)}", flush=True)
    del rows
    groups = Groups(len(processed))
    exact, bands, grey_hashes, smalls = {}, defaultdict(list), [], []
    for index, (row, image) in enumerate(zip(processed, images)):
        pixel = row["pixel_sha256"]
        if pixel in exact:
            groups.join(index, exact[pixel])
        else:
            exact[pixel] = index
        ph, small = canonical_phash(image)
        grey_hashes.append(ph)
        smalls.append(small)
        matches = set()
        for band in range(4):
            matches.update(bands[(band, (ph >> (16*band)) & 65535)])
        for previous in matches:
            if (ph ^ grey_hashes[previous]).bit_count() <= 4 and float(np.abs(small-smalls[previous]).mean()) <= 5:
                groups.join(index, previous)
        for band in range(4):
            bands[(band, (ph >> (16*band)) & 65535)].append(index)
    visual_family = [groups.find(i) for i in range(len(processed))]
    legacy = {}
    source_blocks = {}
    for i, row in enumerate(processed):
        if row.get("legacy_group"):
            key = row["legacy_group"]
            if key in legacy:
                groups.join(i, legacy[key])
            else:
                legacy[key] = i
        if row["training_source_block"]:
            key = row["source_id"]
            if key in source_blocks:
                groups.join(i, source_blocks[key])
            else:
                source_blocks[key] = i
    split_members = defaultdict(set)
    labels_by_pixel = defaultdict(set)
    for i, row in enumerate(processed):
        split_members[groups.find(i)].add(row["reserved_split"])
        labels_by_pixel[row["pixel_sha256"]].add(row["label"])
    # Favor original benchmark records when a byte-identical crop is repeated;
    # all copies already share the same split component.
    order = sorted(range(len(processed)), key=lambda i: (not processed[i]["common_v2"], processed[i]["source_id"] != "fer_csv", i))
    keep, seen_pixels, representative, aliases = [], {}, {}, []
    for index in order:
        row = processed[index]
        pixel = row["pixel_sha256"]
        if len(labels_by_pixel[pixel]) != 1:
            excluded["pixel_identical_conflicting_labels"] += 1
            continue
        component = groups.find(index)
        splits = split_members[component]
        split = "test" if "test" in splits else "validation" if "validation" in splits else "train"
        row.update(development_split=split, group_id=f"pixel_group_{component}", visual_family=f"visual_{visual_family[index]}")
        if row["training_source_block"] and split != "train":
            excluded["unknown_lineage_source_overlaps_holdout"] += 1
            continue
        if pixel in seen_pixels:
            aliases.append({"sample_id": row["sample_id"], "representative_id": processed[seen_pixels[pixel]]["sample_id"]})
            excluded["pixel_exact_duplicate"] += 1
            continue
        seen_pixels[pixel] = index
        keep.append(index)
    counts = Counter((processed[i]["visual_family"], processed[i]["label"]) for i in keep)
    output = base/"processed"
    output.mkdir(exist_ok=True)
    array = np.lib.format.open_memmap(output/"images.npy", mode="w+", dtype=np.uint8, shape=(len(keep), 1, SIZE, SIZE))
    final = []
    for position, index in enumerate(keep):
        row = processed[index]
        row["pixel_index"] = position
        row["sample_weight"] = 1/counts[(row["visual_family"], row["label"])]
        array[position, 0] = images[index]
        final.append(row)
    array.flush()
    fields = ("sample_id", "source_id", "image_path", "origin_row", "label", "class_id", "source_usage", "development_split", "group_id", "visual_family",
              "pixel_index", "pixel_sha256", "sample_weight", "native_width", "native_height", "common_v2")
    write_csv(output/"manifest.csv", final, fields)
    write_csv(output/"duplicate_aliases.csv", aliases, ("sample_id", "representative_id"))
    report = {"samples": len(final), "pixel_shape": list(array.shape), "labels": LABELS,
              "class_counts": dict(Counter(r["label"] for r in final)), "source_counts": dict(Counter(r["source_id"] for r in final)),
              "splits": {s: dict(Counter(r["label"] for r in final if r["development_split"] == s)) for s in ("train", "validation", "test")},
              "exclusions": dict(excluded), "fer_jpeg_audit": dict(jpeg_audit), "manifest_sha256": sha(output/"manifest.csv"),
              "images_sha256": sha(output/"images.npy"), "subject_independent": False,
              "holdout_policy": "Official FER holdouts plus inherited v2 content holdouts; duplicate graph propagates test before validation before training.",
              "limitations": ["Landmark geometry gates are not used to reject native 48x48 images.", "Photo-similarity grouping is approximate, not biometric participant recognition.",
                              "Phone and GFFD sources without reliable subject/augmentation lineage are training-only.", "Source expression labels remain unreviewed.",
                              "EEG archive excluded; JPEG copies audited against FER CSV; archive license declarations do not establish all downstream rights."],
              "v1_artifact_sha256": protected}
    assert_frozen(root, protected)
    save_json(base/"reports/pixel_preparation.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
