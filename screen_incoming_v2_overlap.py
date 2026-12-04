"""Screen HET photos for transformed copies of v1 photos, not participant identity.

Local SIFT descriptors and a geometric transform find reuse of the same photograph.
Suspected families are conservatively held outside the feature candidate pool.
This is an extra screen, not a guarantee that every possible overlap is found.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from prepare_dataset import sha_file, write_csv


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        return list(reader), fields


def screen(root):
    incoming = root/"data/incoming_v2"
    rows, fields = read_csv(incoming/"processed/training_candidates.csv")
    old, _ = read_csv(root/"data/processed/manifest.csv")
    # HET contains web photos; exclude the unrelated Korean frame sequences from
    # this targeted scan. Other sources still receive the exact-content screen.
    old_images = defaultdict(list)
    for row in old:
        if row["source_id"] == "faces":
            old_images[row["image_path"]].append(row)
    representatives = {}
    for row in rows:
        if row["source_id"] == "het_v5":
            representatives.setdefault(row["source_augmentation_family"], row)

    cv2.setRNGSeed(42)
    cv2.setNumThreads(2)
    detector = cv2.SIFT_create(nfeatures=900)

    def describe(relative):
        with Image.open(root/relative) as source:
            image = ImageOps.contain(source.convert("RGB"), (640, 640))
        grey = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = detector.detectAndCompute(grey, None)
        points = np.float32([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
        return points, descriptors, image.size

    reference = []
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    for path, samples in sorted(old_images.items()):
        points, descriptors, size = describe(path)
        if descriptors is not None and len(descriptors) >= 2:
            reference.append((path, samples, points, size))
            matcher.add([descriptors])
    matcher.train()
    matches = []
    for position, (family, row) in enumerate(sorted(representatives.items())):
        points, descriptors, size = describe(row["image_path"])
        if descriptors is None or len(descriptors) < 12:
            continue
        votes = defaultdict(list)
        for neighbors in matcher.knnMatch(descriptors, k=2):
            if len(neighbors) == 2 and neighbors[0].distance < 0.70*neighbors[1].distance:
                votes[neighbors[0].imgIdx].append(neighbors[0])
        for index, proposed in votes.items():
            if len(proposed) < 12:
                continue
            path, samples, old_points, _ = reference[index]
            first = np.float32([points[m.queryIdx] for m in proposed])
            second = np.float32([old_points[m.trainIdx] for m in proposed])
            transform, mask = cv2.findHomography(first, second, cv2.RANSAC, 3.0)
            if transform is None or mask is None:
                continue
            inliers = mask.ravel().astype(bool)
            count, ratio = int(inliers.sum()), float(inliers.mean())
            # Require spatial support as well as a consistent pixel transform;
            # matching a few facial landmarks alone is insufficient.
            hull_area = cv2.contourArea(cv2.convexHull(first[inliers])) if count >= 3 else 0
            coverage = hull_area/(size[0]*size[1])
            if count >= 12 and ratio >= .65 and coverage >= .025:
                matches.append({"new_sample_id": row["sample_id"], "new_family": family,
                                "new_image": row["image_path"], "old_image": path,
                                "old_sample_ids": ";".join(s["sample_id"] for s in samples),
                                "old_splits": ";".join(sorted({s["development_split"] for s in samples})),
                                "inlier_matches": count, "inlier_ratio": ratio, "image_coverage": coverage,
                                "action": "hold_family_pending_photo_overlap_review"})
        if (position+1) % 50 == 0:
            print(f"Photograph overlap screen: {position+1}/{len(representatives)} families", flush=True)

    reports = incoming/"reports"
    match_fields = ("new_sample_id", "new_family", "new_image", "old_image", "old_sample_ids", "old_splits",
                    "inlier_matches", "inlier_ratio", "image_coverage", "action")
    write_csv(reports/"transformed_v1_overlap_candidates.csv", matches, match_fields)
    held_families = {m["new_family"] for m in matches}
    held, ready = [], []
    for original in rows:
        row = dict(original)
        if row["source_id"] == "het_v5" and row["source_augmentation_family"] in held_families:
            row["selection_status"] = "excluded"
            row["exclusion_reason"] = "suspected_transformed_photo_overlap_v1"
            row["review_flags"] += ";transformed_photo_overlap_requires_review"
            held.append(row)
        else:
            ready.append(row)
    write_csv(incoming/"processed/feature_candidates.csv", ready, fields)
    write_csv(incoming/"processed/held_photo_overlap.csv", held, fields)
    summary = {"method": "SIFT descriptor ratio test and RANSAC photograph homography; no face identity inference",
               "reference_source": "v1 faces photos, including excluded records",
               "checked_new_photo_families": len(representatives), "reference_photos": len(reference),
               "suspected_pairs": len(matches), "held_families": len(held_families), "held_samples": len(held),
               "ready_samples": len(ready), "ready_labels": dict(Counter(r["label"] for r in ready)),
               "held_labels": dict(Counter(r["label"] for r in held)),
               "input_manifest_sha256": sha_file(incoming/"processed/training_candidates.csv"),
               "output_manifest_sha256": sha_file(incoming/"processed/feature_candidates.csv"),
               "limitations": ["Conservative candidate screen, not exhaustive photo deduplication or participant separation.",
                               "Only HET-to-v1-FACES transformed copies are screened; all sources received exact hash checks.",
                               "All remaining source expression labels still require review; Genuine/Fake tags are not model targets."]}
    (reports/"overlap_screen_report.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")

    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    # Save manageable review pages, with both full photos to check background,
    # crop and texture reuse without making participant identity claims.
    for page in range((len(matches)+11)//12):
        selected = matches[page*12:(page+1)*12]
        canvas = Image.new("RGB", (1200, ((len(selected)+1)//2)*235), "white")
        draw = ImageDraw.Draw(canvas)
        for index, match in enumerate(selected):
            x, y = index % 2*600, index//2*235
            for column, key in enumerate(("new_image", "old_image")):
                with Image.open(root/match[key]) as source:
                    image = ImageOps.contain(source.convert("RGB"), (290, 190))
                canvas.paste(image, (x+column*300+(290-image.width)//2, y))
            draw.text((x+4, y+193), match["new_sample_id"]+" | "+match["old_sample_ids"][:43], font=font, fill="black")
            draw.text((x+4, y+212), f"{match['inlier_matches']} matching photo points | {match['old_splits']}", font=font, fill="black")
        canvas.save(reports/f"photo_overlap_review_{page+1:02d}.jpg", quality=92)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    screen(Path(__file__).resolve().parent)
