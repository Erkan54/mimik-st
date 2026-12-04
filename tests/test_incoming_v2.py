import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

import prepare_incoming_v2 as incoming
from prepare_dataset import FIELDS, write_csv


class IncomingPhotoTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def row(self, name, source_label="Happy"):
        row = incoming.record("het_v5", name, self.root/f"{name}.jpg", self.root, source_label)
        row.update(original_split="train", _base="shared_filename", _layout="shared_annotations",
                   face_pixel_sha256=name, image_sha256=f"file:{name}", image_pixel_sha256=f"image:{name}",
                   bbox_x=1, bbox_y=2, bbox_width=30, bbox_height=40)
        return row

    def old_manifest(self, rows=()):
        target = self.root/"data/processed/manifest.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_csv(target, rows, FIELDS)

    def test_stream_extraction_is_repeatable_and_protects_changed_raw_files(self):
        archive = self.root/"photos.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("photos/example.txt", "original")
        raw, receipt = self.root/"raw", self.root/"receipts/files.json"
        first = incoming.stream_extract(archive, raw, receipt)
        self.assertEqual(first, incoming.stream_extract(archive, raw, receipt))
        target = raw/"photos/example.txt"
        target.write_text("modified")
        with self.assertRaisesRegex(ValueError, "modified"):
            incoming.stream_extract(archive, raw, receipt)
        self.assertEqual(target.read_text(), "modified")

    def test_archive_paths_are_validated_before_extraction(self):
        archive = self.root/"unsafe.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("safe.txt", "ok")
            output.writestr("../outside.txt", "escape")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            incoming.stream_extract(archive, self.root/"raw", self.root/"receipt.json")
        self.assertFalse((self.root/"raw/safe.txt").exists())
        self.assertFalse((self.root/"outside.txt").exists())

    def test_mental_state_and_group_labels_are_not_silently_mapped(self):
        for label in ("Depressed", "Stressed", "HappyTogether", "Fear", "Confident"):
            self.assertEqual(incoming.mapped_label(label), "")
        self.assertEqual(incoming.mapped_label("crying"), "crying_face")
        row = incoming.record("gffd_raw", "sample", self.root/"photo.jpg", self.root, "Sad")
        self.assertEqual(row["development_split"], "train")
        self.assertEqual(row["group_id"], "gffd_raw_source_block")
        self.assertEqual(row["orientation_policy"], "exif_transpose_unannotated")

    def test_noise_grouping_requires_layout_and_image_similarity(self):
        rows = [self.row(name) for name in ("a", "b", "c", "d")]
        rows[3]["_layout"] = "different_annotations"
        images = {}
        for row, level in zip(rows, (40, 41, 200, 40)):
            images[row["image_path"]] = {"dhash": 0, "thumbnail": np.full((64, 64, 3), level, np.int16)}
        pairs, count = incoming.collapse_noise_variants(rows, images)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(count, 3)
        self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])
        self.assertEqual(rows[1]["exclusion_reason"], "source_noise_variant")
        self.assertNotEqual(rows[0]["group_id"], rows[2]["group_id"])
        self.assertNotEqual(rows[0]["group_id"], rows[3]["group_id"])

    def test_conflicting_labels_and_old_test_overlap_are_quarantined(self):
        old = {key: "" for key in FIELDS}
        old.update(sample_id="old-test", image_pixel_sha256="same-old-photo", development_split="test")
        self.old_manifest([old])
        rows = [self.row("a"), self.row("b", "Sad"), self.row("c")]
        rows[0]["face_pixel_sha256"] = rows[1]["face_pixel_sha256"] = "conflicting-photo"
        rows[2]["image_pixel_sha256"] = "same-old-photo"
        overlaps = incoming.deduplicate_and_check_v1(rows, self.root)
        self.assertTrue(all(row["selection_status"] == "excluded" for row in rows))
        self.assertIn("conflicting_labels", rows[0]["exclusion_reason"])
        self.assertIn("conflicting_labels", rows[1]["exclusion_reason"])
        self.assertEqual(rows[2]["duplicate_of"], "old-test")
        self.assertEqual(overlaps[0]["v1_split"], "test")


if __name__ == "__main__":
    unittest.main()
