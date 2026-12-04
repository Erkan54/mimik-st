import copy
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

import prepare_dataset as prep


class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def record(self, name, label="smile", source="faces", session=""):
        row = prep.base_record(source, name, self.root/f"{name}.jpg", self.root)
        row.update(label=label, class_id=prep.LABELS[label], source_label=label,
                   image_pixel_sha256=f"image:{name}", face_pixel_sha256=f"face:{name}", session_id=session)
        return row

    def test_archive_traversal_is_rejected_before_any_files_are_written(self):
        archive = self.root/"input.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("safe.txt", "ok")
            z.writestr("../escaped.txt", "bad")
        with self.assertRaises(ValueError):
            prep.extract_archive(archive, self.root/"raw")
        self.assertFalse((self.root/"escaped.txt").exists())
        self.assertFalse((self.root/"raw/safe.txt").exists())

    def test_changed_raw_file_is_not_silently_overwritten(self):
        archive = self.root/"input.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("sample.txt", "original")
        prep.extract_archive(archive, self.root/"raw")
        (self.root/"raw/sample.txt").write_text("edited")
        with self.assertRaises(ValueError):
            prep.extract_archive(archive, self.root/"raw")
        self.assertEqual((self.root/"raw/sample.txt").read_text(), "edited")

    def test_class_mapping_does_not_promote_masks_or_unknown_classes(self):
        self.assertEqual(prep.map_faces_label("face_woman_plain_nomask"), "neutral")
        self.assertEqual(prep.map_faces_label("face_man_crying_nomask"), "crying_face")
        self.assertEqual(prep.map_faces_label("face_man_mask"), "")
        self.assertEqual(prep.map_faces_label("unknown_smile"), "")

    def test_same_content_with_different_labels_is_quarantined(self):
        rows = [self.record("a", "smile"), self.record("b", "sad_face")]
        for row in rows:
            row["face_pixel_sha256"] = "identical"
        prep.group_and_deduplicate(rows)
        self.assertTrue(all(r["selection_status"] == "excluded" for r in rows))
        self.assertTrue(all("conflicting_labels" in r["exclusion_reason"] for r in rows))
        self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])

    def test_exact_duplicates_keep_only_one_candidate(self):
        rows = [self.record("a"), self.record("b")]
        for row in rows:
            row["face_pixel_sha256"] = "same"
        prep.group_and_deduplicate(rows)
        self.assertEqual(rows[0]["selection_status"], "candidate")
        self.assertEqual(rows[1]["duplicate_of"], "a")
        self.assertEqual(rows[1]["exclusion_reason"], "exact_duplicate")

    def test_original_filename_collision_does_not_imply_same_identity(self):
        rows = [self.record("a"), self.record("b")]
        for row in rows:
            row["original_file_name"] = "20222.jpg"
        prep.group_and_deduplicate(rows)
        self.assertNotEqual(rows[0]["group_id"], rows[1]["group_id"])

    def test_multiple_faces_in_one_image_share_a_group_but_keep_labels(self):
        rows = [self.record("a", "smile"), self.record("b", "neutral")]
        rows[1]["image_path"] = rows[0]["image_path"]
        rows[1]["image_pixel_sha256"] = rows[0]["image_pixel_sha256"]
        prep.group_and_deduplicate(rows)
        self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])
        self.assertTrue(all(r["selection_status"] == "candidate" for r in rows))

    def test_session_splits_are_reproducible_and_sequence_weights_are_balanced(self):
        original = []
        for session in range(15):
            for label in ("smile", "neutral"):
                for frame in range(3):
                    row = self.record(f"s{session}_{label}_{frame}", label, "korean_smile", f"session{session}")
                    row["sequence_id"] = f"s{session}_{label}"
                    original.append(row)
        outputs = []
        for _ in range(2):
            rows = copy.deepcopy(original)
            prep.group_and_deduplicate(rows)
            prep.assign_development_splits(rows, trials=60)
            prep.assert_no_leakage(rows)
            outputs.append([r["development_split"] for r in rows])
            self.assertTrue(all(abs(r["sample_weight"]-1/3) < 1e-7 for r in rows))
            self.assertTrue(all(r["label_status"] == "source_unreviewed" for r in rows))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(set(outputs[0]), set(prep.SPLITS))

    def test_leakage_check_rejects_a_split_session(self):
        rows = [self.record("a", session="same"), self.record("b", session="same")]
        rows[0].update(group_id="a", development_split="train")
        rows[1].update(group_id="b", development_split="test")
        with self.assertRaisesRegex(AssertionError, "session_id"):
            prep.assert_no_leakage(rows)

    def test_explicit_visual_review_excludes_variant_without_approving_label(self):
        rows = [self.record("a"), self.record("b")]
        for row in rows:
            row["group_id"] = "same_content_group"
        pairs = [{"sample_a": "a", "sample_b": "b", "action": "pending"}]
        review_path = self.root/"reviews.csv"
        prep.write_csv(review_path, [{"sample_a": "a", "sample_b": "b", "decision": "same_photo_variant"}])
        removed = prep.apply_content_reviews(rows, pairs, review_path)
        self.assertEqual(removed, 1)
        self.assertEqual(rows[1]["exclusion_reason"], "reviewed_visual_duplicate")
        self.assertEqual(rows[1]["duplicate_of"], "a")
        self.assertEqual(rows[0]["label_status"], "source_unreviewed")

    def test_visual_duplicate_review_cannot_silently_resolve_conflicting_labels(self):
        rows = [self.record("a", "smile"), self.record("b", "neutral")]
        for row in rows:
            row["group_id"] = "same"
        review_path = self.root/"reviews.csv"
        prep.write_csv(review_path, [{"sample_a": "a", "sample_b": "b", "decision": "same_photo_variant"}])
        with self.assertRaisesRegex(ValueError, "Different labels"):
            prep.apply_content_reviews(rows, [{"sample_a": "a", "sample_b": "b"}], review_path)

    def test_image_decode_and_invalid_bbox_are_checked(self):
        good = self.record("good")
        good.update(_source_bbox=[-2, -3, 90, 90], _source_size=(80, 80))
        Image.new("RGB", (80, 80), "red").save(self.root/"good.jpg")
        invalid = self.record("invalid")
        invalid["_source_bbox"] = [10, 10, -5, 5]
        Image.new("RGB", (80, 80), "red").save(self.root/"invalid.jpg")
        broken = self.record("broken")
        (self.root/"broken.jpg").write_bytes(b"not an image")
        prep.inspect_images([good, invalid, broken], self.root)
        self.assertEqual(good["bbox_width"], 80)
        self.assertIn("bbox_clipped_to_image", good["_flags"])
        self.assertEqual(good["quality_status"], "file_decodable_face_unverified")
        self.assertEqual(invalid["exclusion_reason"], "invalid_bbox")
        self.assertEqual(broken["exclusion_reason"], "unreadable_image")


if __name__ == "__main__":
    unittest.main()
