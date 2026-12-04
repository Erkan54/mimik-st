import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from basic_v2_common import ALIASES

try:
    from prepare_basic_v2 import fresh, inspect_file, quarantine_overlapping_labels
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Feature environment required: {error}")


class EightClassPreparationTests(unittest.TestCase):
    def test_folder_adjectives_map_to_the_intended_basic_class(self):
        self.assertEqual(ALIASES["fearful"], "fear")
        self.assertEqual(ALIASES["disgusted"], "disgust")
        self.assertEqual(ALIASES["surprised"], "surprise")
        self.assertNotIn("depressed", ALIASES)

    def test_box_clipping_keeps_stored_pixels_and_valid_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/"photo.png"
            Image.new("RGB", (80, 60), (70, 130, 190)).save(path)
            before = path.read_bytes()
            row = fresh("emotion_coco", "sample", path, root, "Natural", "train")
            row["_bbox"] = [-5, -5, 45, 45]
            _, _, rows = inspect_file(("photo.png", [row]), root)
            self.assertEqual(row["label"], "neutral")
            self.assertEqual((row["bbox_x"], row["bbox_y"], row["bbox_width"], row["bbox_height"]), (0, 0, 40, 40))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(row["image_sha256"], hashlib.sha256(before).hexdigest())

    def test_changed_prepared_source_fails_instead_of_relabelling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/"photo.png"
            Image.new("RGB", (48, 48)).save(path)
            row = fresh("fer_folder", "sample", path, root, "angry", "train")
            row["image_sha256"] = "unexpected"
            with self.assertRaisesRegex(ValueError, "modified"):
                inspect_file(("photo.png", [row]), root)

    def test_overlapping_different_emotion_boxes_are_both_quarantined(self):
        root = Path.cwd()
        first = fresh("emotion_coco", "a", root/"a.jpg", root, "Happy")
        second = fresh("emotion_coco", "b", root/"a.jpg", root, "Sad")
        third = fresh("emotion_coco", "c", root/"a.jpg", root, "Happy")
        for row in (first, second, third):
            row.update(bbox_x=0, bbox_y=0, bbox_width=100, bbox_height=100)
        quarantine_overlapping_labels([first, second, third])
        self.assertTrue(all(r["selection_status"] == "excluded" for r in (first, second, third)))
