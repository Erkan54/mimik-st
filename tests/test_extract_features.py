import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Object

import numpy as np
from PIL import Image

from extract_features import (build_audit_row, export_results, prepare_rgb, read_candidates,
                              sample_cache_key)
from feature_contract import FEATURE_NAMES, assess_result, coefficients_to_vector, rotation_angles
from prepare_dataset import FIELDS, LABELS, write_csv


def categories(value=0.2):
    return [Object(category_name=name, score=value) for name in FEATURE_NAMES]


def landmarks(box=(0.3, 0.2, 0.7, 0.75)):
    left, top, right, bottom = box
    return [Object(x=x, y=y, z=0.0) for x, y in [(left, top), (right, bottom)]*239]


def result(boxes=((0.3, 0.2, 0.7, 0.75),), values=None):
    return Object(face_landmarks=[landmarks(box) for box in boxes],
                  face_blendshapes=[categories(value) for value in (values or [0.2]*len(boxes))],
                  facial_transformation_matrixes=[np.eye(4) for _ in boxes])


class FeatureContractTests(unittest.TestCase):
    def test_named_mapping_is_independent_of_category_list_order(self):
        expected = np.arange(52, dtype=np.float32)/52
        shuffled = [Object(category_name=name, score=float(expected[i])) for i, name in enumerate(FEATURE_NAMES)]
        shuffled.reverse()
        actual = coefficients_to_vector(shuffled)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, expected)

    def test_missing_duplicate_and_unknown_names_fail_instead_of_shifting_columns(self):
        variants = [categories()[:-1], categories()+[categories()[0]],
                    categories()[:-1]+[Object(category_name="unexpected", score=0.2)]]
        for items in variants:
            with self.subTest(length=len(items)), self.assertRaises(ValueError):
                coefficients_to_vector(items)

    def test_invalid_scores_are_not_silently_clipped(self):
        for bad in (float("nan"), float("inf"), -0.01, 1.01):
            items = categories()
            items[0].score = bad
            with self.subTest(score=bad), self.assertRaises(ValueError):
                coefficients_to_vector(items)

    def test_single_front_face_is_accepted(self):
        info, vector = assess_result(result(), 224, 224)
        self.assertEqual(info["status"], "accepted")
        self.assertEqual(info["reasons"], [])
        self.assertEqual(vector.shape, (52,))

    def test_no_face_is_rejected(self):
        info, vector = assess_result(result(boxes=()), 224, 224)
        self.assertIn("no_face", info["reasons"])
        self.assertIsNone(vector)

    def test_two_similar_size_faces_are_ambiguous(self):
        info, _ = assess_result(result(boxes=((0.1, 0.2, 0.4, 0.7), (0.55, 0.2, 0.85, 0.7))), 640, 480)
        self.assertIn("multiple_ambiguous_faces", info["reasons"])
        self.assertEqual(info["status"], "rejected")

    def test_small_background_face_does_not_select_the_wrong_coefficients(self):
        info, vector = assess_result(result(boxes=((0.05, 0.05, 0.12, 0.12), (0.3, 0.2, 0.7, 0.75)), values=[0.1, 0.8]), 224, 224)
        self.assertEqual(info["status"], "accepted")
        self.assertEqual(info["selected_face_index"], 1)
        self.assertIn("small_background_face_ignored", info["warnings"])
        np.testing.assert_array_equal(vector, np.full(52, 0.8, dtype=np.float32))

    def test_small_and_border_cut_faces_are_rejected(self):
        small, _ = assess_result(result(boxes=((0.45, 0.4, 0.55, 0.55),)), 224, 224)
        border, _ = assess_result(result(boxes=((-0.02, 0.1, 0.6, 0.8),)), 224, 224)
        self.assertIn("face_too_small", small["reasons"])
        self.assertIn("face_crosses_frame_margin", border["reasons"])

    def test_yaw_rotation_and_invalid_transform(self):
        transformed = result()
        angle = np.radians(45)
        matrix = np.array([[np.cos(angle), 0, np.sin(angle), 0], [0, 1, 0, 0],
                           [-np.sin(angle), 0, np.cos(angle), 0], [0, 0, 0, 1]])
        transformed.facial_transformation_matrixes[0] = matrix
        self.assertAlmostEqual(rotation_angles(matrix)["yaw_degrees"], 45)
        info, _ = assess_result(transformed, 224, 224)
        self.assertIn("excessive_yaw", info["reasons"])
        with self.assertRaises(ValueError):
            rotation_angles(np.zeros((4, 4)))

    def test_closed_eyes_are_not_an_automatic_quality_failure(self):
        sample = result()
        for category in sample.face_blendshapes[0]:
            if category.category_name.startswith("eyeBlink"):
                category.score = 1.0
        info, _ = assess_result(sample, 224, 224)
        self.assertEqual(info["status"], "accepted")


class FeatureExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def row(self, identifier="sample"):
        row = {key: "" for key in FIELDS}
        row.update(sample_id=identifier, source_id="korean_smile", source_label="non_smile",
                   label="neutral", class_id="0", image_path=f"{identifier}.png",
                   width="80", height="60", image_sha256="placeholder",
                   image_pixel_sha256=identifier, face_pixel_sha256=identifier,
                   group_id="session_group", session_id="session", sequence_id="sequence",
                   label_status="source_unreviewed", selection_status="candidate",
                   development_split="train", sample_weight="0.2", review_required="True")
        return row

    def test_context_crop_is_rgb_unmirrored_and_integrity_checked(self):
        row = self.row()
        row.update(bbox_x="10", bbox_y="10", bbox_width="20", bbox_height="20")
        Image.new("RGB", (80, 60), (255, 0, 0)).save(self.root/row["image_path"])
        row["image_sha256"] = hashlib.sha256((self.root/row["image_path"]).read_bytes()).hexdigest()
        rgb, info = prepare_rgb(row, self.root)
        self.assertEqual(rgb.shape, (28, 28, 3))
        self.assertEqual((info["roi_left"], info["roi_top"], info["roi_right"], info["roi_bottom"]), (6, 6, 34, 34))
        np.testing.assert_array_equal(rgb[0, 0], [255, 0, 0])
        Image.new("RGB", (80, 60), (0, 0, 255)).save(self.root/row["image_path"])
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare_rgb(row, self.root)

    def test_manifest_rejects_wrong_class_ids_and_split_leakage(self):
        path = self.root/"manifest.csv"
        row = self.row()
        row["class_id"] = "3"
        write_csv(path, [row], FIELDS)
        with self.assertRaisesRegex(ValueError, "class ID"):
            read_candidates(path)
        row["class_id"] = "0"
        other = self.row("other")
        other["development_split"] = "test"
        write_csv(path, [row, other], FIELDS)
        with self.assertRaisesRegex(AssertionError, "leakage"):
            read_candidates(path)

    def test_asymmetric_input_is_not_horizontally_mirrored(self):
        row = self.row()
        image = Image.new("RGB", (80, 60), (255, 0, 0))
        image.paste(Image.new("RGB", (40, 60), (0, 0, 255)), (40, 0))
        image.save(self.root/row["image_path"])
        row["image_sha256"] = hashlib.sha256((self.root/row["image_path"]).read_bytes()).hexdigest()
        rgb, _ = prepare_rgb(row, self.root)
        np.testing.assert_array_equal(rgb[30, 0], [255, 0, 0])
        np.testing.assert_array_equal(rgb[30, -1], [0, 0, 255])

    def test_exif_rotation_requires_review_instead_of_misaligning_coco_boxes(self):
        row = self.row()
        row["image_path"] = "rotated.jpg"
        image = Image.new("RGB", (80, 60), (255, 0, 0))
        exif = image.getexif()
        exif[274] = 6
        image.save(self.root/row["image_path"], exif=exif)
        row["image_sha256"] = hashlib.sha256((self.root/row["image_path"]).read_bytes()).hexdigest()
        rgb, info = prepare_rgb(row, self.root)
        self.assertIsNone(rgb)
        self.assertIn("exif_orientation_requires_review", info["reasons"])

    def test_cache_key_tracks_image_crop_and_runtime_contract(self):
        row = self.row()
        first = sample_cache_key(row, "configuration-a")
        row["bbox_x"] = "1"
        self.assertNotEqual(first, sample_cache_key(row, "configuration-a"))
        self.assertNotEqual(sample_cache_key(row, "configuration-a"), sample_cache_key(row, "configuration-b"))

    def test_explicit_unannotated_exif_policy_orients_pixels_without_changing_source(self):
        row = self.row()
        row.update(image_path="oriented.jpg", orientation_policy="exif_transpose_unannotated")
        image = Image.new("RGB", (80, 60), (255, 0, 0))
        exif = image.getexif()
        exif[274] = 6
        path = self.root/row["image_path"]
        image.save(path, exif=exif)
        row["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        before = path.read_bytes()
        rgb, info = prepare_rgb(row, self.root)
        self.assertEqual(rgb.shape, (80, 60, 3))
        self.assertEqual(info["source_exif_orientation"], 6)
        self.assertEqual(info["input_orientation_action"], "exif_transpose")
        self.assertEqual(path.read_bytes(), before)
        without_policy = dict(row)
        without_policy.pop("orientation_policy")
        self.assertNotEqual(sample_cache_key(row, "config"), sample_cache_key(without_policy, "config"))

    def test_exif_policy_cannot_silently_rotate_annotated_boxes(self):
        row = self.row()
        row.update(image_path="boxed.jpg", orientation_policy="exif_transpose_unannotated",
                   bbox_x="5", bbox_y="5", bbox_width="20", bbox_height="20")
        image = Image.new("RGB", (80, 60), (255, 0, 0))
        exif = image.getexif()
        exif[274] = 6
        path = self.root/row["image_path"]
        image.save(path, exif=exif)
        row["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "unannotated"):
            prepare_rgb(row, self.root)

    def test_npz_audit_alignment_raw_values_and_post_filter_sequence_weights(self):
        source = [self.row(f"frame{i}") for i in range(4)]
        audits, vectors = [], []
        for index, row in enumerate(source):
            info = {"status": "rejected" if index == 1 else "accepted",
                    "reasons": ["no_face"] if index == 1 else [], "warnings": [],
                    "detected_face_count": 0 if index == 1 else 1, "inference_ms": 10.0}
            audits.append(build_audit_row(row, info, False))
            if index != 1:
                vectors.append([0.25+index/10]*52)
        report = export_results(self.root, self.root, source, audits, vectors,
                                {"configuration_sha256": "test"},
                                {"input_manifest_sha256": "manifest", "full_input_processed": True})
        with np.load(self.root/"features.npz", allow_pickle=False) as data:
            self.assertEqual(data["X"].shape, (3, 52))
            self.assertEqual(data["X"].dtype, np.float32)
            self.assertEqual(data["sample_id"].tolist(), ["frame0", "frame2", "frame3"])
            np.testing.assert_allclose(data["X"][:, 0], [0.25, 0.45, 0.55])
            np.testing.assert_allclose(data["sample_weight"], [1/3]*3)
            self.assertTrue(all(data[key].dtype.kind != "O" for key in data.files))
        self.assertEqual([r["feature_index"] for r in audits], [0, "", 1, 2])
        self.assertEqual(report["accepted_samples"], 3)
        self.assertEqual(report["rejected_samples"], 1)
        self.assertFalse(report["classifier_trained"])


if __name__ == "__main__":
    unittest.main()
