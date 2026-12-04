import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import numpy as np

try:
    from PySide6.QtWidgets import QApplication
    from mimik_studio import StudioWindow
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Studio environment required: {error}")


class StudioUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = StudioWindow(preview=True)
        self.addCleanup(self.window.close)

    def test_all_forty_profiles_select_their_own_scenario(self):
        self.assertEqual(self.window.target.count(), 40)
        for p in self.window.profiles:
            self.window.choose_profile(p["id"])
            self.assertEqual(self.window.current_id, p["id"])
            self.assertEqual(self.window.scene_title.text(), p["scenario"]["title"])
        self.assertEqual(self.window.pages.count(), 4)

    def test_no_camera_does_not_enable_scoring_controls(self):
        self.assertIsNone(self.window.worker)
        self.assertFalse(self.window.start_button.isEnabled())
        self.assertFalse(self.window.reference_button.isEnabled())

    def test_face_loss_clears_old_score_and_class_probabilities(self):
        self.window.score.setText("95 / 100")
        self.window.class_bars[0][0].setValue(99)
        self.window.on_frame({"rgb": np.zeros((120, 160, 3), np.uint8), "landmarks": [], "fps": 25., "note": "Yüz yok",
                "model_label": "Test", "calibrating": False, "referencing": False, "calibrated": True,
                "valid": False, "prediction": None, "rules": None, "selected": self.window.current_id,
                "hold_seconds": 0., "phase": None})
        self.assertEqual(self.window.score.text(), "—")
        self.assertEqual(self.window.class_bars[0][0].value(), 0)
        self.assertFalse(self.window.start_button.isEnabled())

    def test_completed_session_is_shown_without_saving_camera_frames(self):
        self.window.on_session({"profile_id": "E016", "profile_title": "Hafif kızgınlık", "average_match": 75.,
                               "best_match": 85., "hold_seconds": 2.5, "valid_measurements": 50})
        self.assertEqual(self.window.session_table.rowCount(), 1)
        self.assertIn("75", self.window.session_table.item(0, 2).text())
        self.assertEqual(len(self.window.sessions), 1)

    def test_personal_reference_shows_new_motion_keys_and_all_forty_scores(self):
        from acting_rules import RuleEngine
        engine=RuleEngine()
        neutral=np.ones(11)
        engine.calibrate(np.repeat(neutral[None],15,axis=0))
        values=np.zeros(16);values[[0,2,9]]=.5
        engine.set_reference(self.window.current_id,values)
        engine.movements=lambda raw:values.copy()
        result=engine.evaluate(neutral,0)
        self.window.on_frame({"rgb": np.zeros((120, 160, 3), np.uint8), "landmarks": [], "fps": 25., "note": "Hazır",
                "model_label": "Test", "calibrating": False, "referencing": False, "calibrated": True,
                "valid": True, "prediction": np.full(8,1/8), "rules": result, "selected": self.window.current_id,
                "hold_seconds": 0., "phase": None})
        self.assertIn("G10",[key for key, _, _ in self.window.rule_widgets])
        self.assertEqual(len(self.window.catalog_scores),40)
        self.assertTrue(all("/100" in widget.text() for widget in self.window.catalog_scores.values()))
        self.assertIn("kişisel",self.window.reference_note.text())

    def test_installed_model_choices_preserve_local_and_geometry_options(self):
        modes={self.window.model_mode.itemData(i) for i in range(self.window.model_mode.count())}
        self.assertEqual(modes,{"auto","github","pixel","geometry","emotieff_b0","emotieff_b2","deepface"})

    def test_photo_au_results_do_not_replace_the_live_exercise_score(self):
        self.window.score.setText("71 / 100")
        self.window.show_reference_analysis({"image_path":"reference.jpg", "movements":[
            {"au":"AU04","name_tr":"Kaş çatma","probability":.2},
            {"au":"AU12","name_tr":"Ağız köşesini kaldırma","probability":.9}]})
        self.assertEqual(self.window.au_table.rowCount(),2)
        self.assertIn("AU12",self.window.au_table.item(0,0).text())
        self.assertEqual(self.window.score.text(),"71 / 100")
