import unittest
from types import SimpleNamespace
import numpy as np

from acting_rules import FEATURES, RuleEngine, ExerciseSession, geometry, load_profiles


def landmarks():
    points = np.full((478, 2), .5)
    positions = {33:(.25,.4),263:(.75,.4),133:(.42,.4),362:(.58,.4),159:(.34,.38),145:(.34,.42),
        386:(.66,.38),374:(.66,.42),55:(.43,.33),107:(.43,.31),285:(.57,.33),336:(.57,.31),
        61:(.36,.7),291:(.64,.7),13:(.5,.69),14:(.5,.71),0:(.5,.67),17:(.5,.73),2:(.5,.59),
        50:(.31,.55),280:(.69,.55),98:(.46,.57),327:(.54,.57)}
    for index, point in positions.items():
        points[index] = point
    return points


def objects(points):
    return [SimpleNamespace(x=float(x), y=float(y)) for x,y in points]


class ActingRuleTests(unittest.TestCase):
    def test_forty_unique_profiles_scenarios_and_valid_targets(self):
        profiles = load_profiles()
        self.assertEqual(len(profiles), 40)
        self.assertEqual(len({p["id"] for p in profiles}), 40)
        for p in profiles:
            self.assertTrue(p["scenario"]["setup"])
            self.assertEqual(len(p["phases"]), 4)
            for key, (low, high, weight) in p["targets"].items():
                self.assertIn(key, FEATURES)
                self.assertTrue(0 <= low <= high <= 1 and weight > 0)

    def test_geometry_is_invariant_to_translation_uniform_scale_and_roll(self):
        points = landmarks()
        before = geometry(objects(points), 800, 600)
        pixels = points*np.array([800,600])
        angle=.2
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        transformed=(pixels@rotation.T)*.7+np.array([50,35])
        after=geometry(objects(transformed/np.array([800,600])),800,600)
        np.testing.assert_allclose(before,after,atol=1e-6)

    def test_neutral_and_brow_lowering_are_relative_to_calibration(self):
        points=landmarks()
        neutral=geometry(objects(points),800,600)
        engine=RuleEngine()
        self.assertIsNone(engine.evaluate(neutral,0))
        engine.calibrate(np.repeat(neutral[None],15,axis=0))
        np.testing.assert_allclose(engine.movements(neutral),np.zeros(16),atol=1e-6)
        for index in (55,107,285,336):
            points[index,1]+=.02
        changed=engine.movements(geometry(objects(points),800,600))
        self.assertGreater(changed[0],.5)
        self.assertEqual(changed[1],0.)

    def test_insufficient_calibration_and_nonfinite_points_fail(self):
        engine=RuleEngine()
        with self.assertRaises(ValueError):engine.calibrate(np.zeros((5,11)))
        points=landmarks();points[0,0]=np.nan
        with self.assertRaises(ValueError):geometry(objects(points),800,600)

    def test_all_scores_finite_and_tracking_reset_clears_stale_state(self):
        neutral=geometry(objects(landmarks()),800,600)
        engine=RuleEngine();engine.calibrate(np.repeat(neutral[None],15,axis=0))
        result=engine.evaluate(neutral,0)
        self.assertEqual(len(result["profiles"]),40)
        self.assertEqual(result["ranked"][0],"E001")
        self.assertTrue(all(np.isfinite(p["score"]) for p in result["profiles"].values()))
        engine.reset_tracking()
        self.assertIsNone(engine.smoothed)
        self.assertEqual(len(engine.history),0)

    def test_ambiguous_sad_smiles_are_not_forced_apart(self):
        engine=RuleEngine([p for p in load_profiles() if p["id"] in ("E037","E038")])
        values=np.zeros(16);values[[6,1,2,8]]=[.3,.4,.3,.3]
        engine.movements=lambda raw:values.copy()
        result=engine.evaluate(np.zeros(11),0)
        self.assertAlmostEqual(result["profiles"]["E037"]["score"],result["profiles"]["E038"]["score"])
        self.assertIn("buruk",result["title"])

    def test_jaw_opening_alone_does_not_create_a_smile(self):
        points=landmarks()
        neutral=geometry(objects(points),800,600)
        engine=RuleEngine();engine.calibrate(np.repeat(neutral[None],15,axis=0))
        points[14,1]+=.08
        points[17,1]+=.08
        movements=engine.movements(geometry(objects(points),800,600))
        self.assertGreater(movements[11],.1)
        self.assertAlmostEqual(movements[6],0.)

    def test_session_pauses_without_valid_measurements(self):
        session=ExerciseSession();session.start(load_profiles()[0],0)
        for i in range(1,11):session.update(i*.1,True,90)
        elapsed=session.elapsed
        state=session.update(50,False,None)
        self.assertTrue(state["paused"])
        self.assertEqual(session.elapsed,elapsed)
        for i in range(1,110):session.update(50+i*.1,True,90)
        self.assertFalse(session.active)
        self.assertIsNotNone(session.completed)
        self.assertGreater(session.completed["valid_measurements"],0)
        self.assertLessEqual(session.completed["hold_seconds"],3.)

    def test_reference_requires_visible_movement(self):
        engine=RuleEngine()
        with self.assertRaises(ValueError):engine.set_reference("E016",np.zeros(16))
        engine.set_reference("E016",np.full(16,.4))
        self.assertIn("E016",engine.references)

    def test_recalibration_discards_references_from_old_baseline(self):
        engine=RuleEngine()
        engine.set_reference("E016",np.full(16,.4))
        engine.calibrate(np.ones((15,11)))
        self.assertEqual(engine.references,{})

    def test_repeated_opening_requires_motion_and_does_not_reward_a_still_pose(self):
        engine=RuleEngine()
        values=np.zeros(16);values[[6,11,3]]=[.75,.65,.4]
        engine.movements=lambda raw:values.copy()
        for step in range(70):
            result=engine.evaluate(np.zeros(11),step/25)
        self.assertLessEqual(result["profiles"]["E005"]["score"],65.)
        self.assertIn("ritmini",result["profiles"]["E005"]["advice"])
        engine.reset_tracking()
        for step in range(100):
            values[11]=.65+.34*np.sin(2*np.pi*1.5*step/25)
            result=engine.evaluate(np.zeros(11),step/25)
        self.assertGreater(result["profiles"]["E005"]["score"],85.)

    def test_single_onset_is_not_repeated_opening(self):
        engine=RuleEngine()
        for step in range(60):
            values=np.zeros(16);values[11]=min(.9,step/40)
            engine.history.append((step/25,values))
        self.assertEqual(engine.temporal("repeated_opening",59/25),0.)

    def test_neutral_cannot_score_for_missing_anger_movements(self):
        neutral=geometry(objects(landmarks()),800,600)
        engine=RuleEngine();engine.calibrate(np.repeat(neutral[None],15,axis=0))
        for step in range(40): result=engine.evaluate(neutral,step/25)
        self.assertEqual(result["profiles"]["E016"]["score"],0.)
        self.assertEqual(result["profiles"]["E001"]["score"],100.)
        low_intensity=engine.evaluate(neutral,2.,intensity=.7)
        self.assertEqual(low_intensity["profiles"]["E002"]["score"],0.)

    def test_smile_and_frown_combination_prefers_compound_recipe(self):
        engine=RuleEngine()
        values=np.zeros(16);values[[6,0,2,3]]=[.5,.55,.5,.35]
        engine.movements=lambda raw:values.copy()
        result=engine.evaluate(np.zeros(11),0)
        self.assertEqual(result["ranked"][0],"E036")
        self.assertGreater(result["profiles"]["E036"]["score"],result["profiles"]["E018"]["score"])
