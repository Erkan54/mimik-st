import unittest
from types import SimpleNamespace
import numpy as np
try:
    from github_expression_runtime import GithubExpressionModel, keep_local_crying
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"Studio image environment required: {error}")


class ExternalExpressionTests(unittest.TestCase):
    def test_seven_class_model_preserves_local_crying_probability(self):
        rng=np.random.default_rng(42)
        local=rng.dirichlet(np.ones(8),size=20)
        external=rng.dirichlet(np.ones(8),size=20)
        external[:,3]=0
        external/=external.sum(axis=1,keepdims=True)
        result=keep_local_crying(external,local)
        np.testing.assert_allclose(result.sum(axis=1),1.,atol=1e-12)
        np.testing.assert_array_equal(result[:,3],local[:,3])
        self.assertTrue((result>=0).all())

    def test_contempt_is_not_relabelled_as_crying(self):
        model=GithubExpressionModel.__new__(GithubExpressionModel)
        model.spec={"id":"emotieff_b0","input_size":224,"normalization":"imagenet_rgb",
                    "labels":["anger","contempt","disgust","fear","smile","neutral","sad_face","surprise"]}
        model.input=SimpleNamespace(shape=["batch",3,224,224],name="input")
        class Session:
            def run(self,*args):return [np.asarray([[0.,4.,0.,0.,0.,0.,0.,0.]])]
        model.session=Session()
        result=model.predict(np.zeros((1,128,128),np.uint8))
        self.assertEqual(result.shape,(1,8))
        self.assertEqual(result[0,3],0.)
        np.testing.assert_allclose(result.sum(axis=1),1.)

    def test_changed_class_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            keep_local_crying(np.zeros((3,7)),np.zeros((3,8)))
