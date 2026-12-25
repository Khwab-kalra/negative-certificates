import unittest
from itertools import product
import numpy as np
from study import best


class TestEvaluation(unittest.TestCase):
    def test_vectorized_optimizer(self):
        from evals.evaluate import max_stump
        X=np.array(list(product([False,True],repeat=2)))
        scores=np.random.default_rng(12).normal(size=(100,4,5))
        np.testing.assert_allclose(max_stump(scores),[best(m/4,X,1)[0] for m in scores])

    def test_tangent_identity(self):
        rng=np.random.default_rng(13)
        f,g,t,p=rng.random((4,500))
        u=(f-p)**2-(g-p)**2+2*(p-g)*(t-g)
        np.testing.assert_allclose(u,(f-p)**2-(t-p)**2+(t-g)**2,atol=1e-14)

    def test_zero_loss_kl(self):
        from evals.evaluate import kl_upper
        self.assertAlmostEqual(kl_upper(0,142),1-.05**(1/142))

if __name__=='__main__':
    unittest.main()
