import unittest
import numpy as np
from itertools import product
from study import best, predict, gain

class TestRepairs(unittest.TestCase):
    def test_parity(self):
        for d in range(2,6):
            X=np.array(list(product([-1,1],repeat=d)))
            H=np.column_stack([np.full(len(X),.5),.5+.4*X,.5-.4*X])
            p=.5+.4*X.prod(1)
            for k in range(d):
                v,t=best(gain(p,H)/len(p),X>0,k)
                self.assertAlmostEqual(v,.16 if k==d-1 else 0)
                f=predict(t,H,X>0)
                self.assertAlmostEqual(v,np.mean((p-.5)**2-(p-f)**2))

    def test_enumerate(self):
        rng=np.random.default_rng(42)
        X=np.array(list(product([False,True],repeat=2)))
        for _ in range(10):
            H=rng.random((4,3))
            p=rng.random(4)
            for r in [-.13,0,.13]:
                scores=gain(p,H)+2*r*abs(H-H[:,[0]])
                choices=[np.repeat(i,4) for i in range(3)]
                one=[np.where(s,i,j) for s in X.T for i,j in product(range(3),repeat=2)]
                for k,trees in enumerate([choices,one,product(range(3),repeat=4)]):
                    brute=max(scores[np.arange(4),list(t)].sum() for t in trees)
                    self.assertAlmostEqual(brute,best(scores,X,k)[0])

    def test_overlap(self):
        y=np.array([0,1,1])
        self.assertLess(np.mean((1-y)**2),np.mean(y**2))
        self.assertEqual((1-y[0])**2-y[0]**2,1)

if __name__=='__main__':
    unittest.main()
