"""Synthetic tests for causal annual timing changes."""
import unittest
import numpy as np
if __package__:
    from .phase import phase
else:
    from phase import phase


class PhaseTests(unittest.TestCase):
    def test_examples(self):
        z=np.array([2.,-2.,1.,1.,0.])
        actual=phase(z)
        expected=(z,[2,-4,2.5,1,-.5],[2,0,-.5,1,.5])
        for a,b in zip(actual,expected,strict=True):
            np.testing.assert_array_equal(a,b)
            self.assertEqual(a.dtype,np.float64)
            self.assertFalse(np.shares_memory(z,a))

    def test_constant_and_single_hour(self):
        for size in (1,19):
            for x in phase([3]*size):
                np.testing.assert_array_equal(x,np.full(size,3.))

    def test_suffix_independence(self):
        z=np.random.default_rng(42).standard_normal(51)
        full=phase(z)
        for t in range(1,len(z)+1):
            for p,f in zip(phase(z[:t]),full,strict=True):
                np.testing.assert_array_equal(p,f[:t])

    def test_restarts(self):
        for out in phase([-5.,-4.]):
            self.assertEqual(out[0],-5.)
        for out in phase([11.,-2.]):
            self.assertEqual(out[0],11.)

    def test_ineligible_prior_hour_counts(self):
        z=np.array([3.,-4.,2.])
        valid=np.array([True,False,True])
        self.assertEqual(phase(z)[1][valid][-1],5.)
        self.assertNotEqual(phase(z)[1][valid][-1],phase(z[valid])[1][-1])

    def test_apply_before_sigmoid(self):
        z=np.array([-5.,1.,2.])
        def sig(a):
            return np.exp(-np.logaddexp(0.,-a))
        self.assertAlmostEqual(sig(phase(z)[1])[1],sig(4.))
        self.assertNotEqual(sig(phase(z)[1])[1],phase(sig(z))[1][1])
        np.testing.assert_array_equal(phase(z)[2],[-5.,-2.,1.5])

    def test_invalid_vectors(self):
        for z in ([],np.empty((1,1)),2.,[np.inf,0],[1,np.nan]):
            with self.assertRaises(ValueError):
                phase(z)
        with self.assertRaises(FloatingPointError):
            phase([1.e308,-1.e308])


if __name__=="__main__":
    unittest.main()
