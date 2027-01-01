"""Tests for the independent diagnostic, not the existing GPU shader."""
import math
import random
import unittest
from tools.zeta_reference_math import FIXED_POINT, LN2, iterate_zeta, zeta_iter_value


class ReferenceMathTest(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(zeta_iter_value(2).real, math.pi**2/6, places=11)
        self.assertAlmostEqual(zeta_iter_value(0).real, -.5, places=11)
        self.assertAlmostEqual(zeta_iter_value(-1).real, -1/12, places=11)
        self.assertAlmostEqual(zeta_iter_value(.5).real, -1.4603545088095868, places=11)
        self.assertLess(abs(zeta_iter_value(.5+14.134725141734693j)), 1e-10)
        self.assertLess(abs(zeta_iter_value(FIXED_POINT)-FIXED_POINT), 1e-12)
        self.assertEqual(iterate_zeta(complex(FIXED_POINT)), ('converged', 0))

    def test_removable_eta_singularity(self):
        actual=zeta_iter_value(1+2j*math.pi/LN2)
        self.assertLess(abs(actual-complex(1.346579542836317,.10988313679627)), 1e-10)
        with self.assertRaises(ValueError): zeta_iter_value(1)

    def test_against_mpmath_random_window(self):
        try: import mpmath as mp
        except ImportError: self.skipTest('Optional mpmath not installed')
        mp.mp.dps=40
        rng=random.Random(42)
        for _ in range(200):
            s=complex(rng.uniform(-9,16),rng.uniform(12,26))
            self.assertLess(abs(zeta_iter_value(s)-complex(mp.zeta(s))),1e-6)

    def test_newton_step_independently(self):
        try: import mpmath as mp
        except ImportError: self.skipTest('Optional mpmath not installed')
        mp.mp.dps=40
        s=complex(-2,16); h=.003
        f=zeta_iter_value(s)
        derivative=(zeta_iter_value(s+h)-zeta_iter_value(s-h))/(2*h)
        step=s-f/derivative
        reference=complex(mp.mpc(s)-mp.zeta(s)/mp.diff(mp.zeta,mp.mpc(s)))
        self.assertLess(abs(step-reference), 2e-5)
        self.assertAlmostEqual(abs(f), 10.70009601, places=6)

    def test_vector_matches_scalar_in_window(self):
        try:
            import numpy as np
            from tools.render_zeta_reference import zeta
        except ImportError: self.skipTest('Optional numpy/Pillow not installed')
        rng=random.Random(42)
        points=[complex(rng.uniform(-9,16),rng.uniform(12,26)) for _ in range(100)]
        values=zeta(np.asarray(points))
        for s,v in zip(points,values):
            self.assertLess(abs(v-zeta_iter_value(s)), 1e-6)

class NewtonImageTest(unittest.TestCase):
    def test_root_and_background(self):
        try:
            from tools.render_zeta_newton import newton_image
        except ImportError: self.skipTest('Optional numpy/Pillow not installed')
        image, stats=newton_image(80,45,24)
        self.assertEqual(image.shape, (45,80,3))
        self.assertLess(stats['invalid_fraction'], .01)
        self.assertGreater(stats['converged_fraction'], .1)
        self.assertGreater(stats['unresolved_fraction'], .1)

if __name__=='__main__': unittest.main()
