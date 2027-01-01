import math
import unittest
from animation import Timeline
from riemann_zeta import zeta_reference, COEFFICIENTS, zeta_iter_value, iterate_zeta, FIXED_POINT


class RiemannZetaTest(unittest.TestCase):
    def test_known_reference_values(self):
        # Reference computed independently using mpmath at 40 decimal digits.
        self.assertAlmostEqual(zeta_reference(2).real, math.pi**2/6, places=10)
        self.assertAlmostEqual(zeta_reference(0).real, -0.5, places=10)
        self.assertLess(abs(zeta_reference(.5+14.134725141734693j)), 1e-8)
        expected = complex(1.5448952202967528, -0.11533646527127338)
        self.assertLess(abs(zeta_reference(.5+10j)-expected), 1e-10)
        self.assertEqual(len(COEFFICIENTS), 48)

    def test_pole_and_supported_window(self):
        with self.assertRaises(ValueError): zeta_reference(1)
        for s in (1+0j, 21+0j, -9+0j, 21j):
            with self.assertRaises(ValueError): zeta_iter_value(s)

    def test_functional_equation_and_fixed_point(self):
        # Independent constants from mpmath (40-digit reference).
        self.assertAlmostEqual(zeta_iter_value(0).real, -.5, places=10)
        self.assertLess(abs(zeta_iter_value(-2+0j)), 1e-10)
        self.assertLess(abs(zeta_iter_value(complex(FIXED_POINT))-FIXED_POINT), 1e-12)
        self.assertLess(abs(zeta_iter_value(.5+14.134725141734693j)), 1e-8)
        self.assertLess(abs(zeta_iter_value(2+0j)-math.pi**2/6), 1e-10)
        for z in (-2+0j, -5+3j, -.5+14j, .5+14j, 2+0j):
            self.assertAlmostEqual(abs(zeta_iter_value(z.conjugate())-zeta_iter_value(z).conjugate()), 0., places=9)

    def test_orbits_and_distinct_failure_states(self):
        self.assertEqual(iterate_zeta(complex(FIXED_POINT)), ('converged', 0))
        status, count = iterate_zeta(0j)
        self.assertEqual(status, 'converged'); self.assertGreater(count, 0)
        self.assertEqual(iterate_zeta(0j, 1)[0], 'unresolved')
        self.assertEqual(iterate_zeta(1+0j)[0], 'unsupported')
        self.assertEqual(iterate_zeta(25+0j)[0], 'unsupported')

    def test_timeline_accepts_and_roundtrips_new_formula(self):
        t=Timeline(); t.set_key('formula', 0, 13)
        self.assertEqual(Timeline.from_dict(t.to_dict()).evaluate(0,{})['formula'], 13)
        with self.assertRaises(ValueError): t.set_key('formula', 0, 14)


if __name__ == '__main__': unittest.main()
