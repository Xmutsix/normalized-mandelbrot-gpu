import math
import unittest
from animation import Timeline
from riemann_zeta import zeta_reference, in_view_domain, COEFFICIENTS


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
        self.assertTrue(in_view_domain(.5+14.134725j))
        self.assertTrue(in_view_domain(.5-14.134725j))
        self.assertFalse(in_view_domain(.5+18j))
        self.assertFalse(in_view_domain(3+14j))

    def test_timeline_accepts_and_roundtrips_new_formula(self):
        t=Timeline(); t.set_key('formula', 0, 13)
        self.assertEqual(Timeline.from_dict(t.to_dict()).evaluate(0,{})['formula'], 13)
        with self.assertRaises(ValueError): t.set_key('formula', 0, 14)


if __name__ == '__main__': unittest.main()
