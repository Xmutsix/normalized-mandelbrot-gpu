import unittest
from hdr_color import pq_encode, linear_709_to_pq_2020


class HdrColorTest(unittest.TestCase):
    def test_st2084_standard_points(self):
        self.assertAlmostEqual(pq_encode(100), 0.5080784, places=6)
        self.assertAlmostEqual(pq_encode(1000), 0.7518271, places=6)
        self.assertAlmostEqual(pq_encode(10000), 1.0, places=6)
        self.assertLess(pq_encode(0), 0.000001)

    def test_neutral_stays_neutral_and_peak_changes_luminance(self):
        white = linear_709_to_pq_2020((1, 1, 1), 1000)
        for v in white: self.assertAlmostEqual(v, pq_encode(1000), places=6)
        low = linear_709_to_pq_2020((.5, .5, .5), 200)
        high = linear_709_to_pq_2020((.5, .5, .5), 1000)
        self.assertTrue(all(a < b for a, b in zip(low, high)))
        self.assertLess(linear_709_to_pq_2020((0, 0, 0))[0], .000001)

    def test_primary_mapping(self):
        rgb = linear_709_to_pq_2020((1, 0, 0), 1000)
        self.assertGreater(rgb[0], rgb[1]); self.assertGreater(rgb[1], rgb[2])
        with self.assertRaises(ValueError): linear_709_to_pq_2020((1, 2, 3), 10)


if __name__ == '__main__': unittest.main()
