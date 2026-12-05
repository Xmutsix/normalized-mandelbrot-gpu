import math
import unittest

from animation import Timeline, bezier_ease, ease, frame_count


class TimelineTest(unittest.TestCase):
    def test_export_frame_count_without_float_rounding_surprises(self):
        self.assertEqual(frame_count(5.0, 60), 300)
        self.assertEqual(frame_count(2.001, 1000), 2001)
        self.assertEqual(frame_count(.101, 60), 7)

    def test_linear_zoom_and_camera(self):
        t = Timeline(5)
        t.set_key('center_x', 0, 1.0); t.set_key('center_x', 2, 5.0)
        t.set_key('zoom', 0, 1.0); t.set_key('zoom', 2, 100.0)
        self.assertAlmostEqual(t.evaluate(1, {})['center_x'], 3)
        self.assertAlmostEqual(t.evaluate(1, {})['zoom'], 10)
        self.assertEqual(t.evaluate(-1, {'unkeyed': 8})['unkeyed'], 8)
        self.assertEqual(t.evaluate(9, {})['center_x'], 5)

    def test_curves_endpoints_and_shapes(self):
        self.assertAlmostEqual(bezier_ease(0), 0, places=7)
        self.assertAlmostEqual(bezier_ease(1), 1, places=7)
        self.assertAlmostEqual(bezier_ease(.3), .3, places=7)
        self.assertLess(bezier_ease(.5, (.5, 0, 1, .5)), .5)
        self.assertAlmostEqual(ease(.5, 'sine', ()), .5)
        self.assertAlmostEqual(ease(.25, 'sine', ()), (1-math.sqrt(.5))/2)

    def test_step_and_key_replacement(self):
        t = Timeline(3)
        t.set_key('formula', 0, 0); t.set_key('formula', 2, 12)
        self.assertEqual(t.evaluate(1.999, {})['formula'], 0)
        self.assertEqual(t.evaluate(2, {})['formula'], 12)
        t.set_key('formula', 2, 1)
        self.assertEqual(len(t.tracks['formula']), 2)
        self.assertEqual(t.evaluate(2, {})['formula'], 1)
        t.remove_key('formula', 2)
        self.assertEqual(t.evaluate(2, {})['formula'], 0)

    def test_values_modes_and_serialization(self):
        t = Timeline(10)
        key = t.set_key('color_low', 0, (0., .5, 1.))
        t.set_key('color_low', 4, (1., .5, 0.))
        key.mode = 'hold'
        self.assertEqual(t.evaluate(2, {})['color_low'], (0., .5, 1.))
        key.mode = 'sine'
        for actual, expected in zip(t.evaluate(2, {})['color_low'], (.5, .5, .5)):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(Timeline.from_dict(t.to_dict()).to_dict(), t.to_dict())
        t.set_key('iterations', 0, 10); t.set_key('iterations', 4, 20)
        self.assertEqual(t.evaluate(2, {})['iterations'], 15)

    def test_reject_invalid_files(self):
        for data in ({}, {'version': 1, 'duration': float('nan'), 'tracks': {}},
                     {'version': 1, 'duration': 2, 'tracks': {'unknown': []}},
                     {'version': 1, 'duration': 2, 'tracks': {'zoom': [{'time': 0, 'value': -1}]}},
                     {'version': 1, 'duration': 2, 'tracks': {'center_x': [{'time': 0, 'value': 1, 'curve': [1, 0, 0, 1]}]}}):
            with self.assertRaises(ValueError): Timeline.from_dict(data)

if __name__ == '__main__': unittest.main()
