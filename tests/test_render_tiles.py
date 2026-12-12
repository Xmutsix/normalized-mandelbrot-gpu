import unittest
from render_tiles import TileSchedule


class TileScheduleTest(unittest.TestCase):
    def test_exact_full_coverage_for_odd_sizes_and_order(self):
        for width, height, size in [(1, 1, 4), (17, 11, 4), (16, 16, 8), (15, 19, 30)]:
            with self.subTest(width=width, height=height, size=size):
                schedule = TileSchedule(width, height, 3, size)
                counts = [[[0] * width for _ in range(height)] for _ in range(3)]
                last_count = [0] * 3
                while not schedule.done:
                    sample, (x, y, w, h), last = schedule.current()
                    last_count[sample] += int(last)
                    self.assertTrue(0 <= x < x+w <= width and 0 <= y < y+h <= height)
                    for yy in range(y, y+h):
                        for xx in range(x, x+w): counts[sample][yy][xx] += 1
                    schedule.advance()
                self.assertEqual(last_count, [1, 1, 1])
                self.assertTrue(all(value == 1 for sample in counts for row in sample for value in row))
                with self.assertRaises(StopIteration): schedule.current()
                with self.assertRaises(StopIteration): schedule.advance()

    def test_sample_major_schedule_preserves_per_pixel_arithmetic(self):
        width, height, samples = 13, 9, 7
        def render(tile_size):
            buffers = [[[0.] * width for _ in range(height)] for _ in range(2)]
            schedule = TileSchedule(width, height, samples, tile_size)
            while not schedule.done:
                sample, (x, y, w, h), _ = schedule.current()
                dst, prev = buffers[sample % 2], buffers[1 - sample % 2]
                for yy in range(y, y + h):
                    for xx in range(x, x + w):
                        value = ((xx * 17 + yy * 31 + sample * 13) % 53) / 53
                        dst[yy][xx] = value if not sample else prev[yy][xx] + (value - prev[yy][xx]) / (sample + 1)
                schedule.advance()
            return buffers[(samples - 1) % 2]
        self.assertEqual(render(100), render(4))
        self.assertEqual(render(100), render(1))

    def test_invalid_arguments_rejected(self):
        for args in [(0, 1, 1, 1), (1, -1, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0), (1, 1, 1, True)]:
            with self.assertRaises(ValueError): TileSchedule(*args)


if __name__ == '__main__': unittest.main()
