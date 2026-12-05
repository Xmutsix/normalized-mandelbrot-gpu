import unittest
from video_encoding import ffmpeg_arguments


class EncoderArgumentsTest(unittest.TestCase):
    def test_gpu_and_cpu_use_raw_pipe_not_png(self):
        for encoder in ('h264_nvenc', 'libx264'):
            args = ffmpeg_arguments(3840, 2160, 60, encoder, 'out.mp4')
            self.assertIn('rawvideo', args)
            self.assertIn('rgba', args)
            self.assertIn('3840x2160', args)
            self.assertIn('pipe:0', args)
            self.assertEqual(args[args.index('-c:v') + 1], encoder)
            self.assertNotIn('%06d.png', args)

    def test_bad_dimensions_and_codec_rejected(self):
        for width, height, fps, codec in ((3, 4, 30, 'libx264'), (4, 5, 30, 'libx264'),
                                           (4, 4, 0, 'libx264'), (4, 4, 30, 'invalid')):
            with self.assertRaises(ValueError): ffmpeg_arguments(width, height, fps, codec, 'out.mp4')

if __name__ == '__main__': unittest.main()
