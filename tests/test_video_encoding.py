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

    def test_hdr_codec_10bit_pq_tags_and_bitrate(self):
        for encoder, hdr_codec in (('h264_nvenc', 'hevc_nvenc'), ('libx264', 'libx265')):
            args = ffmpeg_arguments(3840, 2160, 60, encoder, 'out.mp4', bitrate_mbps=75, hdr=True)
            self.assertIn('rgba64le' if __import__('sys').byteorder == 'little' else 'rgba64be', args)
            self.assertEqual(args[args.index('-c:v') + 1], hdr_codec)
            self.assertEqual(args[args.index('-b:v') + 1], '75M')
            self.assertIn('yuv420p10le', args)
            self.assertIn('smpte2084', args)
            self.assertIn('bt2020nc', args)
            self.assertIn('out_color_matrix=bt2020', args[args.index('-vf') + 1])

    def test_bitrate_validation(self):
        for n in (0, -1, 501, 1.5, True):
            with self.assertRaises(ValueError): ffmpeg_arguments(64, 64, 30, 'libx264', 'x.mp4', bitrate_mbps=n)

    def test_bad_dimensions_and_codec_rejected(self):
        for width, height, fps, codec in ((3, 4, 30, 'libx264'), (4, 5, 30, 'libx264'),
                                           (4, 4, 0, 'libx264'), (4, 4, 30, 'invalid')):
            with self.assertRaises(ValueError): ffmpeg_arguments(width, height, fps, codec, 'out.mp4')

if __name__ == '__main__': unittest.main()
