"""FFmpeg raw-frame encoding options. Rendering itself remains in OpenGL."""
import sys


def ffmpeg_arguments(width, height, fps, encoder, output, bitrate_mbps=50, hdr=False):
    if encoder not in ('h264_nvenc', 'libx264'):
        raise ValueError('Неизвестный видеокодер')
    if width <= 0 or height <= 0 or width % 2 or height % 2 or fps <= 0:
        raise ValueError('Для MP4 нужны положительные чётные размеры и частота')
    if type(bitrate_mbps) is not int or not 1 <= bitrate_mbps <= 500:
        raise ValueError('Битрейт должен быть от 1 до 500 Мбит/с')
    codec = ({'h264_nvenc': 'hevc_nvenc', 'libx264': 'libx265'}[encoder] if hdr else encoder)
    source_fmt = ('rgba64le' if sys.byteorder == 'little' else 'rgba64be') if hdr else 'rgba'
    args = ['-y', '-f', 'rawvideo', '-pixel_format', source_fmt, '-video_size',
            f'{width}x{height}', '-framerate', str(fps), '-i', 'pipe:0', '-an']
    if hdr:
        # Input is already full-range BT.2020 RGB with the PQ transfer function.
        # Only RGB->YCbCr matrix and range conversion are performed here.
        args += ['-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt2020',
                 '-c:v', codec, '-profile:v', 'main10', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-color_trc', 'smpte2084',
                 '-colorspace', 'bt2020nc', '-color_range', 'tv', '-tag:v', 'hvc1']
    else:
        args += ['-c:v', codec, '-pix_fmt', 'yuv420p']
    args += ['-preset', 'p4' if encoder == 'h264_nvenc' else 'veryfast',
             '-b:v', f'{bitrate_mbps}M', '-maxrate', f'{bitrate_mbps * 2}M',
             '-bufsize', f'{bitrate_mbps * 2}M', output]
    return args
