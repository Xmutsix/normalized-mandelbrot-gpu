"""FFmpeg raw-frame encoding options. Rendering itself remains in OpenGL."""


def ffmpeg_arguments(width, height, fps, encoder, output):
    if encoder not in ('h264_nvenc', 'libx264'):
        raise ValueError('Неизвестный видеокодер')
    if width <= 0 or height <= 0 or width % 2 or height % 2 or fps <= 0:
        raise ValueError('Для MP4 нужны положительные чётные размеры и частота')
    quality = ['-preset', 'p4', '-cq', '19'] if encoder == 'h264_nvenc' else ['-preset', 'veryfast', '-crf', '18']
    return ['-y', '-f', 'rawvideo', '-pixel_format', 'rgba', '-video_size',
            f'{width}x{height}', '-framerate', str(fps), '-i', 'pipe:0',
            '-an', '-c:v', encoder] + quality + ['-pix_fmt', 'yuv420p', output]
