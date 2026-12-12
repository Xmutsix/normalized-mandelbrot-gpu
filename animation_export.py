"""Frame-accurate offscreen OpenGL export, with optional FFmpeg encoding."""
import copy
import os
import shutil
import tempfile

from animation import frame_count
from fractal_scene import scene_values, apply_scene_values
from video_encoding import ffmpeg_arguments
from render_tiles import TileSchedule

from PySide6.QtCore import Qt, QTimer, QProcess
from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
from PySide6.QtGui import QImage
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QDialog, QFormLayout, QComboBox, QSpinBox, QDialogButtonBox,
                               QFileDialog, QMessageBox, QProgressDialog, QLabel, QCheckBox)


class ExportDialog(QDialog):
    def __init__(self, duration, parent=None, initial_precision=False):
        super().__init__(parent)
        self.duration = duration
        self.setWindowTitle('Экспорт анимации')
        form = QFormLayout(self)
        self.mode = QComboBox(); self.mode.addItems(['Видео MP4 (FFmpeg)', 'Последовательность PNG'])
        form.addRow('Формат:', self.mode)
        self.encoder = QComboBox()
        self.encoder.addItem('NVIDIA NVENC (H.264 / HEVC)', 'h264_nvenc')
        self.encoder.addItem('CPU (x264 / x265)', 'libx264')
        self.mode.currentIndexChanged.connect(self.update_video_controls)
        form.addRow('Кодирование видео:', self.encoder)
        self.bitrate = QSpinBox(); self.bitrate.setRange(1, 500); self.bitrate.setValue(50)
        self.bitrate.setSuffix(' Мбит/с'); form.addRow('Целевой битрейт:', self.bitrate)
        self.hdr = QCheckBox('HDR PQ / Rec.2020 (HEVC 10-бит)')
        self.hdr.toggled.connect(self.update_hdr_controls)
        form.addRow('', self.hdr)
        self.hdr_peak = QSpinBox(); self.hdr_peak.setRange(100, 4000); self.hdr_peak.setValue(1000)
        self.hdr_peak.setSuffix(' нит'); self.hdr_peak.setEnabled(False)
        form.addRow('Пиковый белый HDR:', self.hdr_peak)
        hdr_info = QLabel('HDR отображает текущую палитру с заданной яркостью; исходный диапазон фрактала ограничен 0–1. Проверьте результат на HDR-дисплее.')
        hdr_info.setWordWrap(True); form.addRow('', hdr_info)
        self.fp64 = QCheckBox('FP64 при экспорте (только поддерживаемые режимы)')
        self.fp64.setChecked(initial_precision); form.addRow('', self.fp64)
        self.preset = QComboBox(); self.preset.addItems(['Full HD 1920×1080', '4K UHD 3840×2160', 'Свое разрешение'])
        self.preset.currentIndexChanged.connect(self.set_preset); form.addRow('Разрешение:', self.preset)
        self.width = QSpinBox(); self.width.setRange(16, 7680); self.width.setValue(1920); form.addRow('Ширина:', self.width)
        self.height = QSpinBox(); self.height.setRange(16, 4320); self.height.setValue(1080); form.addRow('Высота:', self.height)
        self.fps = QSpinBox(); self.fps.setRange(1, 120); self.fps.setValue(60); form.addRow('Кадров в секунду:', self.fps)
        self.samples = QComboBox()
        for count in (1, 8, 16, 32, 64): self.samples.addItem(str(count), count)
        self.samples.setCurrentIndex(1); form.addRow('Выборок на кадр:', self.samples)
        self.tile_size = QComboBox()
        for size in (128, 256, 512, 1024): self.tile_size.addItem(f'{size} × {size}', size)
        self.tile_size.setCurrentIndex(2)
        self.tile_size.setToolTip('Меньше плитка — чаще отклик и отмена, но выше накладные расходы. Качество не меняется.')
        form.addRow('Плитка GPU:', self.tile_size)
        self.sync_gpu = QCheckBox('Ограничить очередь GPU (лучше отклик, может быть медленнее)')
        self.sync_gpu.setChecked(True); form.addRow('', self.sync_gpu)
        form.addRow('Длительность:', QLabel(f'{duration:g} с'))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.validate_and_accept); buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.output = None

    def update_video_controls(self, index):
        video = index == 0
        self.encoder.setEnabled(video); self.bitrate.setEnabled(video)
        self.hdr.setEnabled(video)
        self.hdr_peak.setEnabled(video and self.hdr.isChecked())

    def update_hdr_controls(self, checked):
        self.hdr_peak.setEnabled(checked and self.mode.currentIndex() == 0)

    def set_preset(self, index):
        if index in (0, 1) and hasattr(self, 'width'):
            w, h = [(1920, 1080), (3840, 2160)][index]
            self.width.setValue(w); self.height.setValue(h)

    def validate_and_accept(self):
        video = self.mode.currentIndex() == 0
        if video and (self.width.value() % 2 or self.height.value() % 2):
            QMessageBox.warning(self, 'Экспорт', 'Для MP4 с yuv420p нужны чётные ширина и высота.'); return
        if video and not shutil.which('ffmpeg'):
            QMessageBox.warning(self, 'Экспорт', 'FFmpeg не найден в PATH. Установите его или выберите PNG.'); return
        if video:
            path, _ = QFileDialog.getSaveFileName(self, 'Сохранить видео', '', 'Видео MP4 (*.mp4)')
            if path and not path.lower().endswith('.mp4'): path += '.mp4'
        else:
            path = QFileDialog.getExistingDirectory(self, 'Выберите папку для PNG-кадров')
        if not path: return
        if video and os.path.exists(path):
            if QMessageBox.question(self, 'Перезаписать файл?', f'Файл уже существует:\n{path}\nЗаменить его после успешного экспорта?') != QMessageBox.Yes:
                return
        count = frame_count(self.duration, self.fps.value())
        if count > 10000:
            reply = QMessageBox.question(self, 'Долгий экспорт', f'Будет создано {count} кадров. Продолжить?')
            if reply != QMessageBox.Yes: return
        self.output = path
        self.accept()

    def options(self):
        return {'video': self.mode.currentIndex() == 0, 'output': self.output,
                'width': self.width.value(), 'height': self.height.value(),
                'fps': self.fps.value(), 'samples': self.samples.currentData(), 'encoder': self.encoder.currentData(),
                'bitrate_mbps': self.bitrate.value(), 'hdr': self.mode.currentIndex() == 0 and self.hdr.isChecked(),
                'hdr_peak': self.hdr_peak.value(), 'high_precision': self.fp64.isChecked(),
                'tile_size': self.tile_size.currentData(), 'sync_gpu': self.sync_gpu.isChecked()}


class AnimationExport:
    """Incremental main-thread GPU rendering, yielding between tiles and samples."""
    def __init__(self, renderer, timeline, options, parent):
        self.renderer, self.timeline, self.options, self.parent = renderer, copy.deepcopy(timeline), options, parent
        self.original_state = renderer.state
        self.original_elapsed = renderer.elapsed
        self.original_failed = renderer.failed
        self.original_program = getattr(renderer, 'program', None)
        self.export_program = None
        self.baseline = copy.deepcopy(vars(renderer.state))
        self.original_scene = getattr(renderer, 'scene', None)
        if self.original_scene is not None:
            self.scene_snapshot = copy.deepcopy(self.original_scene)
            self.baseline.update(scene_values(self.scene_snapshot))
        self.baseline['high_precision'] = options.get('high_precision', self.baseline.get('high_precision', False))
        self.frame_count = frame_count(timeline.duration, options['fps'])
        self.frame = 0
        self.active = False
        self.finished = False
        self.cancelled = False
        self.temp = None
        self.target = None
        self.process = None
        self.error_output = ''
        self.progress = None
        self.schedule = None
        self.frame_state = None
        self.frame_scene = None
        self.paused_previews = []

    def start(self):
        try:
            if self.options['video']:
                directory = os.path.dirname(os.path.abspath(self.options['output']))
                self.temp = tempfile.TemporaryDirectory(prefix='.netbrot-export-', dir=directory)
                self.directory = self.temp.name
            else:
                self.directory = self.options['output']
                # Never overwrite an existing frame, even on a resumed/cancelled export.
                if any(os.path.exists(self.frame_path(i)) for i in range(self.frame_count)):
                    raise RuntimeError('В выбранной папке уже есть кадры с такими именами. Выберите пустую папку.')
            self.renderer.makeCurrent()
            try:
                if self.options.get('hdr', False):
                    fmt = QOpenGLFramebufferObjectFormat()
                    fmt.setInternalTextureFormat(0x805B)  # GL_RGBA16; toImage returns 16-bit RGBA64
                    self.target = QOpenGLFramebufferObject(self.options['width'], self.options['height'], fmt)
                else:
                    self.target = QOpenGLFramebufferObject(self.options['width'], self.options['height'])
                if not self.target.isValid():
                    raise RuntimeError('Не удалось создать выходной OpenGL-буфер. Проверьте доступную видеопамять и максимальное разрешение GPU.')
                requested = self.baseline['high_precision']
                if requested != getattr(self.original_state, 'high_precision', False):
                    self.export_program = self.renderer.build_fractal_program(self.renderer.custom_graph, requested)
                    self.renderer.program = self.export_program
                    self.renderer.refresh_uniform_locations()
            finally: self.renderer.doneCurrent()
            self.progress = QProgressDialog('Рендеринг кадров…', 'Отмена', 0, self.frame_count, self.parent)
            self.progress.setWindowModality(Qt.WindowModal)
            self.progress.setMinimumDuration(0)
            self.progress.setAutoClose(False); self.progress.setAutoReset(False)
            self.progress.canceled.connect(self.cancel)
            self.progress.show()
            self.active = True
            self.renderer.export_in_progress = True
            # Pause any separate modeless node-editor previews as well as the main view.
            for widget in self.parent.findChildren(QOpenGLWidget):
                if widget is not self.renderer and getattr(widget, 'is_preview', False):
                    self.paused_previews.append((widget, widget.export_in_progress))
                    widget.export_in_progress = True
            if self.options['video']:
                self.start_encoder()
            QTimer.singleShot(0, self.render_next)
        except Exception as exc:
            if self.process is not None and self.process.state() != QProcess.NotRunning:
                self.process.kill(); self.process.waitForFinished(3000)
            self.finish(str(exc))

    def frame_path(self, index):
        return os.path.join(self.directory, f'{index:06d}.png')

    def render_next(self):
        if not self.active: return
        if self.cancelled: self.finish(); return
        if self.options['video']:
            if self.process.state() == QProcess.NotRunning:
                self.finish('FFmpeg завершился до окончания рендеринга:\n' + self.error_output[-2000:]); return
            # At most one raw frame is queued in Qt, avoiding unbounded RAM use.
            if self.process.bytesToWrite() > 0:
                QTimer.singleShot(10, self.render_next); return
        r = self.renderer
        try:
            if self.schedule is None:
                # Freeze one state per frame; all tiles and samples see exactly the same time.
                values = self.timeline.evaluate(self.frame / self.options['fps'], self.baseline)
                self.frame_state = copy.deepcopy(self.original_state)
                for name, value in values.items():
                    if hasattr(self.frame_state, name): setattr(self.frame_state, name, value)
                if self.original_scene is not None:
                    self.frame_scene = copy.deepcopy(self.scene_snapshot)
                    apply_scene_values(self.frame_scene, values)
                self.schedule = TileSchedule(self.options['width'], self.options['height'],
                                             self.options['samples'], self.options.get('tile_size', 512))
                r.history_key = None
            sample, tile, last_tile = self.schedule.current()
            if self.original_scene is not None: r.scene = self.frame_scene
            r.state = self.frame_state
            r.elapsed = self.frame / self.options['fps']
            r.export_size = (self.options['width'], self.options['height'])
            r.export_framebuffer = self.target
            r.export_samples = self.options['samples']
            r.export_tile = tile
            r.export_tile_last = last_tile
            r.export_sync_gpu = self.options.get('sync_gpu', True)
            r.export_hdr = self.options.get('hdr', False)
            r.export_hdr_peak = float(self.options.get('hdr_peak', 1000))
            r.makeCurrent()
            try:
                r.paintGL()
                if r.failed: raise RuntimeError('Ошибка GPU-рендеринга. Проверьте журнал и видеопамять.')
                self.schedule.advance()
                if self.schedule.done:
                    image = self.target.toImage()
                    if image.isNull():
                        raise RuntimeError('Не удалось прочитать кадр из GPU.')
                    if self.options['video']:
                        hdr = self.options.get('hdr', False)
                        if hdr and image.depth() != 64:
                            raise RuntimeError('GPU/Qt не вернул 16-битный HDR-буфер; экспорт остановлен без создания ложного HDR.')
                        image = image.convertToFormat(QImage.Format_RGBA64 if hdr else QImage.Format_RGBA8888)
                        data = bytes(image.bits())
                        expected = self.options['width'] * self.options['height'] * (8 if hdr else 4)
                        if len(data) != expected:
                            raise RuntimeError('Некорректный размер пиксельного буфера.')
                        if self.process.write(data) != expected:
                            raise RuntimeError('Не удалось передать кадр в FFmpeg.')
                    elif not image.save(self.frame_path(self.frame), 'PNG'):
                        raise RuntimeError('Не удалось записать PNG-кадр; проверьте свободное место и права доступа.')
            finally:
                r.doneCurrent()
                r.state = self.original_state
                if self.original_scene is not None: r.scene = self.original_scene
                r.elapsed = self.original_elapsed
                r.export_size = None; r.export_framebuffer = None; r.export_hdr = False
                r.export_tile = None; r.export_sync_gpu = False
            if not self.schedule.done:
                if self.schedule.index % self.schedule.tiles_per_sample == 0:
                    self.progress.setLabelText(f'Кадр {self.frame + 1}/{self.frame_count}: выборка {sample + 1}/{self.options["samples"]}…')
                QTimer.singleShot(0, self.render_next)
                return
            self.schedule = None
            self.frame_state = self.frame_scene = None
            self.frame += 1
            self.progress.setValue(self.frame)
            if not self.active: return  # cancellation can be delivered by setValue's event processing
            if self.frame < self.frame_count:
                QTimer.singleShot(0, self.render_next)
            elif self.options['video']:
                self.progress.setLabelText('Завершение кодирования FFmpeg…')
                self.progress.setRange(0, 0)
                self.process.closeWriteChannel()
            else:
                self.finish()
        except Exception as exc:
            if self.process is not None and self.process.state() != QProcess.NotRunning:
                self.active = False
                self.process.kill(); self.process.waitForFinished(3000)
            self.finish(str(exc))

    def start_encoder(self):
        self.process = QProcess(self.parent)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process_output)
        self.process.finished.connect(self.encoding_finished)
        self.process.errorOccurred.connect(self.encoding_error)
        self.video_temp = os.path.join(self.directory, 'result.mp4')
        encoder = self.options.get('encoder', 'h264_nvenc')
        args = ffmpeg_arguments(self.options['width'], self.options['height'],
                                self.options['fps'], encoder, self.video_temp,
                                self.options.get('bitrate_mbps', 50), self.options.get('hdr', False))
        self.process.start(shutil.which('ffmpeg'), args)
        if not self.process.waitForStarted(3000):
            raise RuntimeError('Не удалось запустить FFmpeg: ' + self.process.errorString())

    def read_process_output(self):
        self.error_output = (self.error_output + bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace'))[-8000:]

    def encoding_finished(self, code, status):
        if not self.active: return
        self.read_process_output()
        if self.cancelled: self.finish(); return
        if code != 0 or status != QProcess.NormalExit or self.frame != self.frame_count:
            self.finish('FFmpeg не смог создать видео. Проверьте поддержку выбранного кодека в FFmpeg и драйвере (HDR: HEVC Main 10):\n' + self.error_output[-2000:]); return
        try:
            os.replace(self.video_temp, self.options['output'])
        except OSError as exc:
            self.finish('Не удалось сохранить видео: ' + str(exc)); return
        self.finish()

    def encoding_error(self, error):
        if self.active and self.process.state() == QProcess.NotRunning:
            self.finish('Не удалось запустить FFmpeg: ' + self.process.errorString())

    def cancel(self):
        if not self.active: return
        self.cancelled = True
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
            if self.active: self.finish()
        else:
            self.finish()

    def finish(self, error=None):
        if self.finished: return
        self.finished = True
        self.active = False
        if self.progress is not None:
            self.progress.canceled.disconnect(self.cancel)
            self.progress.close()
        r = self.renderer
        if self.target is not None or self.export_program is not None:
            r.makeCurrent()
            try:
                r.export_framebuffer = None
                self.target = None  # FBO is destroyed while its context is current.
                if self.export_program is not None:
                    r.program = self.original_program
                    r.refresh_uniform_locations()
                    self.export_program.removeAllShaders()
                    self.export_program.deleteLater()
                    self.export_program = None
            finally: r.doneCurrent()
        if self.original_scene is not None: r.scene = self.original_scene
        r.state = self.original_state; r.elapsed = self.original_elapsed; r.failed = self.original_failed
        r.export_in_progress = False
        r.export_size = None; r.export_framebuffer = None; r.export_hdr = False; r.history_key = None
        r.export_tile = None; r.export_sync_gpu = False
        for preview, previous in self.paused_previews:
            try:
                preview.export_in_progress = previous
                if not previous: preview.update()
            except RuntimeError:
                pass  # A modeless preview may already have been closed.
        self.paused_previews.clear()
        r.update()
        if self.temp is not None: self.temp.cleanup()
        if error: QMessageBox.warning(self.parent, 'Ошибка экспорта', error)
        elif not self.cancelled:
            QMessageBox.information(self.parent, 'Экспорт завершён', f'Создано кадров: {self.frame_count}\n{self.options["output"]}')
