"""Frame-accurate offscreen OpenGL export, with optional FFmpeg encoding."""
import copy
import os
import shutil
import tempfile

from animation import frame_count

from PySide6.QtCore import Qt, QTimer, QProcess
from PySide6.QtOpenGL import QOpenGLFramebufferObject
from PySide6.QtWidgets import (QDialog, QFormLayout, QComboBox, QSpinBox, QDialogButtonBox,
                               QFileDialog, QMessageBox, QProgressDialog, QLabel)


class ExportDialog(QDialog):
    def __init__(self, duration, parent=None):
        super().__init__(parent)
        self.duration = duration
        self.setWindowTitle('Экспорт анимации')
        form = QFormLayout(self)
        self.mode = QComboBox(); self.mode.addItems(['Видео MP4 (FFmpeg)', 'Последовательность PNG'])
        form.addRow('Формат:', self.mode)
        self.preset = QComboBox(); self.preset.addItems(['Full HD 1920×1080', '4K UHD 3840×2160', 'Свое разрешение'])
        self.preset.currentIndexChanged.connect(self.set_preset); form.addRow('Разрешение:', self.preset)
        self.width = QSpinBox(); self.width.setRange(16, 7680); self.width.setValue(1920); form.addRow('Ширина:', self.width)
        self.height = QSpinBox(); self.height.setRange(16, 4320); self.height.setValue(1080); form.addRow('Высота:', self.height)
        self.fps = QSpinBox(); self.fps.setRange(1, 120); self.fps.setValue(60); form.addRow('Кадров в секунду:', self.fps)
        self.samples = QComboBox()
        for count in (1, 8, 16, 32, 64): self.samples.addItem(str(count), count)
        self.samples.setCurrentIndex(1); form.addRow('Выборок на кадр:', self.samples)
        form.addRow('Длительность:', QLabel(f'{duration:g} с'))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.validate_and_accept); buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.output = None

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
                'fps': self.fps.value(), 'samples': self.samples.currentData()}


class AnimationExport:
    """Main-thread OpenGL rendering; event loop runs between frames for cancellation."""
    def __init__(self, renderer, timeline, options, parent):
        self.renderer, self.timeline, self.options, self.parent = renderer, copy.deepcopy(timeline), options, parent
        self.original_state = renderer.state
        self.original_elapsed = renderer.elapsed
        self.original_failed = renderer.failed
        self.baseline = copy.deepcopy(vars(renderer.state))
        self.frame_count = frame_count(timeline.duration, options['fps'])
        self.frame = 0
        self.active = False
        self.cancelled = False
        self.temp = None
        self.target = None
        self.process = None
        self.error_output = ''
        self.progress = None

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
                self.target = QOpenGLFramebufferObject(self.options['width'], self.options['height'])
                if not self.target.isValid():
                    raise RuntimeError('Не удалось создать выходной OpenGL-буфер. Проверьте доступную видеопамять и максимальное разрешение GPU.')
            finally: self.renderer.doneCurrent()
            self.progress = QProgressDialog('Рендеринг кадров…', 'Отмена', 0, self.frame_count, self.parent)
            self.progress.setWindowModality(Qt.WindowModal)
            self.progress.setMinimumDuration(0)
            self.progress.setAutoClose(False); self.progress.setAutoReset(False)
            self.progress.canceled.connect(self.cancel)
            self.progress.show()
            self.active = True
            self.renderer.export_in_progress = True
            QTimer.singleShot(0, self.render_next)
        except Exception as exc:
            self.finish(str(exc))

    def frame_path(self, index):
        return os.path.join(self.directory, f'{index:06d}.png')

    def render_next(self):
        if not self.active: return
        if self.cancelled: self.finish(); return
        r = self.renderer
        try:
            # Use an isolated state: user controls and the original view are not changed.
            values = self.timeline.evaluate(self.frame / self.options['fps'], self.baseline)
            state = copy.deepcopy(self.original_state)
            for name, value in values.items(): setattr(state, name, value)
            r.state = state
            r.elapsed = self.frame / self.options['fps']
            r.export_size = (self.options['width'], self.options['height'])
            r.export_framebuffer = self.target
            r.export_samples = self.options['samples']
            r.history_key = None
            r.makeCurrent()
            try:
                for _ in range(self.options['samples']):
                    r.paintGL()
                    if r.failed: raise RuntimeError('Ошибка GPU-рендеринга. Проверьте журнал и видеопамять.')
                image = self.target.toImage()
                if image.isNull() or not image.save(self.frame_path(self.frame), 'PNG'):
                    raise RuntimeError('Не удалось записать PNG-кадр; проверьте свободное место и права доступа.')
            finally:
                r.doneCurrent()
                r.state = self.original_state
                r.elapsed = self.original_elapsed
                r.export_size = None; r.export_framebuffer = None; r.history_key = None
            self.frame += 1
            self.progress.setValue(self.frame)
            if not self.active: return  # cancellation can be delivered by setValue's event processing
            if self.frame < self.frame_count:
                QTimer.singleShot(0, self.render_next)
            elif self.options['video']:
                self.encode()
            else:
                self.finish()
        except Exception as exc:
            self.finish(str(exc))

    def encode(self):
        self.progress.setLabelText('Кодирование MP4 с помощью FFmpeg…')
        self.progress.setRange(0, 0)
        self.process = QProcess(self.parent)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process_output)
        self.process.finished.connect(self.encoding_finished)
        self.process.errorOccurred.connect(self.encoding_error)
        self.video_temp = os.path.join(self.directory, 'result.mp4')
        self.process.start(shutil.which('ffmpeg'), ['-y', '-framerate', str(self.options['fps']),
            '-start_number', '0', '-i', os.path.join(self.directory, '%06d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', self.video_temp])

    def read_process_output(self):
        self.error_output = (self.error_output + bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace'))[-8000:]

    def encoding_finished(self, code, status):
        if not self.active: return
        self.read_process_output()
        if self.cancelled: self.finish(); return
        if code != 0 or status != QProcess.NormalExit:
            self.finish('FFmpeg не смог создать видео:\n' + self.error_output[-2000:]); return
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
        self.active = False
        if self.progress is not None:
            self.progress.canceled.disconnect(self.cancel)
            self.progress.close()
        r = self.renderer
        if self.target is not None:
            r.makeCurrent()
            try:
                r.export_framebuffer = None
                self.target = None  # FBO is destroyed while its context is current.
            finally: r.doneCurrent()
        r.state = self.original_state; r.elapsed = self.original_elapsed; r.failed = self.original_failed
        r.export_in_progress = False
        r.export_size = None; r.export_framebuffer = None; r.history_key = None
        r.update()
        if self.temp is not None: self.temp.cleanup()
        if error: QMessageBox.warning(self.parent, 'Ошибка экспорта', error)
        elif not self.cancelled:
            QMessageBox.information(self.parent, 'Экспорт завершён', f'Создано кадров: {self.frame_count}\n{self.options["output"]}')
