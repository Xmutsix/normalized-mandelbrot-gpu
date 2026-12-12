"""Timeline and mouse-editable easing curves for animation."""
import json
import math
import time

from PySide6.QtCore import Qt, QTimer, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPainterPath, QPolygonF
from PySide6.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QDoubleSpinBox, QSlider, QFileDialog, QMessageBox,
    QDialogButtonBox)

from animation import CAMERA, PARAMETERS, Timeline, ease, validate_value


class CurveCanvas(QWidget):
    def __init__(self, points, parent=None):
        super().__init__(parent)
        self.points = list(points)
        self.mode = 'bezier'
        self.drag = None
        self.setMinimumSize(300, 240)

    def pos_for(self, x, y):
        return QPointF(25 + x * (self.width()-50), self.height()-25 - y * (self.height()-50))

    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor('#151b25'))
        p.setPen(QPen(QColor('#44536a'), 1))
        p.drawRect(25, 25, self.width()-50, self.height()-50)
        a, b = self.pos_for(*self.points[:2]), self.pos_for(*self.points[2:])
        if self.mode == 'bezier':
            p.setPen(QPen(QColor('#8e9eaf'), 1, Qt.DashLine))
            p.drawLine(self.pos_for(0, 0), a); p.drawLine(self.pos_for(1, 1), b)
            path = QPainterPath(self.pos_for(0, 0))
            path.cubicTo(a, b, self.pos_for(1, 1))
        else:
            path = QPainterPath(self.pos_for(0, 0))
            for i in range(1, 101):
                x = i / 100.0
                y = (1.0 if x == 1.0 else 0.0) if self.mode == 'hold' else ease(x, self.mode, self.points)
                path.lineTo(self.pos_for(x, y))
        p.setPen(QPen(QColor('#75cffa'), 2)); p.drawPath(path)
        if self.mode == 'bezier':
            p.setBrush(QColor('#ffbd69')); p.setPen(Qt.NoPen)
            p.drawEllipse(a, 6, 6); p.drawEllipse(b, 6, 6)

    def set_mode(self, mode):
        self.mode = mode
        self.update()

    def mousePressEvent(self, event):
        if self.mode != 'bezier': return
        position = event.position()
        d1 = (position - self.pos_for(*self.points[:2])).manhattanLength()
        d2 = (position - self.pos_for(*self.points[2:])).manhattanLength()
        if min(d1, d2) < 25: self.drag = 0 if d1 <= d2 else 1

    def mouseMoveEvent(self, event):
        if self.drag is None: return
        x = max(0., min(1., (event.position().x()-25) / max(1, self.width()-50)))
        y = max(0., min(1., (self.height()-25-event.position().y()) / max(1, self.height()-50)))
        if self.drag == 0: self.points[0:2] = [min(x, self.points[2]), y]
        else: self.points[2:4] = [max(x, self.points[0]), y]
        self.update()

    def mouseReleaseEvent(self, event):
        self.drag = None


class CurveDialog(QDialog):
    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Кривая до следующего ключа')
        layout = QVBoxLayout(self)
        self.mode = QComboBox()
        for title, mode in [('Линейная', 'linear'), ('Кривая Безье', 'bezier'),
                            ('Синусоидальная плавная', 'sine'), ('Удержание', 'hold')]:
            self.mode.addItem(title, mode)
        self.mode.setCurrentIndex(self.mode.findData(key.mode))
        layout.addWidget(self.mode)
        layout.addWidget(QLabel('Перетаскивайте оранжевые точки. Кривая применяется от этого ключа к следующему.'))
        self.canvas = CurveCanvas(key.curve)
        layout.addWidget(self.canvas)
        self.canvas.set_mode(key.mode)
        self.mode.currentIndexChanged.connect(lambda _: self.canvas.set_mode(self.mode.currentData()))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class TimelineSlider(QSlider):
    key_moved = Signal(int, int)
    key_selected = Signal(int)

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.markers = []
        self.drag_marker = None
        self.drag_x = None
        self.setMinimumHeight(32)
        self.setToolTip('Ромб — ключ: нажмите или перетащите. Ползунок — время.')

    def marker_x(self, marker):
        return 10 + (self.width()-20) * (marker-self.minimum()) / max(1, self.maximum()-self.minimum())

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self); painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#47300b'), 1.5))
        painter.setBrush(QColor('#ffbd69'))
        for marker in self.markers:
            x = self.drag_x if marker == self.drag_marker and self.drag_x is not None else self.marker_x(marker)
            y = self.height() / 2
            painter.drawPolygon(QPolygonF([QPointF(x, y-8), QPointF(x+8, y), QPointF(x, y+8), QPointF(x-8, y)]))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.markers:
            x = event.position().x()
            nearest = min(self.markers, key=lambda m: abs(self.marker_x(m)-x))
            if abs(self.marker_x(nearest)-x) <= 9:
                self.drag_marker = nearest
                self.drag_x = self.marker_x(nearest)
                event.accept(); return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_marker is not None:
            self.drag_x = max(10., min(self.width()-10., event.position().x()))
            self.update(); event.accept(); return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drag_marker is not None:
            old = self.drag_marker
            new = round(self.minimum() + (self.drag_x - 10) / max(1, self.width()-20) * (self.maximum()-self.minimum()))
            self.drag_marker = self.drag_x = None
            if abs(new-old) <= 3: self.key_selected.emit(old)
            else: self.key_moved.emit(old, new)
            self.update(); event.accept(); return
        super().mouseReleaseEvent(event)


class TimelinePanel(QWidget):
    def __init__(self, state, on_change, on_export, parent=None):
        super().__init__(parent)
        self.state, self.on_change, self.on_export = state, on_change, on_export
        self.extra_values = lambda: {}
        self.timeline = Timeline()
        self.current = 0.0
        self.play_start = None
        self._playing_tick = False
        self.timer = QTimer(self); self.timer.setInterval(16); self.timer.timeout.connect(self.tick)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel('ТАЙМЛАЙН'))
        self.track = QComboBox(); self.track.addItem('Камера X/Y/масштаб', 'camera')
        for slot in range(4): self.track.addItem(f'Объект {slot+1}: положение X/Y', f'scene_position_{slot}')
        for name, (label, _) in PARAMETERS.items(): self.track.addItem(label, name)
        self.track.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.track)
        for title, action in [('◀ Ключ', lambda: self.jump_key(-1)), ('Ключ ▶', lambda: self.jump_key(1)),
                              ('◆ Ключ', self.add_key), ('Удалить ключ', self.delete_key),
                              ('Кривая…', self.edit_curve), ('Сохранить…', self.save), ('Открыть…', self.load)]:
            button = QPushButton(title); button.clicked.connect(action); top.addWidget(button)
        layout.addLayout(top)
        self.slider = TimelineSlider(); self.slider.setRange(0, 5000)
        self.slider.valueChanged.connect(self.seek_ms)
        self.slider.key_selected.connect(self.slider.setValue)
        self.slider.key_moved.connect(self.move_key)
        layout.addWidget(self.slider)
        bottom = QHBoxLayout()
        self.play_button = QPushButton('▶ Воспроизвести'); self.play_button.clicked.connect(self.toggle_play)
        bottom.addWidget(self.play_button)
        bottom.addWidget(QLabel('Время, с'))
        self.time_box = QDoubleSpinBox(); self.time_box.setDecimals(3); self.time_box.setRange(0, 5); self.time_box.setSingleStep(.1)
        self.time_box.valueChanged.connect(lambda value: self.slider.setValue(round(value * 1000)))
        bottom.addWidget(self.time_box)
        bottom.addWidget(QLabel('Длительность, с'))
        self.duration = QDoubleSpinBox(); self.duration.setRange(.1, 3600); self.duration.setDecimals(3); self.duration.setValue(5)
        self.duration.valueChanged.connect(self.change_duration); bottom.addWidget(self.duration)
        self.export_button = QPushButton('Экспорт видео / кадров…'); self.export_button.clicked.connect(self.export)
        bottom.addWidget(self.export_button)
        self.info = QLabel('Нет ключей'); bottom.addWidget(self.info); bottom.addStretch()
        layout.addLayout(bottom)
        self.refresh()

    def names(self):
        value = self.track.currentData()
        if value == 'camera': return CAMERA
        if value and value.startswith('scene_position_'):
            slot = value.rsplit('_', 1)[1]
            return (f'scene_{slot}_x', f'scene_{slot}_y')
        return (value,)

    def refresh(self):
        times = sorted({key.time for name in self.names() for key in self.timeline.tracks.get(name, [])})
        self.slider.markers = [round(t*1000) for t in times]
        self.slider.update()
        self.info.setText('Ключи: ' + (', '.join(f'{t:g}' for t in times[:12]) + ('…' if len(times)>12 else '') if times else 'нет'))

    def move_key(self, old_ms, new_ms):
        self.stop()
        try:
            if self.timeline.move_keys(self.names(), old_ms / 1000.0, new_ms / 1000.0):
                self.refresh()
                self.slider.setValue(new_ms)
                self.seek_ms(new_ms)
        except ValueError as exc:
            self.refresh()
            self.info.setText(str(exc))

    def jump_key(self, direction):
        times = sorted({key.time for name in self.names() for key in self.timeline.tracks.get(name, [])})
        if direction < 0:
            targets = [t for t in times if t < self.current - .0005]
            if targets: self.slider.setValue(round(targets[-1] * 1000))
        else:
            targets = [t for t in times if t > self.current + .0005]
            if targets: self.slider.setValue(round(targets[0] * 1000))

    def baseline(self):
        values = dict(vars(self.state)); values.update(self.extra_values())
        return values

    def remove_scene_slot(self, slot):
        prefix = f'scene_{slot}_'
        for name in list(self.timeline.tracks):
            if name.startswith(prefix): self.timeline.tracks.pop(name)
        self.refresh()

    def add_key(self):
        self.stop()
        try:
            # Validate the entire group before modifying any of its tracks.
            values = self.baseline()
            for name in self.names():
                if name not in values: raise ValueError('Сначала добавьте соответствующий объект сцены.')
                validate_value(name, values[name])
            for name in self.names(): self.timeline.set_key(name, self.current, values[name])
        except ValueError as exc:
            QMessageBox.warning(self, 'Ключевой кадр', str(exc)); return
        self.refresh()

    def delete_key(self):
        self.stop()
        for name in self.names(): self.timeline.remove_key(name, self.current)
        self.refresh(); self.on_change(self.timeline.evaluate(self.current, self.baseline()))

    def edit_curve(self):
        keys = [k for name in self.names() for k in self.timeline.tracks.get(name, []) if k.time == round(self.current, 3)]
        if not keys:
            QMessageBox.information(self, 'Кривая', 'Сначала поставьте курсор точно на ключ выбранной дорожки.')
            return
        dialog = CurveDialog(keys[0], self)
        if dialog.exec():
            for key in keys:
                key.mode = dialog.mode.currentData(); key.curve = tuple(dialog.canvas.points)
            self.on_change(self.timeline.evaluate(self.current, self.baseline()))

    def seek_ms(self, value):
        self.current = value / 1000.0
        self.time_box.blockSignals(True); self.time_box.setValue(self.current); self.time_box.blockSignals(False)
        self.on_change(self.timeline.evaluate(self.current, self.baseline()))
        if self.play_start is not None and not self._playing_tick: self.play_start = time.monotonic() - self.current

    def toggle_play(self):
        if self.timer.isActive(): self.stop(); return
        if self.current >= self.timeline.duration: self.slider.setValue(0)
        self.play_start = time.monotonic() - self.current
        self.play_button.setText('❚❚ Пауза'); self.timer.start()

    def tick(self):
        elapsed = min(self.timeline.duration, time.monotonic() - self.play_start)
        self.slider.blockSignals(True); self.slider.setValue(round(elapsed * 1000)); self.slider.blockSignals(False)
        self._playing_tick = True
        try: self.seek_ms(round(elapsed * 1000))
        finally: self._playing_tick = False
        if elapsed >= self.timeline.duration: self.stop()

    def stop(self):
        self.timer.stop(); self.play_start = None; self.play_button.setText('▶ Воспроизвести')

    def change_duration(self, value):
        last = max((k.time for keys in self.timeline.tracks.values() for k in keys), default=0)
        if value < last:
            self.duration.blockSignals(True); self.duration.setValue(self.timeline.duration); self.duration.blockSignals(False)
            QMessageBox.warning(self, 'Длительность', 'Сначала удалите ключи за новым концом таймлайна.')
            return
        self.timeline.duration = value
        self.slider.setMaximum(round(value * 1000)); self.time_box.setMaximum(value)
        self.refresh()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Сохранить таймлайн', '', 'Таймлайн (*.json)')
        if path:
            try:
                with open(path, 'w', encoding='utf-8') as f: json.dump(self.timeline.to_dict(), f, ensure_ascii=False, indent=2, allow_nan=False)
            except OSError as exc: QMessageBox.warning(self, 'Ошибка сохранения', str(exc))

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Открыть таймлайн', '', 'Таймлайн (*.json)')
        if not path: return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read(2000001)
            if len(text) > 2000000: raise ValueError('Файл слишком большой')
            timeline = Timeline.from_dict(json.loads(text))
        except (OSError, UnicodeError, ValueError, RecursionError) as exc:
            QMessageBox.warning(self, 'Ошибка загрузки', str(exc)); return
        self.stop(); self.timeline = timeline
        self.duration.blockSignals(True); self.duration.setValue(timeline.duration); self.duration.blockSignals(False)
        self.slider.setMaximum(round(timeline.duration * 1000)); self.time_box.setMaximum(timeline.duration)
        self.slider.setValue(0); self.seek_ms(0); self.refresh()

    def export(self):
        self.stop(); self.on_export(self.timeline)
