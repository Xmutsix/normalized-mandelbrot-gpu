"""Qt lifecycle and export orchestration tests; no GPU required."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    from PySide6.QtWidgets import QApplication, QWidget
    from timeline_ui import TimelinePanel
    import animation_export
except ImportError:
    QApplication = None

from animation import Timeline


@unittest.skipIf(QApplication is None, 'PySide6 or its system libraries unavailable')
class TimelineUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def test_camera_key_seek_and_playback(self):
        state = SimpleNamespace(center_x=0., center_y=0., zoom=1.)
        def apply(values):
            for name, value in values.items(): setattr(state, name, value)
        panel = TimelinePanel(state, apply, lambda _: None)
        panel.add_key()
        panel.slider.setValue(5000)
        state.center_x = 10.; state.zoom = 100.
        panel.add_key()
        panel.slider.setValue(2500)
        self.assertAlmostEqual(state.center_x, 10. * (1. - .1) / (1. - .01))
        self.assertAlmostEqual(state.zoom, 10.)
        panel.jump_key(1)
        self.assertEqual(panel.current, 5.)
        panel.toggle_play(); self.assertTrue(panel.timer.isActive())
        panel.stop(); self.assertFalse(panel.timer.isActive())
        panel.close()

    def test_drag_key_moves_camera_group(self):
        from PySide6.QtCore import Qt, QPoint
        from PySide6.QtTest import QTest
        state = SimpleNamespace(center_x=0., center_y=0., zoom=1.)
        def apply(values):
            for name, value in values.items(): setattr(state, name, value)
        panel = TimelinePanel(state, apply, lambda _: None)
        panel.show(); self.qt.processEvents()
        panel.add_key()
        panel.slider.setValue(5000)
        state.center_x = 1.; state.zoom = 10.; panel.add_key()
        slider = panel.slider
        y = slider.height() // 2
        start = QPoint(round(slider.marker_x(0)), y)
        end = QPoint(round(slider.marker_x(2500)), y)
        QTest.mousePress(slider, Qt.LeftButton, Qt.NoModifier, start)
        QTest.mouseMove(slider, end)
        QTest.mouseRelease(slider, Qt.LeftButton, Qt.NoModifier, end)
        times = [keys[0].time for name, keys in panel.timeline.tracks.items() if name in ('center_x', 'center_y', 'zoom')]
        self.assertTrue(all(abs(t - 2.5) < .03 for t in times))
        panel.close()

    def test_export_uses_frame_times_samples_and_restores_state(self):
        class Renderer:
            def __init__(self):
                self.state = SimpleNamespace(center_x=0.)
                self.elapsed = 17.; self.failed = False
                self.history_key = None; self.records = []
            def makeCurrent(self): pass
            def doneCurrent(self): pass
            def update(self): pass
            def paintGL(self):
                self.records.append((self.elapsed, self.state.center_x, self.export_tile, self.export_tile_last))
        class Image:
            def isNull(self): return False
            def save(self, path, fmt):
                with open(path, 'wb') as f: f.write(b'fake image')
                return True
        class Target:
            def __init__(self, width, height): self.width, self.height = width, height
            def isValid(self): return True
            def toImage(self): return Image()
        with tempfile.TemporaryDirectory() as directory:
            timeline = Timeline(.1)
            timeline.set_key('center_x', 0., 0.); timeline.set_key('center_x', .1, 10.)
            renderer = Renderer(); original = renderer.state
            options = dict(video=False, output=directory, width=64, height=64, fps=20, samples=2, tile_size=32)
            pending = []
            parent = QWidget()
            with patch.object(animation_export, 'QOpenGLFramebufferObject', Target), \
                 patch.object(animation_export.QTimer, 'singleShot', side_effect=lambda _, cb: pending.append(cb)), \
                 patch.object(animation_export.QMessageBox, 'information'), \
                 patch.object(animation_export.QMessageBox, 'warning') as warning:
                job = animation_export.AnimationExport(renderer, timeline, options, parent)
                job.start()
                while pending: pending.pop(0)()
                warning.assert_not_called()
            self.assertEqual(len(renderer.records), 16)
            tiles = [(0,0,32,32), (32,0,32,32), (0,32,32,32), (32,32,32,32)]
            for i, (elapsed, x, tile, last) in enumerate(renderer.records):
                self.assertEqual((elapsed, x), (0., 0.) if i < 8 else (.05, 5.))
                self.assertEqual(tile, tiles[i % 4])
                self.assertEqual(last, i % 4 == 3)
            self.assertIs(renderer.state, original)
            self.assertEqual(renderer.elapsed, 17.)
            self.assertFalse(renderer.export_in_progress)
            self.assertEqual(sorted(os.listdir(directory)), ['000000.png', '000001.png'])
            parent.close()

    def test_cancel_between_tiles_restores_renderer_and_does_not_save_partial_frame(self):
        class Renderer:
            def __init__(self):
                self.state = SimpleNamespace(center_x=1.)
                self.elapsed = 12.; self.failed = False; self.history_key = None; self.records = []
            def makeCurrent(self): pass
            def doneCurrent(self): pass
            def update(self): pass
            def paintGL(self): self.records.append(self.export_tile)
        class Target:
            def __init__(self, width, height): pass
            def isValid(self): return True
            def toImage(self): raise AssertionError('Partial frame should not be read')
        with tempfile.TemporaryDirectory() as directory:
            renderer=Renderer(); original=renderer.state; parent=QWidget(); pending=[]
            options=dict(video=False, output=directory, width=64, height=64, fps=20, samples=2, tile_size=32)
            with patch.object(animation_export, 'QOpenGLFramebufferObject', Target), \
                 patch.object(animation_export.QTimer, 'singleShot', side_effect=lambda _, cb: pending.append(cb)), \
                 patch.object(animation_export.QMessageBox, 'information'), \
                 patch.object(animation_export.QMessageBox, 'warning') as warning:
                job=animation_export.AnimationExport(renderer, Timeline(.1), options, parent)
                job.start(); pending.pop(0)(); job.cancel()
                while pending: pending.pop(0)()
                warning.assert_not_called()
            self.assertEqual(len(renderer.records), 1)
            self.assertIs(renderer.state, original)
            self.assertEqual(renderer.elapsed, 12.)
            self.assertFalse(renderer.export_in_progress)
            self.assertIsNone(renderer.export_tile)
            self.assertEqual(os.listdir(directory), [])
            parent.close()

if __name__ == '__main__': unittest.main()
