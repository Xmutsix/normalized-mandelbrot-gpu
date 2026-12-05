"""Interactive Qt node editor for the complex iteration graph."""
import copy
import json

from PySide6.QtCore import Qt, QPointF, QThread, Signal
from PySide6.QtGui import QColor, QBrush, QPen, QPainterPath, QPainter
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QGraphicsScene, QGraphicsView, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsSimpleTextItem, QGraphicsItem, QFileDialog, QMessageBox, QInputDialog,
    QListWidget, QSpinBox, QSplitter, QWidget)

from node_graph import OPERATIONS, MAX_NODES, GraphError, compile_glsl, load_graph, make_preset
from graph_randomizer import generate_candidates


class RandomizerWorker(QThread):
    progress = Signal(int, int, int)
    result = Signal(object, int, bool, str)

    def __init__(self, count, seed, parent=None):
        super().__init__(parent)
        self.count, self.seed = count, seed

    def run(self):
        try:
            graphs, attempts, cancelled = generate_candidates(
                self.count, self.seed, cancelled=self.isInterruptionRequested,
                progress=lambda n, total, tries: self.progress.emit(n, total, tries))
            self.result.emit(graphs, attempts, cancelled, '')
        except Exception as exc:
            self.result.emit([], 0, False, str(exc))


class Port(QGraphicsEllipseItem):
    def __init__(self, editor, node_id, slot, parent):
        super().__init__(-7, -7, 14, 14, parent)
        self.editor, self.node_id, self.slot = editor, node_id, slot
        self.setBrush(QBrush(QColor('#5ac8fa' if slot is None else '#ffbd69')))
        self.setPen(QPen(QColor('#111820'), 1.5))
        self.setZValue(3)
        self.setToolTip('Выход' if slot is None else f'Вход {slot + 1}')

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.editor.port_clicked(self.node_id, self.slot)
            event.accept()
        else:
            super().mousePressEvent(event)


class NodeItem(QGraphicsRectItem):
    WIDTH = 180
    def __init__(self, editor, data):
        self.editor, self.data = editor, data
        count = len(data['inputs'])
        super().__init__(0, 0, self.WIDTH, max(70, 48 + count * 26))
        self.setBrush(QBrush(QColor('#252d3a')))
        self.setPen(QPen(QColor('#7891aa'), 1.3))
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges)
        title = QGraphicsSimpleTextItem(f"{OPERATIONS[data['type']][0]}  #{data['id']}", self)
        title.setBrush(QBrush(QColor('#f1f5fa')))
        title.setPos(12, 8)
        self.inputs = []
        for i in range(count):
            port = Port(editor, data['id'], i, self)
            port.setPos(0, 44 + i * 26)
            label = QGraphicsSimpleTextItem(f'Вход {i + 1}', self)
            label.setBrush(QBrush(QColor('#b8c8d8')))
            label.setPos(12, 33 + i * 26)
            self.inputs.append(port)
        self.output = None
        if data['type'] != 'output':
            self.output = Port(editor, data['id'], None, self)
            self.output.setPos(self.WIDTH, 40)
        if data['type'] == 'constant':
            self.value_label = QGraphicsSimpleTextItem('', self)
            self.value_label.setBrush(QBrush(QColor('#b8c8d8')))
            self.value_label.setPos(12, 38)
            self.refresh_value()
        self.setPos(data.get('x', 0), data.get('y', 0))

    def refresh_value(self):
        x, y = self.data['value']
        self.value_label.setText(f'{x:g} + {y:g}i  (двойной клик)')

    def itemChange(self, change, value):
        result = super().itemChange(change, value)
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.data['x'], self.data['y'] = value.x(), value.y()
            self.editor.update_edges()
        return result

    def mouseDoubleClickEvent(self, event):
        if self.data['type'] == 'constant':
            old = self.data['value']
            x, ok = QInputDialog.getDouble(self.editor, 'Константа', 'Действительная часть', old[0], -10000, 10000, 6)
            if not ok: return
            y, ok = QInputDialog.getDouble(self.editor, 'Константа', 'Мнимая часть', old[1], -10000, 10000, 6)
            if ok:
                self.data['value'] = [x, y]
                self.refresh_value()
        else:
            super().mouseDoubleClickEvent(event)


class GraphEditor(QDialog):
    def __init__(self, graph, parent=None, apply_callback=None, preview_factory=None, candidates=None):
        super().__init__(parent)
        self.apply_callback = apply_callback
        self.preview_factory = preview_factory
        self.preview = None
        self.worker = None
        self.candidates = copy.deepcopy(candidates or [])
        self.setWindowTitle('Редактор узлов: z следующей итерации')
        self.resize(1450, 800)
        self.graph = copy.deepcopy(graph)
        self.pending_source = None
        self.items_by_id, self.edges = {}, []
        layout = QVBoxLayout(self)
        label = QLabel('Нажмите синий выход, затем оранжевый вход. Перетаскивайте узлы; выберите и удалите узел кнопкой. Константа: двойной клик.')
        label.setWordWrap(True)
        layout.addWidget(label)
        bar = QHBoxLayout()
        self.types = QComboBox()
        for kind, (title, _) in OPERATIONS.items():
            if kind != 'output': self.types.addItem(title, kind)
        bar.addWidget(self.types)
        for title, callback in [('Добавить узел', self.add_node), ('Удалить выбранное', self.delete_selected),
                                ('Отключить входы', self.disconnect_selected), ('Сохранить', self.save), ('Открыть', self.load)]:
            button = QPushButton(title); button.clicked.connect(callback); bar.addWidget(button)
        layout.addLayout(bar)
        presets = QHBoxLayout()
        presets.addWidget(QLabel('Примеры:'))
        for title, name in [('Мандельброт', 'mandelbrot'), ('Кубический', 'cubic'), ('Burning Ship', 'burning_ship'), ('Tricorn', 'tricorn')]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, key=name: self.use_preset(key))
            presets.addWidget(button)
        layout.addLayout(presets)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setDragMode(QGraphicsView.RubberBandDrag)
        self.view.setBackgroundBrush(QBrush(QColor('#111820')))
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.addWidget(QLabel('Рандомайзер'))
        settings = QHBoxLayout()
        self.random_count = QSpinBox(); self.random_count.setRange(1, 100); self.random_count.setValue(100)
        self.random_seed = QSpinBox(); self.random_seed.setRange(0, 2147483647); self.random_seed.setValue(1)
        settings.addWidget(QLabel('Количество')); settings.addWidget(self.random_count)
        settings.addWidget(QLabel('Seed')); settings.addWidget(self.random_seed)
        side.addLayout(settings)
        random_buttons = QHBoxLayout()
        self.generate_button = QPushButton('Сгенерировать')
        self.generate_button.clicked.connect(self.generate_random)
        self.stop_button = QPushButton('Остановить')
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.cancel_generation)
        random_buttons.addWidget(self.generate_button); random_buttons.addWidget(self.stop_button)
        side.addLayout(random_buttons)
        self.random_status = QLabel('Генерация и проверка выполняются на CPU.')
        self.random_status.setWordWrap(True)
        side.addWidget(self.random_status)
        self.candidate_list = QListWidget()
        self.candidate_list.currentRowChanged.connect(self.preview_candidate)
        side.addWidget(self.candidate_list, 1)
        navigation = QHBoxLayout()
        previous = QPushButton('◀'); previous.clicked.connect(lambda: self.move_candidate(-1))
        following = QPushButton('▶'); following.clicked.connect(lambda: self.move_candidate(1))
        load_button = QPushButton('Загрузить в редактор')
        load_button.clicked.connect(self.load_candidate)
        navigation.addWidget(previous); navigation.addWidget(following); navigation.addWidget(load_button)
        side.addLayout(navigation)
        self.preview_status = QLabel('Предпросмотр использует настройки основного окна.')
        self.preview_status.setWordWrap(True)
        side.addWidget(self.preview_status)
        self.preview_holder = QVBoxLayout()
        side.addLayout(self.preview_holder)
        panel.setMinimumWidth(340)
        split.addWidget(panel); split.setStretchFactor(0, 3); split.setStretchFactor(1, 1)
        layout.addWidget(split)
        self.status = QLabel('')
        layout.addWidget(self.status)
        bottom = QHBoxLayout()
        apply_button = QPushButton('Применить граф')
        apply_button.clicked.connect(self.apply_graph)
        cancel_button = QPushButton('Отмена')
        cancel_button.clicked.connect(self.reject)
        bottom.addStretch(); bottom.addWidget(apply_button); bottom.addWidget(cancel_button)
        layout.addLayout(bottom)
        self.rebuild()
        self.populate_candidates()

    def generate_random(self):
        if self.worker is not None:
            return
        self.generate_button.setEnabled(False)
        self.random_count.setEnabled(False)
        self.random_seed.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.random_status.setText('Поиск и проверка кандидатов…')
        self.worker = RandomizerWorker(self.random_count.value(), self.random_seed.value(), self)
        self.worker.progress.connect(self.show_random_progress)
        self.worker.result.connect(self.receive_candidates)
        self.worker.finished.connect(self.randomizer_finished)
        self.worker.start()

    def cancel_generation(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.stop_button.setEnabled(False)
            self.random_status.setText('Остановка…')

    def show_random_progress(self, count, total, attempts):
        self.random_status.setText(f'Подобрано {count}/{total}; проверено {attempts}.')

    def receive_candidates(self, graphs, attempts, cancelled, error):
        if error:
            self.random_status.setText('Ошибка генерации: ' + error)
            return  # Preserve the previous list.
        if not graphs:
            self.random_status.setText('Нет подходящих кандидатов. Прежний список сохранён.')
            return
        self.candidates = graphs
        self.populate_candidates()
        suffix = ' Остановлено пользователем.' if cancelled else ''
        self.random_status.setText(f'Найдено {len(graphs)} из {self.random_count.value()}, проверено {attempts}.{suffix}')

    def randomizer_finished(self):
        worker = self.worker
        self.worker = None
        self.generate_button.setEnabled(True)
        self.random_count.setEnabled(True)
        self.random_seed.setEnabled(True)
        self.stop_button.setEnabled(False)
        if worker is not None: worker.deleteLater()

    def populate_candidates(self):
        self.candidate_list.blockSignals(True)
        self.candidate_list.clear()
        for i, graph in enumerate(self.candidates):
            self.candidate_list.addItem(f"#{i+1:03d}  ·  {len(graph['nodes'])} узлов")
        self.candidate_list.blockSignals(False)
        if self.candidates:
            self.candidate_list.setCurrentRow(0)
        else:
            self.preview_status.setText('После генерации здесь появится предпросмотр.')

    def preview_candidate(self, row):
        if row < 0 or row >= len(self.candidates): return
        graph = self.candidates[row]
        if self.preview_factory is None:
            self.preview_status.setText('Предпросмотр GPU недоступен; граф можно загрузить в редактор.')
            return
        try:
            if self.preview is None:
                self.preview = self.preview_factory()
                self.preview_holder.addWidget(self.preview)
            if self.preview.failed:
                self.preview_status.setText('Предпросмотр GPU не запустился. Подробности в журнале; граф можно загрузить в редактор.')
                return
            if self.preview.opengl_ready:
                self.preview.apply_custom_graph(copy.deepcopy(graph))
            else:
                # initializeGL compiles the graph when the widget is first shown.
                self.preview.custom_graph = copy.deepcopy(graph)
                self.preview.update()
            self.preview_status.setText(f'Кандидат #{row + 1}. Предпросмотр: параметры основного окна, до 8 выборок.')
        except Exception as exc:
            self.preview_status.setText('Ошибка GPU-предпросмотра: ' + str(exc))

    def move_candidate(self, delta):
        if self.candidates:
            self.candidate_list.setCurrentRow(max(0, min(len(self.candidates)-1, self.candidate_list.currentRow() + delta)))

    def load_candidate(self):
        index = self.candidate_list.currentRow()
        if 0 <= index < len(self.candidates):
            self.graph = copy.deepcopy(self.candidates[index])
            self.rebuild()
            self.status.setText(f'Кандидат #{index + 1} загружен. Для рендера нажмите «Применить граф».')

    def done(self, result):
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()
        super().done(result)

    def rebuild(self):
        self.scene.clear()
        self.items_by_id, self.edges = {}, []
        self.pending_source = None
        for data in self.graph['nodes']:
            item = NodeItem(self, data)
            self.scene.addItem(item)
            self.items_by_id[data['id']] = item
        self.update_edges()
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-100, -100, 300, 200))
        self.status.setText('Выберите выход и вход для соединения.')

    def update_edges(self):
        if not hasattr(self, 'scene'): return
        for edge in self.edges: self.scene.removeItem(edge)
        self.edges = []
        for item in self.items_by_id.values():
            for i, source in enumerate(item.data['inputs']):
                if source not in self.items_by_id: continue
                start_item = self.items_by_id[source].output
                if start_item is None: continue
                a, b = start_item.scenePos(), item.inputs[i].scenePos()
                path = QPainterPath(a)
                dx = max(50.0, abs(b.x() - a.x()) * 0.5)
                path.cubicTo(QPointF(a.x()+dx, a.y()), QPointF(b.x()-dx, b.y()), b)
                edge = self.scene.addPath(path, QPen(QColor('#71c8e8'), 2.0))
                edge.setZValue(-1)
                self.edges.append(edge)

    def port_clicked(self, ident, slot):
        if slot is None:
            self.pending_source = ident
            self.status.setText(f'Выход узла #{ident} выбран. Нажмите вход.')
        elif self.pending_source is None:
            self.status.setText('Сначала выберите синий выход.')
        else:
            self.items_by_id[ident].data['inputs'][slot] = self.pending_source
            self.pending_source = None
            self.update_edges()
            self.status.setText('Связь создана. Новый источник заменяет старую связь.')

    def add_node(self):
        if len(self.graph['nodes']) >= MAX_NODES:
            self.status.setText('Достигнут предел узлов.'); return
        kind = self.types.currentData()
        used = {n['id'] for n in self.graph['nodes']}
        ident = next(i for i in range(MAX_NODES + 1) if i not in used)
        point = self.view.mapToScene(self.view.viewport().rect().center())
        node = {'id': ident, 'type': kind, 'inputs': [None] * OPERATIONS[kind][1],
                'value': [0.0, 0.0], 'x': point.x(), 'y': point.y()}
        self.graph['nodes'].append(node)
        item = NodeItem(self, node); self.scene.addItem(item); self.items_by_id[ident] = item
        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-100, -100, 300, 200))

    def delete_selected(self):
        ids = {item.data['id'] for item in self.scene.selectedItems()
               if isinstance(item, NodeItem) and item.data['type'] != 'output'}
        self.graph['nodes'] = [n for n in self.graph['nodes'] if n['id'] not in ids]
        for node in self.graph['nodes']:
            node['inputs'] = [None if source in ids else source for source in node['inputs']]
        self.rebuild()

    def disconnect_selected(self):
        for item in self.scene.selectedItems():
            if isinstance(item, NodeItem): item.data['inputs'] = [None] * len(item.data['inputs'])
        self.pending_source = None
        self.update_edges()

    def use_preset(self, name):
        self.graph = make_preset(name); self.rebuild()

    def save(self):
        try: compile_glsl(self.graph)
        except GraphError as exc:
            QMessageBox.warning(self, 'Ошибка графа', str(exc)); return
        path, _ = QFileDialog.getSaveFileName(self, 'Сохранить граф', '', 'Граф фрактала (*.json)')
        if path:
            try:
                with open(path, 'w', encoding='utf-8') as file: json.dump(self.graph, file, ensure_ascii=False, indent=2, allow_nan=False)
            except OSError as exc: QMessageBox.warning(self, 'Ошибка сохранения', str(exc))

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Открыть граф', '', 'Граф фрактала (*.json)')
        if path:
            try:
                with open(path, 'r', encoding='utf-8') as file: graph = load_graph(file.read(100001))
                self.graph = graph; self.rebuild()
            except (OSError, UnicodeError, GraphError) as exc: QMessageBox.warning(self, 'Ошибка загрузки', str(exc))

    def apply_graph(self):
        try:
            compile_glsl(self.graph)
            if self.apply_callback is not None:
                self.apply_callback(copy.deepcopy(self.graph))
        except Exception as exc:
            QMessageBox.warning(self, 'Ошибка графа или GPU', str(exc)); return
        self.accept()
