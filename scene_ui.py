"""Scene tree and controls; the existing node editor supplies graph snapshots."""
import copy
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QGroupBox, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QTreeWidget, QTreeWidgetItem, QPushButton, QComboBox, QDoubleSpinBox, QSpinBox,
    QCheckBox, QMessageBox)
from fractal_scene import SceneObject, FORMULAS


class ScenePanel(QGroupBox):
    def __init__(self, renderer):
        super().__init__('Fractal Mix — сцена')
        self.renderer = renderer
        self.scene = renderer.scene
        self.loading = False
        layout = QVBoxLayout(self)
        self.enabled = QCheckBox('Включить сцену')
        self.enabled.toggled.connect(self.scene_settings)
        layout.addWidget(self.enabled)
        self.tree = QTreeWidget(); self.tree.setHeaderLabels(['Объекты']); self.tree.setMaximumHeight(145)
        self.tree.currentItemChanged.connect(self.refresh_fields)
        self.tree.itemChanged.connect(self.visibility_changed)
        layout.addWidget(self.tree)
        row = QHBoxLayout()
        self.kind = QComboBox(); self.kind.addItems(FORMULAS); row.addWidget(self.kind)
        add = QPushButton('+'); add.setToolTip('Добавить фрактал'); add.clicked.connect(self.add_object); row.addWidget(add)
        duplicate = QPushButton('⧉'); duplicate.setToolTip('Дублировать'); duplicate.clicked.connect(self.duplicate); row.addWidget(duplicate)
        delete = QPushButton('−'); delete.setToolTip('Удалить'); delete.clicked.connect(self.delete); row.addWidget(delete)
        layout.addLayout(row)
        form = QFormLayout(); layout.addLayout(form)
        self.mode = QComboBox(); self.mode.addItems(['По всей плоскости', 'Локально'])
        self.mode.currentIndexChanged.connect(self.scene_settings); form.addRow('Влияние:', self.mode)
        self.coupling = self.spin(0, 1, .25, .05, 3); self.coupling.valueChanged.connect(self.scene_settings); form.addRow('Связь:', self.coupling)
        self.move_object = QCheckBox('ЛКМ перемещает выбранный объект'); layout.addWidget(self.move_object)
        self.fields = {}
        for name, label, lo, hi, default, step, decimals in [
            ('x','Положение X:',-1000000,1000000,0,.1,12), ('y','Положение Y:',-1000000,1000000,0,.1,12),
            ('scale','Масштаб:',.000001,1000000,1,.1,6), ('c_x','Julia Re(c):',-100,100,-.8,.01,12),
            ('c_y','Julia Im(c):',-100,100,.156,.01,12), ('radius','Радиус локально:',.000001,1000000,2,.1,6),
            ('softness','Плавность края:',0,1,.5,.05,3)]:
            spin = self.spin(lo, hi, default, step, decimals)
            spin.valueChanged.connect(self.field_changed); self.fields[name]=spin; form.addRow(label,spin)
        self.iterations = QSpinBox(); self.iterations.setRange(1,2048); self.iterations.valueChanged.connect(self.field_changed)
        form.addRow('Итерации:', self.iterations)
        note = QLabel('Граф узлов добавляется как копия текущего применённого графа. Номер объекта соответствует дорожкам таймлайна. Сцена использует общую нормализацию. ζ работает в FP32, итерации могут быть медленными.')
        note.setWordWrap(True); layout.addWidget(note)
        self.refresh_fields()

    @staticmethod
    def spin(lo, hi, value, step, decimals):
        w = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(decimals); w.setSingleStep(step); w.setValue(value); return w

    def selected_index(self):
        item=self.tree.currentItem()
        return self.tree.indexOfTopLevelItem(item) if item else -1

    def selected_object(self):
        i=self.selected_index()
        return self.scene.objects[i] if 0 <= i < len(self.scene.objects) else None

    def rebuild(self, selected):
        self.loading=True
        try:
            self.tree.clear()
            for obj in self.scene.objects:
                item=QTreeWidgetItem([f'{obj.slot+1}: {obj.name}']); item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked if obj.enabled else Qt.Unchecked); self.tree.addTopLevelItem(item)
            if self.scene.objects: self.tree.setCurrentItem(self.tree.topLevelItem(min(selected,len(self.scene.objects)-1)))
        finally: self.loading=False
        self.refresh_fields()

    def structural_change(self, action, selection):
        old=copy.deepcopy(self.scene.objects)
        try:
            action()
            self.renderer.update_scene_program()
        except Exception as exc:
            self.scene.objects=old
            QMessageBox.warning(self, 'Сцена', str(exc))
        self.rebuild(selection)

    def add_object(self):
        kind=self.kind.currentIndex()
        obj=SceneObject(name=FORMULAS[kind], formula=kind,
                        iterations=min(2048,max(1,self.renderer.state.iterations)),
                        graph=copy.deepcopy(self.renderer.custom_graph))
        self.structural_change(lambda: self.scene.add(obj), len(self.scene.objects))

    def duplicate(self):
        i=self.selected_index()
        if i>=0: self.structural_change(lambda: self.scene.duplicate(i),len(self.scene.objects))

    def delete(self):
        i=self.selected_index()
        if i>=0:
            obj=self.scene.objects[i]
            timeline=getattr(self, 'timeline_panel', None)
            if timeline and any(name.startswith(f'scene_{obj.slot}_') for name in timeline.timeline.tracks):
                if QMessageBox.question(self, 'Удаление объекта', 'Удалить объект и все его ключи анимации?') != QMessageBox.Yes: return
            self.structural_change(lambda: self.scene.objects.pop(i), i)
            if obj not in self.scene.objects and timeline: timeline.remove_scene_slot(obj.slot)

    def refresh_fields(self, *_):
        if self.loading: return
        self.loading=True
        try:
            obj=self.selected_object()
            for name, w in self.fields.items():
                w.setEnabled(obj is not None)
                if obj is not None: w.setValue(getattr(obj,name))
            self.iterations.setEnabled(obj is not None)
            if obj is not None: self.iterations.setValue(obj.iterations)
        finally: self.loading=False

    def field_changed(self, *_):
        if self.loading: return
        obj=self.selected_object()
        if obj is None: return
        for name,w in self.fields.items(): setattr(obj,name,w.value())
        obj.iterations=self.iterations.value()
        self.renderer.scene_changed()

    def visibility_changed(self, item, column):
        if self.loading: return
        i=self.tree.indexOfTopLevelItem(item)
        if 0<=i<len(self.scene.objects):
            self.scene.objects[i].enabled=item.checkState(0)==Qt.Checked
            self.renderer.scene_changed()

    def scene_settings(self, *_):
        if self.loading: return
        self.scene.enabled=self.enabled.isChecked(); self.scene.local=self.mode.currentIndex()==1
        self.scene.coupling=self.coupling.value()
        self.renderer.scene_changed()
