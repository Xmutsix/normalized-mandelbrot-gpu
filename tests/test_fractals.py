"""GPU smoke tests; run with QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests."""
import ast
import os
import pathlib
import struct
import unittest

from node_graph import make_preset, compile_glsl

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication, QWidget
    import normalized_mandelbrot_gpu as app
except ImportError:
    app = None

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "normalized_mandelbrot_gpu.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
SHADERS = {node.targets[0].id: ast.literal_eval(node.value)
           for node in TREE.body if isinstance(node, ast.Assign)
           and isinstance(node.targets[0], ast.Name)
           and node.targets[0].id in ("VERTEX_SHADER", "FRAGMENT_SHADER", "DISPLAY_SHADER")}


# Test the sampling sequence without importing Qt or creating an OpenGL context.
sequence_namespace = {}
sequence_nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef)
                  and n.name in ("halton", "sample_offset")]
exec(compile(ast.Module(body=sequence_nodes, type_ignores=[]), str(SOURCE), "exec"), sequence_namespace)


class SourceTest(unittest.TestCase):
    def test_subpixel_sequence_is_bounded_and_reproducible(self):
        offset = sequence_namespace["sample_offset"]
        self.assertEqual(offset(0), (0.0, 0.0))
        points = [offset(i) for i in range(64)]
        self.assertEqual(len(set(points)), 64)
        self.assertTrue(all(-0.5 <= x < 0.5 and -0.5 <= y < 0.5 for x, y in points))


    def test_shader_contains_all_formula_and_plane_branches(self):
        shader = SHADERS["FRAGMENT_SHADER"]
        for index in range(1, 8):
            self.assertIn(f"u_formula == {index}", shader)
        for index in range(6):
            self.assertIn(f"u_plane == {index}", shader)
        for index in range(8, 12):
            self.assertIn(f"u_formula == {index}", shader)

    def test_python_compiles(self):
        compile(TREE, str(SOURCE), "exec")

    def test_editor_does_not_use_nested_modal_exec(self):
        controls = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'Controls')
        editor = next(n for n in controls.body if isinstance(n, ast.FunctionDef) and n.name == 'edit_graph')
        calls = [n.func.attr for n in ast.walk(editor) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertNotIn('exec', calls)
        self.assertIn('show', calls)
        self.assertIn('setWindowModality', calls)


@unittest.skipIf(app is None, "PySide6 or its system libraries unavailable")
class ControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def test_graph_editor_connections_and_cancel(self):
        from graph_editor import GraphEditor
        dialog = GraphEditor(make_preset('mandelbrot'))
        dialog.port_clicked(0, None)
        dialog.port_clicked(3, 0)
        self.assertEqual(dialog.items_by_id[3].data['inputs'][0], 0)
        dialog.items_by_id[1].setSelected(True)
        dialog.delete_selected()
        self.assertNotIn(1, dialog.items_by_id)
        dialog.use_preset('burning_ship')
        self.assertIn('abs(n0)', compile_glsl(dialog.graph))
        dialog.close()

    def test_randomizer_list_and_load_without_gpu(self):
        from graph_editor import GraphEditor
        from graph_randomizer import generate_candidates
        graphs, attempts, _ = generate_candidates(3, 1)
        dialog = GraphEditor(make_preset('mandelbrot'))
        original = dialog.graph
        dialog.receive_candidates(graphs, attempts, False, '')
        self.assertEqual(dialog.candidate_list.count(), 3)
        self.assertEqual(dialog.graph, original)  # Preview does not replace the draft.
        dialog.move_candidate(1)
        self.assertEqual(dialog.candidate_list.currentRow(), 1)
        dialog.load_candidate()
        self.assertEqual(dialog.graph, graphs[1])
        self.assertIsNot(dialog.graph, graphs[1])
        dialog.close()

    def test_modeless_editor_lifecycle_and_apply(self):
        from PySide6.QtCore import Qt
        from graph_randomizer import generate_candidates
        class FakeFractal(QWidget):
            def __init__(self):
                super().__init__()
                self.custom_graph = make_preset('mandelbrot')
                self.applied = []
            def apply_custom_graph(self, graph):
                self.custom_graph = graph
                self.applied.append(graph)
        class FakePreview(QWidget):
            def __init__(self):
                super().__init__()
                self.failed = True
        state = app.FractalState()
        fractal = FakeFractal()
        controls = app.Controls(state, fractal)
        controls.create_graph_preview = FakePreview
        controls.show()
        controls.formula.setCurrentIndex(12)
        dialog = controls.graph_editor
        self.assertIsNotNone(dialog)
        self.assertFalse(dialog.isModal())
        self.assertEqual(dialog.windowModality(), Qt.NonModal)
        self.assertIsNone(self.qt.activeModalWidget())
        controls.edit_graph()
        self.assertIs(controls.graph_editor, dialog)
        graphs, attempts, _ = generate_candidates(2, 1)
        dialog.receive_candidates(graphs, attempts, False, '')
        dialog.load_candidate()
        controls.formula.setCurrentIndex(3)  # Main window remains usable.
        dialog.apply_graph()
        self.assertEqual(state.formula, 12)
        self.assertEqual(fractal.applied[-1], graphs[0])
        self.assertIsNone(controls.graph_editor)
        self.assertEqual(controls.random_candidates, graphs)
        controls.edit_graph()
        self.assertEqual(controls.graph_editor.candidates, graphs)
        controls.graph_editor.generate_random()
        worker = controls.graph_editor.worker
        controls.graph_editor.reject()
        self.assertFalse(worker.isRunning())
        self.assertIsNone(controls.graph_editor)
        controls.close()

    def test_new_controls_update_state(self):
        state = app.FractalState()
        controls = app.Controls(state, QWidget())
        controls.formula.setCurrentIndex(3)
        controls.plane.setCurrentIndex(1)
        self.assertEqual((state.formula, state.plane), (3, 1))
        self.assertAlmostEqual(controls._slider_to_strength(-1000), -10000)
        self.assertAlmostEqual(controls._slider_to_strength(1000), 10000)
        controls.formula.setCurrentIndex(8)
        self.assertEqual((controls.iterations.minimum(), controls.iterations.maximum(), state.iterations), (0, 16, 5))
        self.assertFalse(controls.normalization.isEnabled())
        controls.iterations.setValue(2)
        controls.geometry_ratio.setValue(2.4)
        controls.formula.setCurrentIndex(9)
        self.assertEqual(state.iterations, 2)
        self.assertEqual(state.geometry_ratio, 3.0)
        controls.geometry_ratio.setValue(3.4)
        controls.formula.setCurrentIndex(8)
        self.assertAlmostEqual(state.geometry_ratio, 2.4)
        controls.formula.setCurrentIndex(0)
        self.assertEqual(state.iterations, 100)
        self.assertTrue(controls.normalization.isEnabled())
        controls.formula.setCurrentIndex(9)
        self.assertEqual(state.iterations, 2)
        self.assertAlmostEqual(state.geometry_ratio, 3.4)
        controls.close()


class ShaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import moderngl
            cls.ctx = moderngl.create_standalone_context(backend="egl", require=330)
        except Exception as exc:
            raise unittest.SkipTest(f"EGL/moderngl unavailable: {exc}")
        fragment = SHADERS["FRAGMENT_SHADER"].replace('// CUSTOM_GRAPH_BODY', compile_glsl(make_preset('mandelbrot')))
        cls.program = cls.ctx.program(vertex_shader=SHADERS["VERTEX_SHADER"], fragment_shader=fragment)
        cls.vao = cls.ctx.vertex_array(cls.program, [])

    def render(self, **overrides):
        defaults = dict(u_resolution=(48., 48.), u_center=(-0.5, 0.), u_scale=2.,
                        u_iterations=40, u_normalization=0, u_strength=1.,
                        u_allow_reflection=True, u_initial=0, u_color_mode=0,
                        u_time=0., u_animate=False, u_formula=0, u_plane=0,
                        u_fixed_c=(-0.8, 0.156), u_fixed_z=(0., 0.),
                        u_geometry_ratio=2. if overrides.get("u_formula") == 8 else 3.,
                        u_geometry_rotation=0., u_jitter=(0., 0.), u_sample_count=0,
                        u_history=0, u_palette=0, u_color_low=(0., 0., 0.),
                        u_color_high=(1., 1., 1.), u_threshold=0.5)
        history_color = overrides.pop("history_color", (0., 0., 0., 1.))
        defaults.update(overrides)
        for name, value in defaults.items():
            self.program[name].value = value
        size = tuple(int(v) for v in defaults["u_resolution"])
        history = self.ctx.texture(size, 4, data=struct.pack("4f", *history_color) * (size[0] * size[1]), dtype="f4")
        history.use(location=0)
        texture = self.ctx.texture(size, 4)
        framebuffer = self.ctx.framebuffer(color_attachments=[texture])
        framebuffer.use()
        self.vao.render(vertices=3)
        data = framebuffer.read(components=3)
        framebuffer.release()
        texture.release()
        history.release()
        return data

    def test_tiled_accumulation_matches_full_frame_on_gpu(self):
        from render_tiles import TileSchedule
        width, height, samples = 47, 39, 4
        defaults = dict(u_resolution=(float(width), float(height)), u_center=(-.5, 0.), u_scale=2.,
                        u_iterations=40, u_normalization=0, u_strength=1., u_allow_reflection=True,
                        u_initial=0, u_color_mode=0, u_time=0., u_animate=False, u_formula=0,
                        u_plane=0, u_fixed_c=(-.8,.156), u_fixed_z=(0.,0.), u_geometry_ratio=2.,
                        u_geometry_rotation=0., u_history=0, u_palette=0, u_color_low=(0.,0.,0.),
                        u_color_high=(1.,1.,1.), u_threshold=.5)
        for name, value in defaults.items(): self.program[name].value = value
        def render(tile_size):
            textures = [self.ctx.texture((width,height),4,dtype='f4') for _ in range(2)]
            fbos = [self.ctx.framebuffer(color_attachments=[tex]) for tex in textures]
            schedule = TileSchedule(width,height,samples,tile_size)
            try:
                self.ctx.viewport = (0,0,width,height)
                while not schedule.done:
                    sample, tile, _ = schedule.current()
                    fbos[sample % 2].use(); textures[1-sample % 2].use(location=0)
                    self.ctx.scissor = tile
                    self.program['u_sample_count'].value = sample
                    self.program['u_jitter'].value = ((sample % 2)*.25, (sample % 3)*.125)
                    self.vao.render(vertices=3)
                    schedule.advance()
                self.ctx.scissor = None
                return fbos[(samples-1)%2].read(components=4,dtype='f4')
            finally:
                self.ctx.scissor = None
                for fbo in fbos: fbo.release()
                for texture in textures: texture.release()
        self.assertEqual(render(100), render(13))

    def test_riemann_fractal_gpu_window_and_structure(self):
        # The one-pixel sample lands at the exact centre; outside the supported
        # interval it must not claim to be a valid zeta visualization.
        outside = self.render(u_formula=13, u_center=(.5, 20.), u_resolution=(1.,1.),
                              u_palette=2, u_normalization=5, u_color_mode=4)
        self.assertEqual(outside, bytes((0,0,0)))
        image = self.render(u_formula=13, u_center=(.5, 14.134725), u_scale=1.,
                            u_palette=2, u_normalization=5, u_color_mode=4, u_iterations=60)
        self.assertGreater(len(set(image)), 5)

    def test_random_graphs_compile_on_gpu(self):
        from graph_randomizer import generate_candidates
        graphs, _, _ = generate_candidates(5, 123)
        for graph in graphs:
            source = SHADERS["FRAGMENT_SHADER"].replace('// CUSTOM_GRAPH_BODY', compile_glsl(graph))
            program = self.ctx.program(vertex_shader=SHADERS["VERTEX_SHADER"], fragment_shader=source)
            program.release()

    def test_custom_mandelbrot_matches_builtin(self):
        self.assertEqual(self.render(u_formula=0), self.render(u_formula=12))

    def test_formulas_and_planes_produce_distinct_images(self):
        formulas = {self.render(u_formula=i) for i in range(8)}
        planes = {self.render(u_plane=i) for i in range(6)}
        self.assertEqual(len(formulas), 8)
        self.assertEqual(len(planes), 6)

    def test_geometric_fractals_and_known_cells(self):
        images = {self.render(u_formula=i) for i in range(8, 12)}
        self.assertEqual(len(images), 4)
        def pixel(formula, x, y):
            return self.render(u_formula=formula, u_center=(x, y),
                               u_resolution=(1., 1.), u_iterations=1)
        white = bytes((255, 255, 255))
        self.assertEqual(pixel(8, -0.7, -0.8), white)
        self.assertNotEqual(pixel(8, -0.1, -0.4), white)
        self.assertEqual(pixel(9, -0.8, -0.8), white)
        self.assertNotEqual(pixel(9, 0.0, 0.0), white)
        self.assertNotEqual(pixel(10, 0.0, -0.8), white)
        self.assertEqual(pixel(11, 0.0, 0.0), white)
        self.assertNotEqual(pixel(11, 0.0, -0.8), white)

    def test_geometric_depth_and_parameters_change_render(self):
        for formula in range(8, 12):
            shallow = self.render(u_formula=formula, u_iterations=0)
            deeper = self.render(u_formula=formula, u_iterations=3)
            self.assertNotEqual(shallow, deeper)
            ratio = 2.4 if formula == 8 else 3.4
            self.assertNotEqual(deeper, self.render(u_formula=formula, u_iterations=3,
                                                     u_geometry_ratio=ratio))
            self.assertNotEqual(deeper, self.render(u_formula=formula, u_iterations=3,
                                                     u_geometry_rotation=0.3))
            # Unrelated complex settings do not affect geometric fractals.
            self.assertEqual(deeper, self.render(u_formula=formula, u_iterations=3,
                                                  u_strength=-30., u_plane=3))

    def test_running_average_uses_history_and_reset_ignores_it(self):
        args = dict(u_formula=9, u_center=(3., 3.), u_resolution=(1., 1.),
                    u_palette=1, history_color=(1., 1., 1., 1.))
        self.assertEqual(self.render(**args, u_sample_count=0), bytes((0, 0, 0)))
        self.assertEqual(self.render(**args, u_sample_count=1), bytes((128, 128, 128)))

    def test_display_strict_binary_and_grayscale(self):
        program = self.ctx.program(vertex_shader=SHADERS["VERTEX_SHADER"], fragment_shader=SHADERS["DISPLAY_SHADER"])
        vao = self.ctx.vertex_array(program, [])
        source = self.ctx.texture((2, 1), 4, data=struct.pack("8f", .25, .25, .25, 1., .75, .75, .75, 1.), dtype="f4")
        result = self.ctx.texture((2, 1), 4)
        framebuffer = self.ctx.framebuffer(color_attachments=[result])
        framebuffer.use()
        source.use(location=0)
        program["u_image"].value = 0
        program["u_binary"].value = True
        vao.render(vertices=3)
        self.assertEqual(framebuffer.read(components=3), bytes((0, 0, 0, 255, 255, 255)))
        program["u_binary"].value = False
        vao.render(vertices=3)
        data = framebuffer.read(components=3)
        self.assertTrue(0 < data[0] < data[3] < 255)
        framebuffer.release(); result.release(); source.release(); vao.release(); program.release()

    def test_palette_modes_and_jitter(self):
        binary = self.render(u_formula=9, u_iterations=2, u_palette=1)
        self.assertTrue(set(binary).issubset({0, 255}))
        gray = self.render(u_palette=2)
        self.assertTrue(all(gray[i] == gray[i+1] == gray[i+2] for i in range(0, len(gray), 3)))
        self.assertNotEqual(self.render(u_formula=9, u_iterations=4),
                            self.render(u_formula=9, u_iterations=4, u_jitter=(0.4, 0.3)))
        self.assertNotEqual(self.render(u_color_high=(1., 0., 0.)),
                            self.render(u_color_high=(0., 0., 1.)))

    def test_escape_coloring_and_fixed_parameters(self):
        image = self.render(u_normalization=5, u_color_mode=4, u_palette=1)
        self.assertIn(b'\x00\x00\x00', image)
        self.assertTrue(any(image))
        self.assertNotEqual(self.render(u_plane=1),
                            self.render(u_plane=1, u_fixed_c=(0.3, 0.5)))
        # In strength planes, changing the strength control must not change the image.
        self.assertEqual(self.render(u_plane=2, u_strength=-2.),
                         self.render(u_plane=2, u_strength=8.))


if __name__ == '__main__':
    unittest.main()
