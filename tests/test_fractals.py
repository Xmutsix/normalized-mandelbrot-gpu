"""GPU smoke tests; run with QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests."""
import ast
import os
import pathlib
import unittest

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
           and node.targets[0].id in ("VERTEX_SHADER", "FRAGMENT_SHADER")}


class SourceTest(unittest.TestCase):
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


@unittest.skipIf(app is None, "PySide6 or its system libraries unavailable")
class ControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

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
        cls.program = cls.ctx.program(vertex_shader=SHADERS["VERTEX_SHADER"], fragment_shader=SHADERS["FRAGMENT_SHADER"])
        cls.vao = cls.ctx.vertex_array(cls.program, [])

    def render(self, **overrides):
        defaults = dict(u_resolution=(48., 48.), u_center=(-0.5, 0.), u_scale=2.,
                        u_iterations=40, u_normalization=0, u_strength=1.,
                        u_allow_reflection=True, u_initial=0, u_color_mode=0,
                        u_time=0., u_animate=False, u_formula=0, u_plane=0,
                        u_fixed_c=(-0.8, 0.156), u_fixed_z=(0., 0.),
                        u_geometry_ratio=2. if overrides.get("u_formula") == 8 else 3.,
                        u_geometry_rotation=0.)
        defaults.update(overrides)
        for name, value in defaults.items():
            self.program[name].value = value
        size = tuple(int(v) for v in defaults["u_resolution"])
        texture = self.ctx.texture(size, 4)
        framebuffer = self.ctx.framebuffer(color_attachments=[texture])
        framebuffer.use()
        self.vao.render(vertices=3)
        data = framebuffer.read(components=3)
        framebuffer.release()
        texture.release()
        return data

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
        white = bytes((235, 242, 255))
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

    def test_escape_coloring_and_fixed_parameters(self):
        image = self.render(u_normalization=5, u_color_mode=4)
        self.assertIn(b'\x00\x00\x00', image)
        self.assertTrue(any(image))
        self.assertNotEqual(self.render(u_plane=1),
                            self.render(u_plane=1, u_fixed_c=(0.3, 0.5)))
        # In strength planes, changing the strength control must not change the image.
        self.assertEqual(self.render(u_plane=2, u_strength=-2.),
                         self.render(u_plane=2, u_strength=8.))


if __name__ == '__main__':
    unittest.main()
