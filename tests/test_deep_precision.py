import ast
import pathlib
import unittest
from deep_precision import fp64_shader, split_float, unsupported_times
from animation import Timeline
from node_graph import make_preset, compile_glsl


class DeepPrecisionTest(unittest.TestCase):
    def test_float_pair_recovers_camera_coordinate(self):
        for value in (-0.743643887037151, .13182590420533, 1e-13, 10000.123456):
            high, low = split_float(value)
            self.assertEqual(high + low, value)
            self.assertLessEqual(abs(low), max(abs(value) * 1e-7, 1e-20))

    def test_unsupported_mode_changes_are_detected(self):
        state = dict(formula=0, plane=0, normalization=0, initial=0)
        timeline = Timeline(5)
        timeline.set_key('formula', 0, 0); timeline.set_key('formula', 3, 12)
        self.assertEqual(unsupported_times(timeline, state), [3.0])
        timeline.set_key('formula', 3, 0)
        timeline.set_key('normalization', 0, 5); timeline.set_key('normalization', 2, 1)
        self.assertEqual(unsupported_times(timeline, state), [2.0, 3.0])

    def test_fp64_shader_keeps_fallback_and_injects_guard(self):
        source = pathlib.Path(__file__).resolve().parents[1].joinpath('normalized_mandelbrot_gpu.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        shader = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'FRAGMENT_SHADER')
        shader = shader.replace('// CUSTOM_GRAPH_BODY', compile_glsl(make_preset('mandelbrot')))
        result = fp64_shader(shader)
        self.assertIn('GL_ARB_gpu_shader_fp64 : require', result)
        self.assertIn('dvec2 coord', result)
        self.assertIn('u_normalization == 0 || u_normalization == 5', result)
        self.assertIn('vec2 rawNext = u_formula == 12', result)
        self.assertEqual(result.count('writeSample(paint(scalar, binaryValue));'), 2)


if __name__ == '__main__': unittest.main()
