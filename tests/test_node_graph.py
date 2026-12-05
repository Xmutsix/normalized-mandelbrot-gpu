import copy
import json
import unittest

from node_graph import GraphError, compile_glsl, load_graph, make_preset


class GraphTest(unittest.TestCase):
    def test_presets_compile_and_roundtrip(self):
        for name in ('mandelbrot', 'cubic', 'burning_ship', 'tricorn'):
            graph = make_preset(name)
            self.assertIn('return n', compile_glsl(graph))
            self.assertEqual(graph, load_graph(json.dumps(graph)))
        self.assertIn('abs(n0)', compile_glsl(make_preset('burning_ship')))
        self.assertIn('vec2(n0.x, -n0.y)', compile_glsl(make_preset('tricorn')))

    def test_missing_input_and_cycle(self):
        graph = make_preset('mandelbrot')
        graph['nodes'][3]['inputs'][0] = None
        with self.assertRaisesRegex(GraphError, 'Не подключён'):
            compile_glsl(graph)
        graph['nodes'][3]['inputs'][0] = 3
        with self.assertRaisesRegex(GraphError, 'цикл'):
            compile_glsl(graph)

    def test_shared_dependency_emitted_once(self):
        graph = make_preset('mandelbrot')
        graph['nodes'][3]['inputs'] = [1, 1]
        source = compile_glsl(graph)
        self.assertEqual(source.count('vec2 n1 ='), 1)
        self.assertIn('n1 + n1', source)
        self.assertNotIn('vec2 n2 =', source)

    def test_reject_bad_input(self):
        graph = make_preset('mandelbrot')
        for mutate in (
            lambda g: g['nodes'][0].update(type=['injection']),
            lambda g: g['nodes'][0].update(id=1),
            lambda g: g['nodes'][3]['inputs'].__setitem__(0, 9999),
            lambda g: g['nodes'][0].update(x=float('nan')),
            lambda g: g['nodes'][0].update(type='constant', value=[float('inf'), 0]),
            lambda g: g['nodes'][0].update(type='constant', value=['1); malicious', 0]),
        ):
            bad = copy.deepcopy(graph)
            mutate(bad)
            with self.assertRaises(GraphError): compile_glsl(bad)
        with self.assertRaises(GraphError): load_graph('{' * 100001)
        with self.assertRaises(GraphError): load_graph('not json')

    def test_all_operations_generate_safe_shader(self):
        graph = {'version': 1, 'nodes': [
            {'id': 0, 'type': 'constant', 'inputs': [], 'value': [1.5, -2]},
            *[{'id': i, 'type': name, 'inputs': [i-1] * arity, 'value': [0, 0]}
              for i, (name, arity) in enumerate([
                  ('square', 1), ('cube', 1), ('add', 2), ('subtract', 2),
                  ('multiply', 2), ('abs', 1), ('conjugate', 1),
                  ('abs_real', 1), ('abs_imag', 1)], 1)],
            {'id': 10, 'type': 'output', 'inputs': [9], 'value': [0, 0]},
        ]}
        source = compile_glsl(graph)
        self.assertIn('vec2(1.500000000, -2.000000000)', source)
        self.assertIn('return n9;', source)
        self.assertEqual(source.count('clamp('), 10)


if __name__ == '__main__': unittest.main()
