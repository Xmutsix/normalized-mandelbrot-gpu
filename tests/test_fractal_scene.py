import ast
from pathlib import Path
from deep_precision import fp64_shader
from node_graph import compile_glsl
import unittest
from fractal_scene import FractalScene, SceneObject, scene_glsl, MAX_OBJECTS
from node_graph import make_preset, GraphError


class SceneModelTest(unittest.TestCase):
    def test_add_copies_graph_and_duplicate_is_independent(self):
        graph = make_preset('mandelbrot')
        obj = SceneObject(formula=5, graph=graph)
        scene = FractalScene(); scene.add(obj); scene.duplicate(0)
        graph['nodes'][0]['type'] = 'c'
        self.assertEqual(scene.objects[0].graph['nodes'][0]['type'], 'z')
        scene.objects[0].x = 10
        scene.objects[0].graph['nodes'][0]['type'] = 'c'
        self.assertEqual(scene.objects[1].x, 0)
        self.assertEqual(scene.objects[1].graph['nodes'][0]['type'], 'z')

    def test_limits_and_invalid_graph(self):
        scene=FractalScene()
        for _ in range(MAX_OBJECTS): scene.add(SceneObject())
        with self.assertRaises(ValueError): scene.add(SceneObject())
        scene.objects.pop()
        with self.assertRaises(GraphError): scene.add(SceneObject(graph={}))
        self.assertEqual(len(scene.objects), MAX_OBJECTS-1)

    def test_scene_dispatch_precedes_fp64_fallback(self):
        tree = ast.parse(Path('normalized_mandelbrot_gpu.py').read_text())
        shader = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                      and n.targets[0].id == 'FRAGMENT_SHADER')
        shader = shader.replace('// CUSTOM_GRAPH_BODY', compile_glsl(make_preset('mandelbrot')))
        shader = shader.replace('void main()\n{\n    float aspect',
                                scene_glsl(FractalScene()) + '\nvoid main()\n{\n    float aspect')
        shader = shader.replace('    // Geometric fractals live',
                                '    if (u_scene_enabled) { renderScene(point); return; }\n    // Geometric fractals live')
        shader = fp64_shader(shader)
        self.assertLess(shader.index('if (u_scene_enabled) { renderScene(point); return; }'),
                        shader.index('if (u_formula < 8 && (u_plane == 0'))

    def test_shader_has_independent_graphs_and_synchronous_exchange(self):
        scene=FractalScene(); scene.add(SceneObject(graph=make_preset('cubic')))
        scene.add(SceneObject(graph=make_preset('mandelbrot')))
        source=scene_glsl(scene)
        self.assertEqual(source.count('vec2 sceneGraph0('), 1)
        self.assertIn('cmul(cmul(', source)
        self.assertIn('nextEscape[j]=float(step+1)',source)
        self.assertIn('escape[j]=nextEscape[j]',source)
        self.assertIn('sum>0.0 ? mix(z[j], others/sum',source)
        self.assertIn('u_scene_local ? 1.0-smoothstep',source)
        self.assertIn('min(totalWeight,1.0)',source)

if __name__ == '__main__': unittest.main()
