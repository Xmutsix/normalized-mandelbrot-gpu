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


class ZetaSceneTest(unittest.TestCase):
    def test_zeta_scene_and_fp64_fallback(self):
        from fractal_scene import scene_supports_fp64, ZETA_FORMULA
        scene=FractalScene(); scene.add(SceneObject(formula=ZETA_FORMULA))
        self.assertFalse(scene_supports_fp64(scene, 5))
        self.assertFalse(scene_supports_fp64(scene, 0))
        scene.objects[0].enabled=False
        self.assertTrue(scene_supports_fp64(scene, 5))
        self.assertFalse(scene_supports_fp64(scene, 1))
        scene.add(SceneObject(formula=0))
        self.assertTrue(scene_supports_fp64(scene, 0))
        scene.objects[0].enabled=True
        source=scene_glsl(scene, True)
        self.assertIn('u_scene_formula[j] == 6', source)
        self.assertIn('if (f==6)', source)
        self.assertIn('zetaApprox(inputZ,zf)', source)
        self.assertIn('nextZ[j]=normalizeZ(zr,u_strength)', source)
        self.assertIn('!failedZ[k]', source)
        self.assertIn('stopped[j]=nextStopped[j]', source)
        self.assertIn('sceneZetaColor(inputZ,step)', source)
        self.assertIn('void renderScene64(dvec2 point)', source)

    def test_zeta_slot_animation_and_copy(self):
        from fractal_scene import ZETA_FORMULA, scene_values, apply_scene_values
        from animation import Timeline
        import copy
        scene=FractalScene(); scene.add(SceneObject(formula=ZETA_FORMULA,x=-1))
        scene.duplicate(0); scene.objects[1].x=2
        timeline=Timeline(4); timeline.set_key('scene_0_x',0,-1); timeline.set_key('scene_0_x',4,1)
        snapshot=copy.deepcopy(scene); apply_scene_values(snapshot,timeline.evaluate(2,scene_values(scene)))
        self.assertAlmostEqual(snapshot.objects[0].x,0.)
        self.assertEqual(scene.objects[0].x,-1)
        self.assertEqual(snapshot.objects[1].formula,ZETA_FORMULA)


class SceneAnimationTest(unittest.TestCase):
    def test_animation_survives_other_object_deletion_and_export_copy(self):
        import copy
        from animation import Timeline
        from fractal_scene import scene_values, apply_scene_values
        scene = FractalScene(); scene.add(SceneObject(x=-2)); scene.add(SceneObject(x=2))
        self.assertEqual([o.slot for o in scene.objects], [0,1])
        timeline=Timeline(10)
        timeline.set_key('scene_1_x', 0, 2.0); timeline.set_key('scene_1_x', 10, 0.0)
        timeline.set_key('scene_coupling', 0, 0.0); timeline.set_key('scene_coupling', 10, 1.0)
        scene.objects.pop(0)
        before = scene_values(scene)
        exported = copy.deepcopy(scene)
        apply_scene_values(exported, timeline.evaluate(5, before))
        self.assertAlmostEqual(exported.objects[0].x, 1.0)
        self.assertAlmostEqual(exported.coupling, .5)
        self.assertEqual(scene.objects[0].x, 2.0)
        self.assertEqual(Timeline.from_dict(timeline.to_dict()).evaluate(5, before)['scene_1_x'], 1.0)
        scene.add(SceneObject())
        self.assertEqual([o.slot for o in scene.objects], [1, 0])

    def test_scene_key_bounds_and_fp64_generation(self):
        from animation import Timeline
        t=Timeline()
        for name,value in [('scene_0_scale',0), ('scene_0_softness',2), ('scene_0_iterations',0), ('scene_coupling',-1)]:
            with self.assertRaises(ValueError): t.set_key(name,0,value)
        source=scene_glsl(FractalScene(), True)
        self.assertIn('void renderScene64(dvec2 point)',source)
        self.assertIn('dvec2(u_scene_pos_low[j])',source)
        self.assertIn('normalizeZ(',source)
        self.assertIn('u_color_mode==3',source)
        self.assertIn('smoothEscape',source)


if __name__ == '__main__': unittest.main()
