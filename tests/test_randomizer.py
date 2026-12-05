import unittest

from graph_randomizer import evaluate, generate_candidates, screen, structural_key
from node_graph import compile_glsl, validate


class RandomizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs, cls.attempts, cls.cancelled = generate_candidates(100, 42)

    def test_produces_100_valid_unique_connected_candidates(self):
        self.assertEqual(len(self.graphs), 100)
        self.assertGreaterEqual(self.attempts, 100)
        self.assertFalse(self.cancelled)
        keys, responses = set(), set()
        for graph in self.graphs:
            order = validate(graph)
            self.assertEqual(len(order), len(graph['nodes']))
            self.assertIn('return ', compile_glsl(graph))
            self.assertTrue({'z', 'c'}.issubset({n['type'] for n in order}))
            fingerprint = screen(order)
            self.assertIsNotNone(fingerprint)
            self.assertNotIn(fingerprint, responses)
            key = structural_key(order)
            self.assertNotIn(key, keys)
            responses.add(fingerprint); keys.add(key)

    def test_reproducibility_and_seed(self):
        first, _, _ = generate_candidates(5, 7)
        again, _, _ = generate_candidates(5, 7)
        different, _, _ = generate_candidates(5, 8)
        self.assertEqual(first, again)
        self.assertNotEqual(first, different)

    def test_cancel_and_attempt_limit(self):
        calls = 0
        def cancelled():
            nonlocal calls
            calls += 1
            return calls >= 5
        graphs, attempts, was_cancelled = generate_candidates(100, 1, cancelled=cancelled)
        self.assertTrue(was_cancelled)
        self.assertLess(attempts, 100)
        self.assertLessEqual(len(graphs), attempts)
        self.assertEqual(generate_candidates(5, 1, max_attempts=0), ([], 0, False))
        with self.assertRaises(ValueError): generate_candidates(101, 1)
        with self.assertRaises(ValueError): generate_candidates(0, 1)

    def test_screen_rejects_constant_and_no_z_dependence(self):
        graph = {'version': 1, 'nodes': [
            {'id': 0, 'type': 'constant', 'value': [1., 1.], 'inputs': []},
            {'id': 1, 'type': 'output', 'inputs': [0]},
        ]}
        order = validate(graph)
        self.assertEqual(evaluate(order, 2j, 1+0j), 1+1j)
        self.assertIsNone(screen(order))
        graph['nodes'][0].update(type='c')
        self.assertIsNone(screen(validate(graph)))


if __name__ == '__main__': unittest.main()
