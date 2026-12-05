"""Deterministic bounded generator and inexpensive numerical graph screening.

This is a heuristic CPU probe, not a proof that a GPU/driver can compile a graph
or that the corresponding image will be interesting at every camera setting.
"""
import math
import random

from node_graph import compile_glsl, validate

UNARY = ('square', 'cube', 'abs', 'conjugate', 'abs_real', 'abs_imag')
BINARY = ('add', 'subtract', 'multiply')
COEFFICIENTS = (-1.5, -1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5)


def random_graph(rng):
    nodes = []
    levels = []
    def add(kind, inputs=(), value=(0., 0.)):
        ident = len(nodes)
        level = max((levels[i] + 1 for i in inputs), default=0)
        # Put nodes in columns according to dependencies, with no same-column overlap.
        row = sum(1 for l in levels if l == level)
        nodes.append(dict(id=ident, type=kind, inputs=list(inputs), value=list(value),
                          x=40 + level * 210, y=40 + row * 120))
        levels.append(level)
        return ident
    z, c = add('z'), add('c')
    # Ensure the final expression depends structurally on both z and c.
    current = add(rng.choice(('square', 'cube', 'conjugate', 'abs_real', 'abs_imag', 'abs')), (z,))
    for _ in range(rng.randint(1, 4)):
        kind = rng.choice(UNARY + BINARY)
        if kind in BINARY:
            if rng.random() < 0.6:
                other = add('constant', value=(rng.choice(COEFFICIENTS), rng.choice(COEFFICIENTS + (0.0,))))
            else:
                other = rng.choice((z, c))
            current = add(kind, (current, other) if rng.random() < 0.7 else (other, current))
        else:
            current = add(kind, (current,))
    if rng.random() < 0.35:
        coeff = add('constant', value=(rng.choice(COEFFICIENTS), rng.choice((0.0, 0.0, 0.5, -0.5))))
        c = add('multiply', (c, coeff))
    current = add(rng.choice(('add', 'subtract', 'multiply')), (current, c))
    add('output', (current,))
    return {'version': 1, 'nodes': nodes}


def structural_key(order):
    values = {}
    for node in order:
        kind = node['type']
        children = [values[i] for i in node['inputs']]
        if kind in ('add', 'multiply'):
            children.sort(key=repr)
        values[node['id']] = (kind, tuple(node['value']) if kind == 'constant' else (), tuple(children))
    return values[order[-1]['id']]


def evaluate(order, z, c):
    """Execute the same component-wise clamp as the custom shader in float64."""
    values = {}
    for node in order:
        kind = node['type']
        args = [values[i] for i in node['inputs']]
        if kind == 'output': return args[0]
        if kind == 'z': value = z
        elif kind == 'c': value = c
        elif kind == 'constant': value = complex(*node['value'])
        elif kind == 'add': value = args[0] + args[1]
        elif kind == 'subtract': value = args[0] - args[1]
        elif kind == 'multiply': value = args[0] * args[1]
        elif kind == 'square': value = args[0] * args[0]
        elif kind == 'cube': value = args[0] * args[0] * args[0]
        elif kind == 'abs': value = complex(abs(args[0].real), abs(args[0].imag))
        elif kind == 'conjugate': value = args[0].conjugate()
        elif kind == 'abs_real': value = complex(abs(args[0].real), args[0].imag)
        elif kind == 'abs_imag': value = complex(args[0].real, abs(args[0].imag))
        else: raise ValueError('unknown operation')
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError('nonfinite orbit')
        values[node['id']] = complex(max(-1e12, min(1e12, value.real)),
                                     max(-1e12, min(1e12, value.imag)))
    raise ValueError('missing output')


def screen(order):
    """Probe dependence and coarse orbit variation under default normalization.

    Quantized response and escape counts serve as a conservative near-duplicate
    fingerprint; they cannot establish mathematical equivalence.
    """
    samples = (complex(-.8, .2), complex(-.2, -.6), complex(.35, .7), complex(.9, -.3))
    z_values = (complex(.15, .3), complex(-.4, .7), complex(.65, -.2))
    z_probe = [evaluate(order, z, samples[0]) for z in z_values]
    c_probe = [evaluate(order, z_values[0], c) for c in samples]
    if max(abs(v - z_probe[0]) for v in z_probe) < 1e-5:
        return None
    if max(abs(v - c_probe[0]) for v in c_probe) < 1e-5:
        return None
    fingerprint = []
    radii = []
    for c in (complex(x, y) for x in (-1.2, -.6, 0., .6, 1.2) for y in (-1., -.5, 0., .5, 1.)):
        z, escaped = 0j, 0
        for iteration in range(16):
            # Default normalization r/(1+r), strength 1.
            v = evaluate(order, z, c)
            z = v / (1.0 + abs(v))
            if escaped == 0 and abs(v) > 4.0:
                escaped = iteration + 1
        radii.append(abs(z))
        fingerprint.extend((round(z.real, 2), round(z.imag, 2), escaped))
    if max(radii) - min(radii) < 0.015:
        return None
    return tuple(fingerprint)


def generate_candidates(count=100, seed=1, cancelled=lambda: False, progress=None, max_attempts=None):
    """Return (graphs, attempts, was_cancelled). Never returns unvalidated graphs."""
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError('count must be between 1 and 100')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    limit = count * 40 if max_attempts is None else max(0, int(max_attempts))
    rng = random.Random(seed)
    found, fingerprints, structures = [], set(), set()
    attempts = 0
    while len(found) < count and attempts < limit and not cancelled():
        attempts += 1
        graph = random_graph(rng)
        try:
            order = validate(graph)
            key = structural_key(order)
            if key in structures: continue
            structures.add(key)
            fingerprint = screen(order)
            if fingerprint is None or fingerprint in fingerprints: continue
            compile_glsl(graph)
        except (ValueError, OverflowError):
            continue
        fingerprints.add(fingerprint)
        found.append(graph)
        if progress: progress(len(found), count, attempts)
    return found, attempts, bool(cancelled())
