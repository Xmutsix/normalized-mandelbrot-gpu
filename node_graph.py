"""Validated, bounded complex-valued node graphs compiled to GLSL, never eval'd."""
import json
import math

# Each operation takes and returns a complex number represented by vec2.
OPERATIONS = {
    'z': ('Текущее z', 0), 'c': ('Параметр c', 0), 'constant': ('Константа', 0),
    'add': ('Сложить', 2), 'subtract': ('Вычесть', 2),
    'multiply': ('Комплексное умножение', 2), 'square': ('Квадрат', 1),
    'cube': ('Куб', 1), 'abs': ('Модуль компонент', 1),
    'conjugate': ('Сопряжение', 1), 'abs_real': ('Модуль Re', 1),
    'abs_imag': ('Модуль Im', 1), 'output': ('Следующее z', 1),
}
MAX_NODES = 64


class GraphError(ValueError):
    pass


def make_preset(name):
    # Input lists reference node IDs, not display order.
    specs = {
        'mandelbrot': [('z', []), ('square', [0]), ('c', []), ('add', [1, 2]), ('output', [3])],
        'cubic': [('z', []), ('cube', [0]), ('c', []), ('add', [1, 2]), ('output', [3])],
        'burning_ship': [('z', []), ('abs', [0]), ('square', [1]), ('c', []), ('add', [2, 3]), ('output', [4])],
        'tricorn': [('z', []), ('conjugate', [0]), ('square', [1]), ('c', []), ('add', [2, 3]), ('output', [4])],
    }
    return {'version': 1, 'nodes': [
        {'id': i, 'type': kind, 'inputs': inputs, 'value': [0.0, 0.0],
         'x': 40 + (i // 2) * 210, 'y': 30 + (i % 2) * 150}
        for i, (kind, inputs) in enumerate(specs[name])
    ]}


def validate(graph):
    if not isinstance(graph, dict) or graph.get('version') != 1 or not isinstance(graph.get('nodes'), list):
        raise GraphError('Неверный формат графа или версия.')
    nodes = graph['nodes']
    if not 1 <= len(nodes) <= MAX_NODES:
        raise GraphError(f'Число узлов должно быть от 1 до {MAX_NODES}.')
    by_id = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise GraphError('Некорректный узел.')
        ident, kind, inputs = node.get('id'), node.get('type'), node.get('inputs')
        if type(ident) is not int or ident < 0 or ident > 1000000 or ident in by_id:
            raise GraphError('Идентификаторы узлов должны быть уникальными целыми числами.')
        if not isinstance(kind, str) or kind not in OPERATIONS:
            raise GraphError('Неизвестный тип узла.')
        if not isinstance(inputs, list) or len(inputs) != OPERATIONS[kind][1]:
            raise GraphError(f'Неверное число входов узла {ident}.')
        if any(v is not None and (type(v) is not int or v < 0) for v in inputs):
            raise GraphError(f'Некорректная связь узла {ident}.')
        for coordinate in ('x', 'y'):
            value = node.get(coordinate, 0)
            if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 100000:
                raise GraphError('Недопустимая позиция узла.')
        if kind == 'constant':
            val = node.get('value')
            if not isinstance(val, list) or len(val) != 2 or any(
                type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 10000 for v in val
            ):
                raise GraphError('Константа должна содержать два числа от -10000 до 10000.')
        by_id[ident] = node
    outputs = [n for n in nodes if n['type'] == 'output']
    if len(outputs) != 1:
        raise GraphError('Нужен ровно один узел «Следующее z».')
    # Reject invalid references even on disconnected nodes, but permit incomplete
    # disconnected work in progress. Only the output dependency tree is compiled.
    for node in nodes:
        for source in node['inputs']:
            if source is not None and (source not in by_id or by_id[source]['type'] == 'output'):
                raise GraphError(f'Недопустимый источник связи узла {node["id"]}.')
    marks, order = {}, []
    def visit(ident):
        if marks.get(ident) == 1:
            raise GraphError('В графе обнаружен цикл. Обратная связь z уже задана итерацией.')
        if marks.get(ident) == 2:
            return
        marks[ident] = 1
        node = by_id[ident]
        for source in node['inputs']:
            if source is None:
                raise GraphError(f'Не подключён вход узла {ident} ({OPERATIONS[node["type"]][0]}).')
            visit(source)
        marks[ident] = 2
        order.append(node)
    visit(outputs[0]['id'])
    return order


def compile_glsl(graph):
    lines = []
    for node in validate(graph):
        ident, kind = node['id'], node['type']
        args = [f'n{arg}' for arg in node['inputs']]
        if kind == 'output':
            lines.append(f'return {args[0]};')
            continue
        if kind in ('z', 'c'):
            expression = kind
        elif kind == 'constant':
            expression = 'vec2(' + ', '.join(f'{float(v):.9f}' for v in node['value']) + ')'
        elif kind == 'add': expression = f'{args[0]} + {args[1]}'
        elif kind == 'subtract': expression = f'{args[0]} - {args[1]}'
        elif kind == 'multiply': expression = f'cmul({args[0]}, {args[1]})'
        elif kind == 'square': expression = f'cmul({args[0]}, {args[0]})'
        elif kind == 'cube': expression = f'cmul(cmul({args[0]}, {args[0]}), {args[0]})'
        elif kind == 'abs': expression = f'abs({args[0]})'
        elif kind == 'conjugate': expression = f'vec2({args[0]}.x, -{args[0]}.y)'
        elif kind == 'abs_real': expression = f'vec2(abs({args[0]}.x), {args[0]}.y)'
        elif kind == 'abs_imag': expression = f'vec2({args[0]}.x, abs({args[0]}.y))'
        # Bound each intermediate, not only the final result, to avoid Inf/NaN
        # from long user-created chains of multiplication.
        lines.append(f'vec2 n{ident} = clamp({expression}, vec2(-1.0e12), vec2(1.0e12));')
    return '\n    '.join(lines)


def load_graph(text):
    if len(text) > 100000:
        raise GraphError('Файл графа слишком большой.')
    try:
        graph = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise GraphError('Некорректный JSON.') from exc
    validate(graph)
    return graph
