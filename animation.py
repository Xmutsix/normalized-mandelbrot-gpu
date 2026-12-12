"""Pure, deterministic per-parameter animation curves and timeline storage."""
import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING

# kind: continuous, zoom (logarithmic), integer, discrete, color
PARAMETERS = {
    'center_x': ('Камера X', 'continuous'), 'center_y': ('Камера Y', 'continuous'),
    'zoom': ('Масштаб', 'zoom'), 'iterations': ('Итерации', 'integer'),
    'strength': ('Сила нормализации', 'continuous'),
    'fixed_c_x': ('Re(c)', 'continuous'), 'fixed_c_y': ('Im(c)', 'continuous'),
    'fixed_z_x': ('Re(z₀)', 'continuous'), 'fixed_z_y': ('Im(z₀)', 'continuous'),
    'geometry_ratio': ('Коэффициент копий', 'continuous'),
    'geometry_rotation': ('Поворот', 'continuous'), 'threshold': ('Порог Ч/Б', 'continuous'),
    'color_low': ('Тёмный цвет', 'color'), 'color_high': ('Светлый цвет', 'color'),
    'formula': ('Фрактал', 'discrete'), 'plane': ('Плоскость', 'discrete'),
    'normalization': ('Нормализация', 'discrete'), 'initial': ('Начальное z', 'discrete'),
    'color_mode': ('Метрика окрашивания', 'discrete'), 'palette': ('Палитра', 'discrete'),
    'allow_reflection': ('Отражение', 'discrete'),
    'animate': ('Лёгкая анимация', 'discrete'),
    'samples': ('Выборки предпросмотра', 'discrete'),
}
# Stable object slots are independent of tree order.
SCENE_FIELDS = {'x': ('X', 'continuous'), 'y': ('Y', 'continuous'),
                'scale': ('масштаб', 'zoom'), 'c_x': ('Julia Re(c)', 'continuous'),
                'c_y': ('Julia Im(c)', 'continuous'), 'radius': ('радиус', 'zoom'),
                'softness': ('плавность', 'continuous'), 'iterations': ('итерации', 'integer')}
PARAMETERS['scene_coupling'] = ('Сцена: сила связи', 'continuous')
for slot in range(4):
    for field_name, (label, kind) in SCENE_FIELDS.items():
        PARAMETERS[f'scene_{slot}_{field_name}'] = (f'Объект {slot+1}: {label}', kind)

CAMERA = ('center_x', 'center_y', 'zoom')
DEFAULT_CURVE = (0.3333333333, 0.3333333333, 0.6666666667, 0.6666666667)


def frame_count(duration, fps):
    """Frames at n/fps for n >= 0 and n/fps < duration."""
    return int((Decimal(str(duration)) * int(fps)).to_integral_value(rounding=ROUND_CEILING))


def bezier_ease(x, points=DEFAULT_CURVE):
    """Invert monotonic cubic Bézier x(u) using bisection, then evaluate y(u)."""
    x = max(0., min(1., x))
    x1, y1, x2, y2 = points
    def coord(t, a, b):
        return 3 * (1-t)**2 * t * a + 3 * (1-t) * t*t * b + t*t*t
    lo, hi = 0., 1.
    for _ in range(30):
        mid = (lo + hi) * .5
        if coord(mid, x1, x2) < x: lo = mid
        else: hi = mid
    return coord((lo + hi) * .5, y1, y2)


def ease(x, mode, curve):
    if mode == 'hold': return 0.0
    if mode == 'sine': return (1.0 - math.cos(math.pi * x)) * .5
    if mode == 'bezier': return bezier_ease(x, curve)
    return x


@dataclass
class Keyframe:
    time: float
    value: object
    mode: str = 'linear'  # interpolation to the next key
    curve: tuple = DEFAULT_CURVE


@dataclass
class Timeline:
    duration: float = 5.0
    tracks: dict = field(default_factory=dict)

    def set_key(self, name, time, value):
        if name not in PARAMETERS or not math.isfinite(time) or time < 0 or time > self.duration:
            raise ValueError('Недопустимый параметр или время ключа')
        validate_value(name, value)
        keys = self.tracks.setdefault(name, [])
        # Times are stored at millisecond precision, matching the scrubber.
        time = round(time, 3)
        for key in keys:
            if key.time == time:
                key.value = tuple(value) if PARAMETERS[name][1] == 'color' else value
                return key
        key = Keyframe(time, tuple(value) if PARAMETERS[name][1] == 'color' else value)
        keys.append(key)
        keys.sort(key=lambda k: k.time)
        return key

    def remove_key(self, name, time):
        keys = self.tracks.get(name, [])
        self.tracks[name] = [k for k in keys if k.time != round(time, 3)]
        if not self.tracks[name]: self.tracks.pop(name, None)

    def move_keys(self, names, old_time, new_time):
        """Move selected keys atomically; never overwrite keys at the destination."""
        old_time, new_time = round(old_time, 3), round(new_time, 3)
        if not math.isfinite(new_time) or not 0 <= new_time <= self.duration:
            raise ValueError('Время за пределами таймлайна')
        selected = []
        for name in names:
            keys = self.tracks.get(name, [])
            source = next((k for k in keys if k.time == old_time), None)
            if source is None: continue
            if new_time != old_time and any(k.time == new_time for k in keys):
                raise ValueError('В этом времени уже есть ключ: перенос отменён')
            selected.append((keys, source))
        for keys, key in selected:
            key.time = new_time
            keys.sort(key=lambda k: k.time)
        return bool(selected)

    def evaluate(self, time, baseline):
        result = dict(baseline)
        for name, keys in self.tracks.items():
            if not keys: continue
            if time <= keys[0].time:
                result[name] = keys[0].value; continue
            if time >= keys[-1].time:
                result[name] = keys[-1].value; continue
            for left, right in zip(keys, keys[1:]):
                if left.time <= time < right.time:
                    kind = PARAMETERS[name][1]
                    if kind == 'discrete': result[name] = left.value; break
                    t = (time - left.time) / (right.time - left.time)
                    t = ease(t, left.mode, left.curve)
                    if kind == 'color':
                        result[name] = tuple(a + (b-a)*t for a, b in zip(left.value, right.value))
                    elif kind == 'zoom':
                        result[name] = math.exp(math.log(left.value) * (1-t) + math.log(right.value) * t)
                    else:
                        value = left.value + (right.value - left.value) * t
                        result[name] = int(round(value)) if kind == 'integer' else value
                    break
        # Coordinated camera keys use viewport-scale interpolation for position.
        # This keeps the eventual zoom target fixed on screen for a zoom-to-point,
        # unlike linear world-coordinate motion combined with exponential zoom.
        tracks = [self.tracks.get(name, []) for name in CAMERA]
        if all(tracks):
            for z0, z1 in zip(tracks[2], tracks[2][1:]):
                if not (z0.time < time < z1.time) or z0.mode == 'hold': continue
                pair = []
                for keys in tracks[:2]:
                    left = next((k for k in keys if k.time == z0.time), None)
                    right = next((k for k in keys if k.time == z1.time), None)
                    if not left or not right or left.mode != z0.mode or left.curve != z0.curve:
                        break
                    # No extra position keys within the zoom segment.
                    if any(z0.time < k.time < z1.time for k in keys): break
                    pair.append((left, right))
                if len(pair) != 2: break
                denominator = 1.0 - z0.value / z1.value
                if abs(denominator) < 1e-12: break
                fraction = (1.0 - z0.value / result['zoom']) / denominator
                for name, (left, right) in zip(CAMERA[:2], pair):
                    result[name] = left.value + (right.value - left.value) * fraction
                break
        return result

    def to_dict(self):
        return {'version': 1, 'duration': self.duration, 'tracks': {
            name: [{'time': k.time, 'value': k.value, 'mode': k.mode, 'curve': list(k.curve)} for k in keys]
            for name, keys in self.tracks.items()}}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('tracks'), dict):
            raise ValueError('Неверный формат таймлайна')
        duration = data.get('duration')
        if type(duration) not in (float, int) or not math.isfinite(duration) or not .1 <= duration <= 3600:
            raise ValueError('Длительность должна быть от 0.1 до 3600 секунд')
        result = cls(float(duration))
        for name, keys in data['tracks'].items():
            if name not in PARAMETERS or not isinstance(keys, list) or len(keys) > 10000:
                raise ValueError('Недопустимая дорожка')
            for item in keys:
                if not isinstance(item, dict): raise ValueError('Недопустимый ключ')
                time = item.get('time')
                if type(time) not in (int, float): raise ValueError('Недопустимое время')
                key = result.set_key(name, time, item.get('value'))
                mode, curve = item.get('mode', 'linear'), item.get('curve', DEFAULT_CURVE)
                if mode not in ('linear', 'bezier', 'sine', 'hold'):
                    raise ValueError('Недопустимая интерполяция')
                if not isinstance(curve, (list, tuple)) or len(curve) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in curve):
                    raise ValueError('Недопустимая кривая')
                if curve[0] > curve[2]: raise ValueError('Контрольные точки должны идти слева направо')
                key.mode, key.curve = mode, tuple(curve)
        return result


def validate_value(name, value):
    kind = PARAMETERS[name][1]
    if kind == 'color':
        if not isinstance(value, (list, tuple)) or len(value) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in value):
            raise ValueError('Некорректный цвет')
    elif name in ('allow_reflection', 'animate'):
        if type(value) is not bool: raise ValueError('Некорректное логическое значение')
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Некорректное значение')
    elif name == 'scene_coupling' and not 0 <= value <= 1: raise ValueError('Связь должна быть от 0 до 1')
    elif name.startswith('scene_') and name.endswith('_softness') and not 0 <= value <= 1: raise ValueError('Плавность должна быть от 0 до 1')
    elif name.startswith('scene_') and name.endswith('_iterations') and (type(value) is not int or not 1 <= value <= 2048): raise ValueError('Некорректные итерации объекта')
    elif name.startswith('scene_') and (name.endswith('_scale') or name.endswith('_radius')) and not 1e-6 <= value <= 1e6: raise ValueError('Размер объекта вне диапазона')
    elif kind == 'zoom' and not 1e-12 <= value <= 1e12:
        raise ValueError('Масштаб вне диапазона')
    elif name == 'iterations' and (type(value) is not int or not 0 <= value <= 2000):
        raise ValueError('Некорректные итерации')
    elif name == 'samples':
        if type(value) is not int or value not in (1, 8, 16, 32, 64): raise ValueError('Недопустимое число выборок')
    elif kind == 'discrete':
        limits = {'formula': 12, 'plane': 5, 'normalization': 5, 'initial': 2, 'color_mode': 4, 'palette': 2}
        if type(value) is not int or not 0 <= value <= limits[name]: raise ValueError('Недопустимый индекс')
    elif name == 'strength' and not -10000 <= value <= 10000: raise ValueError('Сила вне диапазона')
    elif name == 'geometry_rotation' and not -180 <= value <= 180: raise ValueError('Поворот вне диапазона')
    elif name == 'geometry_ratio' and not 2 <= value <= 5: raise ValueError('Некорректный коэффициент')
    elif name == 'threshold' and not 0 <= value <= 1: raise ValueError('Некорректный порог')
    elif abs(value) > 1e9: raise ValueError('Значение вне диапазона')
