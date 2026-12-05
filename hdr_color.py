"""Reference BT.709 linear RGB -> BT.2020 PQ transform for tests and documentation."""
import math


def pq_encode(nits):
    n = max(0.0, min(1.0, nits / 10000.0))
    m1, m2 = 2610 / 16384, 2523 / 32
    c1, c2, c3 = 3424 / 4096, 2413 / 128, 2392 / 128
    p = n ** m1
    return ((c1 + c2 * p) / (1 + c3 * p)) ** m2


def linear_709_to_pq_2020(rgb, peak_nits=1000):
    if len(rgb) != 3 or not 100 <= peak_nits <= 4000 or any(not math.isfinite(c) for c in rgb):
        raise ValueError('invalid color or HDR peak')
    r, g, b = (max(0., min(1., c)) for c in rgb)
    rows = ((.627404, .329283, .043313), (.069097, .919540, .011362), (.016391, .088013, .895595))
    return tuple(pq_encode(max(0., row[0]*r + row[1]*g + row[2]*b) * peak_nits) for row in rows)
