"""Finite Euler-transformed eta approximation used by the zeta fractal.

The GPU uses float32; this reference uses Python complex doubles. The bounded
visualization is exploratory and does not locate or certify zeta zeros.
"""
import cmath
import math

TERMS = 48
COEFFICIENTS = tuple(sum(math.comb(k, j) * 2.0**(-k-1) for k in range(j, TERMS))
                     for j in range(TERMS))


def zeta_reference(s):
    """Evaluate the same finite series; avoid the pole and removable singularities."""
    denominator = 1 - cmath.exp((1-s)*math.log(2))
    if abs(denominator) < 1e-6:
        raise ValueError('Слишком близко к полюсу или особенности формулы')
    return sum(((-1)**j) * weight * cmath.exp(-s*math.log(j+1))
               for j, weight in enumerate(COEFFICIENTS)) / denominator


def in_view_domain(s):
    return -1 <= s.real <= 2.5 and 10 <= abs(s.imag) <= 17.5
