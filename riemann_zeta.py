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


LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028,
           771.32342877765313, -176.61502916214059, 12.507343278686905,
           -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7)
FIXED_POINT = -0.295905005575214


def lanczos_gamma_right(z):
    """Gamma for Re(z)>=0.5, matching the GPU functional-equation branch."""
    if z.real < .5:
        raise ValueError('Lanczos input out of range')
    q = z - 1
    a = LANCZOS[0] + sum(c / (q + i) for i, c in enumerate(LANCZOS[1:], 1))
    t = q + 7.5
    return math.sqrt(2*math.pi) * cmath.exp((q+.5)*cmath.log(t)-t) * a


def zeta_iter_value(s):
    """Mirror of the finite GPU algorithm and conservative validity guards."""
    if not (-8 <= s.real <= 20 and abs(s.imag) <= 20):
        raise ValueError('За пределами диапазона приближения')
    if abs(s-1) < .01:
        raise ValueError('Вблизи полюса ζ')
    reflect = s.real < .5 and abs(s) >= .05
    q = 1-s if reflect else s
    denominator = 1-cmath.exp((1-q)*math.log(2))
    if abs(denominator) < .02:
        raise ValueError('Вблизи особенности формулы eta')
    z = zeta_reference(q)
    if reflect:
        z = (cmath.exp(s*math.log(2)+(s-1)*math.log(math.pi)) *
             cmath.sin(math.pi*s/2) * lanczos_gamma_right(1-s) * z)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError('Численное переполнение')
    return z


def iterate_zeta(s, iterations=100, tolerance=0.001):
    """Return status and step count; unsupported is distinct from divergence."""
    for i in range(iterations + 1):
        if abs(s-FIXED_POINT) < tolerance:
            return 'converged', i
        if i == iterations:
            break
        try:
            s = zeta_iter_value(s)
        except (ValueError, OverflowError):
            return 'unsupported', i
    return 'unresolved', iterations
