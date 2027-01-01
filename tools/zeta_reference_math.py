"""CPU double-precision reference for the experimental iterated-zeta view."""
import cmath
import math

TERMS = 64
COEFFICIENTS = tuple(sum(math.comb(k, j) * 2.0**(-k-1) for k in range(j, TERMS))
                     for j in range(TERMS))
LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028,
           771.32342877765313, -176.61502916214059, 12.507343278686905,
           -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7)
FIXED_POINT = -0.295905005575214
LN2 = math.log(2)


def eta_sum(s, derivative=0):
    return sum(((-1)**j) * w * (-math.log(j+1))**derivative * cmath.exp(-s*math.log(j+1))
               for j, w in enumerate(COEFFICIENTS))


def zeta_reference(s):
    """Euler-transformed eta; local Taylor quotient at removable eta zeros."""
    s = complex(s)
    k = round(s.imag * LN2 / (2*math.pi))
    root = complex(1, k*2*math.pi/LN2)
    d = s-root
    if abs(d) < 1e-4:
        if k == 0:
            if abs(d) < 1e-14: raise ValueError('Полюс ζ в s=1')
            # Keep the eta constant for the genuine pole at k=0.
            return (eta_sum(root) + eta_sum(root,1)*d + eta_sum(root,2)*d*d/2) / (-cmath.expm1(-LN2*d) if hasattr(cmath, 'expm1') else (1-cmath.exp(-LN2*d)))
        # At k!=0 both numerator and denominator vanish; evaluate the analytic
        # quotient without catastrophic cancellation in float32 near 0/0.
        return (eta_sum(root,1)+eta_sum(root,2)*d/2+eta_sum(root,3)*d*d/6) / (LN2-LN2**2*d/2+LN2**3*d*d/6)
    return eta_sum(s) / (1-cmath.exp((1-s)*LN2))


def lanczos_loggamma_right(z):
    if z.real < .5: raise ValueError('Lanczos input out of range')
    q = z - 1
    a = LANCZOS[0] + sum(c / (q + i) for i, c in enumerate(LANCZOS[1:], 1))
    t = q + 7.5
    return .5*math.log(2*math.pi) + (q+.5)*cmath.log(t)-t+cmath.log(a)


def log_sin(z):
    # Stable for large imaginary parts, avoiding sinh/cosh overflow.
    if z.imag >= 0:
        return complex(z.imag-math.log(2), math.pi/2-z.real) + cmath.log(1-cmath.exp(complex(-2*z.imag, 2*z.real)))
    return complex(-z.imag-math.log(2), z.real-math.pi/2) + cmath.log(1-cmath.exp(complex(2*z.imag, -2*z.real)))


def zeta_iter_value(s):
    s = complex(s)
    if not math.isfinite(s.real) or not math.isfinite(s.imag): raise ValueError('NaN/Inf')
    if s.real > 30: return 1+0j
    if abs(s-1) < 1e-7: raise ValueError('Полюс ζ')
    # Avoid singular Gamma * zeta cancellation near zero and trivial zeros.
    reflect = s.real < .5 and abs(s) >= .05
    q = 1-s if reflect else s
    z = zeta_reference(q)
    if reflect:
        if s.imag == 0 and s.real < 0 and abs(s.real/2-round(s.real/2)) < 1e-12: return 0j
        try:
            factor = s*LN2+(s-1)*math.log(math.pi)+log_sin(math.pi*s/2)+lanczos_loggamma_right(1-s)
            z *= cmath.exp(factor)
        except (OverflowError, ValueError) as exc:
            raise ValueError('Переполнение') from exc
    if not (math.isfinite(z.real) and math.isfinite(z.imag)): raise ValueError('NaN/Inf')
    return z


def iterate_zeta(s, iterations=100, tolerance=0.01):
    for i in range(iterations + 1):
        if abs(s-FIXED_POINT) < tolerance: return 'converged', i
        if i == iterations: break
        try: s = zeta_iter_value(s)
        except (ValueError, OverflowError, ZeroDivisionError): return 'unsupported', i
    return 'unresolved', iterations
