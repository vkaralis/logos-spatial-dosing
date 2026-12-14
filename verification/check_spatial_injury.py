"""Peak-injury certificate for both product patterns, rho = 7/20.
No floating-point arithmetic enters the checks after rounding the proposal.
"""

from fractions import Fraction as F
from math import ceil, factorial, floor

import numpy as np


def require(cond):
    if not cond:
        raise ArithmeticError("check failed")


def angular(n):
    def at(x, j):
        return sum((-1) ** i * x ** (2 * i + 1) / (2 * i + 1) for i in range(j + 1))

    pi = F("3.14159265358979323846264338327950")
    require(pi < 16 * at(F(1, 5), 25) - 4 * at(F(1, 239), 8))
    require(pi + F(1, 10**32) > 16 * at(F(1, 5), 26) - 4 * at(F(1, 239), 7))
    require(F("1.58") ** 27 / factorial(27) < F(1, 10**21))
    rt = [None] * n
    for j in range(n // 4):
        t = 2 * pi * j / n
        a, b = [
            round(S * sum((-1) ** (i // 2) * t**i / factorial(i) for i in range(k, 27, 2)))
            for k in (0, 1)
        ]
        for h in range(4):
            rt[j + h * n // 4] = (a, b)
            a, b = -b, a
    return np.array(rt, dtype=object)


S = 10**16
n = 1024
rt = angular(n)
B = 2560


def coeffs(p):
    d = {(0, 0): B}
    for m, j in ((1, 9), (3, -1)):
        for k, l in ((1, 9), (3, -1)):
            for s in (-1, 1):
                for r in (-1, 1):
                    d[s * m * p, r * k] = -9 * j * l
    return d


def proposal(p):
    N = 512
    j = np.arange(N // 2 + 1)[:, None]
    k = np.arange(N // 2 + 1)[None, :]
    from scipy import fft

    def inv(z):
        return fft.dct(fft.irfft(z, axis=1), type=1, axis=0) * N

    def tr(z):
        return fft.rfft(fft.dct(z, type=1, axis=0), axis=1) / N**2

    z = np.zeros((N // 2 + 1, N // 2 + 1), complex)
    for (m, t), v in coeffs(p).items():
        if m >= 0 and t >= 0:
            z[m, t] = v / B
    c = inv(z)
    rho = 0.35
    s = 2 / (1 + c * c)
    v = 2 * c / (1 + c)
    Z = 1
    for _ in range(40):
        a = tr(v + (1.25 - s) * Z) * rho / (rho * 1.25 + j * j + 2j * k)
        Z = inv(a)
    # Only the following signed integers define the trial. Omit tiny coefficients.
    out = []
    for m in range(0, 100, p):
        for t in range(46):
            r = round(float(a[m, t].real) * S)
            i = round(float(a[m, t].imag) * S) if t else 0
            if r or i:
                out.append([m, t, r, i])
    return out


def mul(a, b):
    out = {}
    for (j, k), x in a.items():
        for (l, t), y in b.items():
            pos = j + l, k + t
            out[pos] = out.get(pos, 0) + x * y
    return out


def linear(*args):
    out = {}
    for s, d in args:
        for pos, val in d.items():
            out[pos] = out.get(pos, 0) + s * val
    return out


for p in (1, 3):
    co = proposal(p)
    c = coeffs(p)
    a = linear((1, c), (B, {(0, 0): 1}))
    b = linear((1, mul(c, c)), (B * B, {(0, 0): 1}))
    h = mul(a, b)
    g = mul(c, b)
    peak = np.zeros((n // 2 + 1, n), dtype=object)
    width = 0
    total = 0
    err = 0
    zr, zi = {}, {}
    for m, t, r, i in co:
        require(0 <= m <= 99 and 0 <= t <= 45 and (t or i == 0) and (m, t) not in zr)
        for j in {m, -m}:
            for k in {t, -t}:
                zr[j, k] = r
                zi[j, k] = i if k >= 0 else -i
    for comp, Z in enumerate([zr, zi]):
        d = {
            (j, k): j * j * val + 2 * k * (-zi[j, k] if not comp else zr[j, k])
            for (j, k), val in Z.items()
        }
        residual = linear((20, mul(h, d)), (14 * B * B, mul(a, Z)), (-14 * S if not comp else 0, g))
        err += sum(map(abs, residual.values()))
    # Separable exact grid evaluation with integer cosine and sine enclosures.
    w = np.zeros((100, 46), dtype=object)
    u = w.copy()
    for m, t, r, i in co:
        f = (2 if m else 1) * (2 if t else 1)
        total += f * (abs(r) + abs(i))
        width += f * (m * m + t * t) * (abs(r) + abs(i))
        w[m, t] = r * f
        u[m, t] = i * f
    require(total < 2 * S)
    grid = np.arange(n)
    A = rt[(np.arange(n // 2 + 1)[:, None] * np.arange(100)) % n, 0]
    T = rt[(np.arange(46)[:, None] * grid) % n]
    peak = A @ (w @ T[:, :, 0] - u @ T[:, :, 1])
    center = F(int(peak.max()), S**3)
    margin = F(err * 10, 154 * B**3 * S) + F(6, S)
    lo = center - margin
    hi = center + margin + F(5 * width, n * n * S)
    print(
        "floor(grid peak * 1e7)",
        floor(center * 10**7),
        "ceil(interpolation * 1e7)",
        ceil(F(5 * width * 10**7, n * n * S)),
    )
    require(
        floor(10000 * (lo - 1) + F(1, 2))
        == floor(10000 * (hi - 1) + F(1, 2))
        == (492 if p == 1 else -1235)
    )
    print(
        "pattern",
        p,
        "terms",
        len(co),
        "residual bound in 1e-10",
        ceil(F(err * 10**10, B**3 * S)),
        "peak in 1e-6",
        floor(lo * 10**6),
        ceil(hi * 10**6),
        flush=True,
    )
    if p == 1:
        require(lo >= F("1.049212") and hi <= F("1.049218") and err * 10**10 <= 32 * B**3 * S)
    else:
        require(lo >= F(".876531") and hi <= F(".876537") and err * 10**10 <= 190 * B**3 * S)
    if p == 1:
        broad_lower = lo
    else:
        require(50 * (broad_lower - hi) > F("8.63"))
        print(
            "Worst-case error for percentage change in peak injury exceeds 8.63 percentage points."
        )
