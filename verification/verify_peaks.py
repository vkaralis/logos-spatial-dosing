"""Finite integer and rational checks for both Fourier witnesses in the spatial dosing study.
Use CPython 3.12 and NumPy. Run via reproduce.py for the full input preparation.
Usage: python3 verify_peaks.py [trial|three 1|35]. The number is 100*rho.
"""

import hashlib
import math
import sys
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
S = 10**16
D = S**3  # grid values carry one coefficient and two trig factors
SHA = {
    "trial": "1d2a673f8c1f1014e7ba9d726749cbc942d6d5b977efa8ef7e12605ecd19ee45",
    "three": "8de052e3e08e43952fc8a5833ed109aedbf05143ab08b2ebced5cc59ac204a6f",
}


def check(b):
    if not b:
        raise ArithmeticError("failed certificate")


def atan(d, n):
    return sum(Q((-1) ** i, (2 * i + 1) * d ** (2 * i + 1)) for i in range(n))


pi0 = Q("3.14159265358979323846264338327950")
check(pi0 < 16 * atan(5, 26) - 4 * atan(239, 9))
check(16 * atan(5, 27) - 4 * atan(239, 8) < pi0 + Q(1, 10**32))
check(Q("1.58") ** 27 / math.factorial(27) + Q(1, 10**32) < Q(1, 2 * S))


@lru_cache(None)
def roots(n):
    check(n % 4 == 0)
    w = np.empty((n, 2), dtype=object)
    for j in range(n // 4):
        t = 2 * pi0 * j / n
        a, b = [
            round(S * sum((-1) ** (i // 2) * t**i / math.factorial(i) for i in range(k, 27, 2)))
            for k in (0, 1)
        ]
        for h in range(4):
            w[j + h * n // 4] = a, b
            a, b = -b, a
    return w


def read_concentration(tag):
    data = (HOME / (tag + ".csv")).read_bytes()
    check(hashlib.sha256(data).hexdigest() == SHA[tag])
    ks = list(range(1, 23)) if tag == "trial" else [1, 2, 4]
    rows = data.splitlines()
    check(len(rows) == (880 if tag == "trial" else 60))
    c = [(0, 0, S, 0)]
    for i, row in enumerate(rows):
        a, b = map(int, row.split(b","))
        c.append((1 + i // len(ks), ks[i % len(ks)], a * 10**6, b * 10**6))
    return c


def check_case(tag, r, *, details=None):
    check(tag in SHA and r in (1, 35))
    nx, ny = (1024, 768) if tag == "trial" else (768, 512)
    z = [
        tuple(map(int, row.split(",")))
        for row in (HOME / "coefficients" / f"{tag}_{r}.csv").read_text().splitlines()
    ]
    c = read_concentration(tag)
    a = [(m, k, m * m * x - 2 * k * y, m * m * y + 2 * k * x) for m, k, x, y in z]

    def grid(coeffs):
        mx = max(m for m, k, x, y in coeffs)
        my = max(k for m, k, x, y in coeffs)
        check(mx <= 150 and my <= 100)
        re = np.zeros((mx + 1, my + 1), dtype=object)
        im = re.copy()
        mass = curv_x = curv_y = 0
        used = set()
        for m, k, x, y in coeffs:
            check(m >= 0 and k >= 0 and (m, k) not in used and (k or y == 0))
            used.add((m, k))
            f = (2 if m else 1) * (2 if k else 1)
            re[m, k], im[m, k] = f * x, f * y
            w = f * (abs(x) + abs(y))
            mass += w
            curv_x += m * m * w
            curv_y += k * k * w
        check(mass < 20 * S)
        X = roots(nx)[np.arange(nx // 2 + 1)[:, None] * np.arange(mx + 1) % nx, 0]
        Y = roots(ny)[np.arange(my + 1)[:, None] * np.arange(ny) % ny]
        # All entries in these object arrays are arbitrary-precision Python ints.
        check(all(type(q) is int for v in (X, Y, re, im) for q in v.flat))
        values = X @ (re @ Y[:, :, 0] - im @ Y[:, :, 1])
        check(all(type(q) is int for q in values.flat))
        interp = 5 * (Q(curv_x, S * nx**2) + Q(curv_y, S * ny**2))
        return values, interp, mx, my

    C, _, cx, cy = grid(c)
    Z, ez, zx, zy = grid(z)
    A, _, _, _ = grid(a)
    for arr, limit in ((C, 2), (Z, 2), (A, 5)):
        check(max(abs(arr.min()), abs(arr.max())) * 10 < (10 * limit - 1) * D)
    # H=100(1+c)(1+c^2)A+2r[(1+c)Z-c(1+c^2)], common denominator D^4
    peak = 0
    for ci, zi, ai in zip(C, Z, A):
        term = D * D + ci * ci
        h = 100 * (D + ci) * term * ai + 2 * r * D * ((D + ci) * zi * D - ci * term)
        peak = max(peak, abs(h.min()), abs(h.max()))
    fac = 5 * (Q((zx + 3 * cx) ** 2, nx**2) + Q((zy + 3 * cy) ** 2, ny**2))
    check(fac < 1)
    # Geometric error, rounded root error, and maximum principle.
    hg = Q(peak, D**4)
    state_err = (hg + Q(1, 10**9)) / (1 - fac) / (2 * r * Q(11, 10))
    top = Q(Z.max(), D)
    radius = state_err + Q(60, S)
    lo = math.floor((top - radius) * 10**6)
    hi = math.ceil((top + radius + ez) * 10**6)
    print(tag, "100rho", r, "grid", nx, ny, "degrees", zx, zy)
    print("ceil(1e9*grid_residual)", math.ceil(hg * 10**9), "factor", fac)
    print(
        "ceil(1e9*state_error)",
        math.ceil(state_err * 10**9),
        "ceil(1e9*interpolation)",
        math.ceil(ez * 10**9),
    )
    print("1e6*peak in", lo, hi, flush=True)
    check(
        hi
        < {
            ("trial", 1): 876000,
            ("trial", 35): 995000,
            ("three", 1): 853000,
            ("three", 35): 965000,
        }[tag, r]
    )
    if details is not None:
        details.update(
            residual=hg,
            factor=fac,
            state_error=state_err,
            interpolation=ez,
            grid_max=top,
            degrees=(zx, zy),
        )
    return lo, hi


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check_case(sys.argv[1], int(sys.argv[2]))
    else:
        check(len(sys.argv) == 1)
        for r in (1, 35):
            f, s = check_case("trial", r), check_case("three", r)
            check(s[1] < f[0])
        print("PASS")
