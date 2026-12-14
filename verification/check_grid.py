"""Internal continuum certificate kernel. Run via reproduce.py in the project root.
The initial guess may depend on the FFT library. Every accepted
result is checked afresh against the continuous equations.
Use --export-states DIR to save exact trial states, or --read-states DIR
to verify them without SciPy or floating-point FFT iteration.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import ctypes as ct
import math
import subprocess
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def state_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-states", type=Path)
    group.add_argument("--read-states", type=Path)
    args = parser.parse_args()
    return args.export_states, args.read_states


if __name__ == "__main__" and not any(os.getenv(k) for k in ("LOGOS_EXPORT", "LOGOS_READ")):
    _export, _read = state_arguments()
else:
    _export, _read = [
        Path(os.environ[k]) if os.getenv(k) else None for k in ("LOGOS_EXPORT", "LOGOS_READ")
    ]
if _export and _read:
    raise ValueError("Choose export or replay, not both")
if _export:
    _export = _export.resolve()
    _export.mkdir(parents=True, exist_ok=True)
if _read:
    _read = _read.resolve()
if not _read:
    from scipy import fft
import itertools
from functools import lru_cache

os.chdir(Path(__file__).resolve().parent)
subprocess.run(
    [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "kernel.cpp",
        "-o",
        "kernel.so",
    ],
    check=True,
)
lib = ct.CDLL("./kernel.so")
lib.grid.argtypes = [ct.c_int, ct.c_int, ct.c_int64, ct.c_int, ct.c_int] + [ct.c_void_p] * 4
lib.grid.restype = None
S = 1 << 56


def check(b):
    if not b:
        raise ArithmeticError("certificate failed")


# Prove the polynomial weight bound by conversion to Bernstein coefficients.
# For each gate, the multiplier of B (power 8) or divisor of
# (2.2-c)^5 (power 4), followed by an upper bound on the weighted Q.
GATES = {
    (180, 8): (1, 19),
    (162, 8): (1, 45),
    (198, 8): (3, 27),
    (350, 8): (200, 300),
    (180, 4): (20, 120),
    (350, 4): (2, 85),
}


@lru_cache(None)
def weight(chi=180, power=8):
    scale, cap = GATES[chi, power]
    from math import comb

    import numpy.polynomial.polynomial as pp

    C = [
        1843691139797,
        -3515939971510,
        3044829502052,
        -2387024623485,
        1683800159980,
        -1058349029174,
        583957707906,
        -276478446405,
        108393023054,
        -33157651378,
        7070603745,
        -792346451,
    ]
    x = np.array([F(-1), F(2)], object)
    a, b = [F(1)], x
    p = pp.polyadd([F(C[0])], C[1] * b)
    for c in C[2:]:
        a, b = b, pp.polysub(2 * pp.polymul(x, b), a)
        p = pp.polyadd(p, c * b)
    if power == 4:
        p = pp.polypow(np.array([F(21, 10), F(-9, 5)], object), 5) / scale
    else:
        p = p * scale / 10**13
    q = pp.polyadd([F(1)], pp.polypow(np.array([F(100, chi), F(1800, chi)], object), power))
    p = pp.polymul(p, q)
    n = len(p) - 1
    check(n == (19 if power == 8 else 9) and all(isinstance(z, F) for z in p))
    v = [sum(p[k] * F(comb(i, k), comb(n, k)) for k in range(i + 1)) for i in range(n + 1)]

    def split(v, d):
        if min(v) >= 1 and max(v) <= cap:
            return d
        check(d < 15)
        l = [v[0]]
        r = [v[-1]]
        while len(v) > 1:
            v = [(a + b) / 2 for a, b in itertools.pairwise(v)]
            l.append(v[0])
            r.append(v[-1])
        return max(split(l, d + 1), split(r[::-1], d + 1))

    print(f"weight: 1 <= B Q <= {cap}, depth", split(v, 0))
    return cap


@lru_cache(None)
def roots(n):
    def atan(x, k):
        return sum((-1) ** i * x ** (2 * i + 1) / (2 * i + 1) for i in range(k + 1))

    p = F("3.14159265358979323846264338327950")
    check(p < 16 * atan(F(1, 5), 25) - 4 * atan(F(1, 239), 8))
    check(p + F(1, 10**32) > 16 * atan(F(1, 5), 26) - 4 * atan(F(1, 239), 7))
    check(F("1.58") ** 27 / math.factorial(27) < F(1, 10**21))
    rt = np.zeros((n, 2), np.int64)
    for j in range(n // 4):
        t = 2 * p * j / n
        a, b = [
            round(S * sum((-1) ** (i // 2) * t**i / math.factorial(i) for i in range(k, 27, 2)))
            for k in (0, 1)
        ]
        for h in range(4):
            rt[j + h * n // 4] = (a, b)
            a, b = -b, a
    return rt


def coefficients(tag):
    if tag in ("p1", "p2", "p3"):
        j = int(tag[1])
        return [
            (j * m, k, F(-9 * qm * qk, 10 * 4 * 64), 0)
            for m, qm in [(1, 9), (3, -1)]
            for k, qk in [(1, 9), (3, -1)]
        ]
    if tag == "sparse":
        data = np.loadtxt("three.csv", dtype=int, delimiter=",")
        check(data.shape == (60, 2))
        return [
            (i // 3 + 1, (1, 2, 4)[i % 3], F(int(x), 10**10), F(int(y), 10**10))
            for i, (x, y) in enumerate(data)
        ]
    if tag == "first":
        z = np.loadtxt("first.txt", dtype=int)
        return [
            (2 * m, k, F(int(z[m - 1, k - 1]), 4000000), F(int(-z[m + 9, k - 1]), 4000000))
            for m in range(1, 11)
            for k in range(1, 11)
        ]
    data = np.loadtxt("trial.csv", dtype=int, delimiter=",")
    check(tag == "new" and data.shape == (880, 2))
    return [
        (i // 22 + 1, i % 22 + 1, F(int(x), 10**10), F(int(y), 10**10))
        for i, (x, y) in enumerate(data)
    ]


def sample(tag, D, l, n=2048, chi=180, power=8, *, details=None):
    base = (chi, power) == (180, 8)
    if not base:
        check(tag in ("p1", "p3") and D == 2 and l == 500000 and n == 1024)
    cap = weight(chi, power)
    co = coefficients(tag)
    mx = max(q[0] for q in co)
    mt = max(q[1] for q in co)
    lx = n // 2 - 1 - 19 * mx
    lt = n // 2 - 1 - 19 * mt
    # The source term B Q xi can reach degree 20*m.
    check(max(lx + 19 * mx, 20 * mx) <= n // 2 - 1 and max(lt + 19 * mt, 20 * mt) <= n // 2 - 1)
    check(lx > 0 and lt > 0 and n <= 2048 and (n & (n - 1)) == 0)
    xfix = np.zeros((n, n, 2), np.int64)
    for i, j, c, d in co:
        check(abs(c) + abs(d) < 1 and 0 < i < n // 2 and 0 < j < n // 2)
        xfix[i, j] = xfix[-i, j] = round(c * S), round(d * S)
        xfix[i, -j] = xfix[-i, -j] = round(c * S), -round(d * S)
    # Index limits and real/even symmetry determine all remaining entries.
    key = f"{tag}_D{D}_L{l}_N{n}_chi{chi}_p{power}.npz"
    approx = np.zeros_like(xfix)
    quadrant = approx[: lx + 1, : lt + 1, :]
    if _read:
        with np.load(_read / key, allow_pickle=False) as data:
            trial = data["coeff"]
            check(
                trial.shape == quadrant.shape
                and trial.dtype.kind == "i"
                and trial.dtype.itemsize == 8
            )
            check(int(trial.min()) >= -S and int(trial.max()) <= S)
            check(np.all(trial[:, 0, 1] == 0))
            quadrant[:] = trial
    else:
        X = xfix[: n // 2 + 1, : n // 2 + 1, :]
        x = np.arange(n // 2 + 1)[:, None]
        t = np.arange(n // 2 + 1)[None, :]

        def inv(z):
            return fft.dct(fft.irfft(z, axis=1), type=1, axis=0) * n

        def tr(z):
            return fft.rfft(fft.dct(z, type=1, axis=0), axis=1) / n**2

        xi = inv((X[:, :, 0] + 1j * X[:, :, 1]) / S)
        scale = chi / 1000
        h = 1 / (1 + ((1 + xi) / scale) ** power) - 1 / (1 + (1 / scale) ** power)
        L = l / 1.0e6
        a = 0.3
        k = 1 + L / 2
        R = 1 / (k + D * x * x + 2j * t)
        for _ in range(22 if L <= 0.7 else int(24 * (1 + L))):
            z = tr(0.3 - 0.2 * xi + L * h + (k - 1 - L * h) * a) * R
            a = inv(z)
        check(np.max(abs(z)) < 1)
        z = z[: lx + 1, : lt + 1]
        approx[: lx + 1, : lt + 1, 0] = np.rint(z.real * S)
        approx[: lx + 1, : lt + 1, 1] = np.rint(z.imag * S)
        approx[:, 0, 1] = 0
        if _export:
            with (_export / key).open("wb") as handle:
                np.savez_compressed(handle, coeff=quadrant)
    approx[-lx:, : lt + 1] = approx[lx:0:-1, : lt + 1]
    approx[:, -lt:] = approx[:, lt:0:-1]
    approx[:, -lt:, 1] *= -1
    rt = roots(n)
    out = np.zeros(5, np.int64)
    lib.grid(
        n, D, l, chi, power, rt.ctypes.data, xfix.ctypes.data, approx.ctypes.data, out.ctypes.data
    )
    xx, uu, ob, rms, _rm = (F(int(a), S) for a in out)
    cmax = (xx + F("0.000000001")) / (1 - F(5 * (mx**2 + mt**2), n * n))
    umax = 8 * (uu + F("0.000000001")) / (1 - F(5 * (mx**2 + mt**2), n * n))
    if tag in ("new", "first", "sparse"):
        check(cmax < F(".9") and umax < 8)
    if tag == "new":
        check(cmax < F(".897887") and umax < F("7.997870"))
    if tag == "sparse":
        check(cmax < F(".899253") and umax < F("7.992364"))
    # All output rounding is outwards.
    factor = F("1.514") if base else F("1.526")
    allowance = F(12 if base else 25, 10**9)
    rad = F("0.000000004") + factor * cap * (rms + F("0.000000006") + F(l, 10**6) * allowance)
    gain = ob - F(".3")

    def bounds(lo, hi, n):
        return (math.floor(lo * 10**n), math.ceil(hi * 10**n))

    outg = bounds(gain - rad, gain + rad, 9)
    outp = bounds((gain - rad) * F(1000, 3), (gain + rad) * F(1000, 3), 5)
    # Require the reference enclosures independently of the textual log.
    if base and D == 2:
        envelope = {
            ("new", 197200): (-30427, -6019, 41574),
            ("new", 197700): (6837, 31304, 41676),
            ("new", 260000): (4602263, 4634012, 54257),
            ("new", 500000): (21463947, 21522432, 100443),
            ("sparse", 260000): (762405, 762961, 39),
            ("p1", 500000): (-5336298, -5335598, 1),
            ("p3", 500000): (7163098, 7163805, 13),
        }
        if (tag, l) in envelope:
            low, high, rmax = envelope[tag, l]
            check(low <= outg[0] <= outg[1] <= high and rms * 10**11 <= rmax)
        for what, left, right in [
            ("first", 257000, 258500),
            ("p1", 627000, 628000),
            ("p3", 371000, 372000),
        ]:
            if tag == what and l == left:
                check(outg[1] < 0)
            if tag == what and l == right:
                check(outg[0] > 0)
    print(
        tag,
        D,
        l,
        "bounds cdev,u-dev (1e-6)",
        math.ceil(cmax * 10**6),
        math.ceil(umax * 10**6),
        "RMS (1e-11)",
        math.ceil(rms * 10**11),
        "G (1e-9)",
        outg,
        "% (1e-5)",
        outp,
        flush=True,
    )
    if details is not None:
        details.update(
            gain=(gain - rad, gain + rad),
            mean_a=F(int(approx[0, 0, 0]), S),
            rms=rms,
            cmax=cmax,
            umax=umax,
        )
    return outg, outp


if __name__ == "__main__":
    for l in [197200, 197700, 260000, 500000]:
        sample("new", 2, l)
    for l in [257000, 258500, 260000]:
        sample("first", 2, l)
    for tag in ["p1", "p3"]:
        for l in [0, 500000, 1000000, 2000000, 5000000, 15000000] + (
            [627000, 628000] if tag == "p1" else [371000, 372000]
        ):
            sample(tag, 2, l, 1024)
    for d in [0, 1, 2]:
        sample("p1", d, 670000, 1024)
