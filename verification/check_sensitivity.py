"""Check the curvature inequality and the sensitivity estimates on two grids."""

import csv
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from inputs import REFERENCE, prepare, require, write_csv
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq


def coefficients(folder, tag):
    with (folder / (tag + ".csv")).open() as f:
        return [tuple(map(int, row)) for row in csv.reader(f)]


def exact_bounds(three, trial):
    # Signed coefficients on the full reflected torus, scaled by 10^10.
    x = {}
    for i, (real, imag) in enumerate(three):
        m, k = 1 + i // 3, [1, 2, 4][i % 3]
        for j in (m, -m):
            x[j, k] = real, imag
            x[j, -k] = real, -imag
    es = Q(sum(a * a + b * b for a, b in x.values()), 10**20)
    ef = Q(4 * sum(a * a + b * b for a, b in trial), 10**20)
    z = Q(0)
    for (m, k), (a, b) in x.items():
        d = 1 + 2 * m * m
        real = imag = 0
        for (j, l), (p, q) in x.items():
            r, s = x.get((-m - j, -k - l), (0, 0))
            real += p * r - q * s
            imag += p * s + q * r
        # Real part after applying the multiplier 1/(1+2m^2+2ik).
        z += Q((a * d + b * 2 * k) * real - (b * d - a * 2 * k) * imag, d * d + 4 * k * k)
    z /= 10**30
    w1 = 1 / (1 + (1 / Q(".18")) ** 8)
    lower = (Q(".3") - Q(".26") * w1) * es - Q(".2") * z
    require(Q(".255453") < es < Q(".255454") and ef < Q(".217"), "energy bounds")
    require(Q("-.007587") < z < Q("-.007586"), "constant Fourier coefficient")
    require(
        (Q(".3") - Q(".26") * w1) * Q(".255453") + Q(".2") * Q(".007586") > Q(".07815"),
        "printed lower bound",
    )
    require(lower > Q(".07815"), "curvature sensitivity")
    require(
        REFERENCE["gain_bounds"][:2] == ["[762405,762961]", "[4602263,4634012]"], "gain enclosures"
    )
    upper_s = Q(".000762961") - Q(".01") * Q(".07815")
    lower_f = Q(".004602263") - Q(".01") * Q(".217")
    require(upper_s < Q("-.0000185") and lower_f > Q(".00243"), "gain signs")
    print("Exact inequalities passed. Diagnostic values rounded for display:")
    print(f"E_S {float(es):.10f} E_F {float(ef):.10f} <w xi^2> {float(z):.10f}")
    print("G_0.21(u_S) < -0.0000185, G_0.21(u_F) > 0.00243")


def estimates(rows, ks, n):
    # Double precision only here. x and y=2t both range over [0,2pi).
    x = np.arange(n) * 2 * np.pi / n
    data = np.asarray([a + 1j * b for a, b in rows]).reshape(-1, len(ks))
    v = np.cos(np.outer(x, np.arange(1, len(data) + 1))) @ data
    phase = np.exp(1j * np.outer(ks, x))
    multiplier = 1 / (1.13 + 2 * (n * fftfreq(n))[:, None] ** 2 + 2j * (n * rfftfreq(n))[None, :])
    out = []
    for alpha, chi in [(0, 0.18), (0, 0.162), (1 / 16, 0.18), (1 / 12, 0.18)]:
        xi = 4e-10 * ((v * np.sinc(alpha * np.array(ks))) @ phase).real
        c = 1 + xi
        r = 0.26 * (1 / (1 + (c / chi) ** 8) - 1 / (1 + (1 / chi) ** 8))
        a = 0.3
        for step in range(22):
            a = irfft2(rfft2(0.3 - 0.2 * xi + r + (0.13 - r) * a) * multiplier)
        for kappa in [0.2, 0.21] if (alpha == 0 and chi == 0.18) else [0.2]:
            effect = a * (1 + (0.6 + 0.15 * np.cos(x[:, None])) * xi - kappa * xi**2)
            out.append(100 * (effect.mean() / 0.3 - 1))
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        folder = Path(work)
        prepare(folder)
        three = coefficients(folder, "three")
        trial = coefficients(folder, "trial")
    exact_bounds(three, trial)
    results = []
    rows = REFERENCE["sensitivity_pct"]
    require(len(rows) == 5, "table dimensions")
    print("Effect changes (%) for baseline, curvature, half-response and two smoothing widths.")
    for j, (regimen, values, ks) in enumerate(
        [("S", three, [1, 2, 4]), ("F", trial, range(1, 23))]
    ):
        for n in (512, 1024):
            got = estimates(values, ks, n)
            require([f"{v:+.3f}" for v in got] == [p[j] for p in rows], "numerical comparison")
            results.append([regimen, n, *got])
            print(regimen, n, " ".join(f"{v:+.6f}" for v in got))
    write_csv(
        "sensitivity_pct",
        ["regimen", "grid", "baseline", "kappa_0.21", "chi_0.162", "alpha_1_16", "alpha_1_12"],
        results,
    )
    print("Both grids match all ten reference values.")
