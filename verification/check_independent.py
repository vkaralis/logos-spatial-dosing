"""Independent double-precision evaluation on two periodic grids.

The state solvers are independent of the continuous certificate checks.
Axis 0 is the even spatial extension and axis 1 is y = 2t.
"""

import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from inputs import prepare, require, write_csv
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq


def deviation(tag, angle, pairs):
    x = angle[:, None]
    y = angle[None, :]
    if tag in ("1", "3"):

        def P(v):
            return (3 * v - v**3) / 2

        return -0.9 * P(np.cos(int(tag) * x)) * P(np.cos(y))

    # Positive spatial cosine modes and the negative sine convention in time.
    m = np.arange(1, 21 if tag == "S" else 41)
    k = np.array([1, 2, 4]) if tag == "S" else np.arange(1, 23)
    ab = pairs[tag].reshape(len(m), len(k), 2)
    time = ab[:, :, 0] @ np.cos(k[:, None] * y) - ab[:, :, 1] @ np.sin(k[:, None] * y)
    return 4e-10 * (np.cos(x * m[None, :]) @ time)


def evaluate(tag, n, pairs, output=None):
    angle = 2 * np.pi * np.arange(n, dtype=np.float64) / n
    m2 = (n * fftfreq(n))[:, None] ** 2
    dt = (2j * n * rfftfreq(n))[None, :]
    xi = deviation(tag, angle, pairs)
    require(xi.dtype == np.float64 and xi.shape == (n, n), "concentration grid")
    c = 1 + xi
    L = 0.5 if tag in ("1", "3") else 0.26
    h = 1 / (1 + (c / 0.18) ** 8) - 1 / (1 + (1 / 0.18) ** 8)
    f = 1 + (0.6 + 0.15 * np.cos(angle[:, None])) * xi - 0.2 * xi**2
    a = np.full_like(c, 0.3)
    den_a = 1 + L / 2 + 2 * m2 + dt  # D = 2
    for _ in range(25):
        a = irfft2(rfft2(0.3 - 0.2 * xi + L * h + (L / 2 - L * h) * a) / den_a)
    J = float(np.mean(a * f))
    v, s = 2 * c / (1 + c), 2 / (1 + c * c)
    result = {"J": J}
    if output is not None:
        # Apply Q to the concentration through its Fourier multiplier.
        rate = 8 + irfft2((8 + 0.1 * m2 + dt) * rfft2(xi))
        for axis in (0, 1):
            require(np.max(np.abs(rate.mean(axis=axis) - 8)) < 1e-10, "rate marginal")
            require(np.max(np.abs(xi.mean(axis=axis))) < 1e-12, "concentration marginal")
        require(np.max(np.abs(rate - 8)) <= 8 + 1e-10, "nodal rate")
        require(np.max(np.abs(xi)) <= 0.9 + 1e-12, "nodal concentration")
        fields = {"x": angle, "t": angle / 2, "L": L, "D": 2, "c": c, "u": rate, "a": a, "f": f}
    for rho in (0.35,) if tag in ("1", "3") else (0.01, 0.35):
        Z = np.ones_like(c)
        den_z = 1.25 * rho + m2 + dt
        for _ in range(33):
            Z = irfft2(rho * rfft2(v + (1.25 - s) * Z) / den_z)
        require(Z.dtype == a.dtype == np.float64, "double precision")
        result[f"T_{rho}"] = float(np.max(Z))
        if output is not None:
            fields[f"Z_{round(100 * rho):02d}"] = Z
    if output is not None:
        np.savez_compressed(output / f"u_{tag}.npz", **fields)
    return result


def check_enclosures(tag, values):
    # Gains are in billionths. Nodal peaks provide a consistency check.
    gain_bounds = {
        "1": (-5336298, -5335598),
        "3": (7163098, 7163805),
        "S": (762405, 762961),
        "F": (4602263, 4634012),
    }
    peak_bounds = {
        "1": {"T_0.35": (1.04921, 1.04922)},
        "3": {"T_0.35": (0.87653, 0.87654)},
        "S": {"T_0.01": (0.8528, 0.8529), "T_0.35": (0.9639, 0.9640)},
        "F": {"T_0.01": (0.8751, 0.8753), "T_0.35": (0.9944, 0.9946)},
    }
    lo, hi = gain_bounds[tag]
    require(lo <= (values["J"] - 0.3) * 1e9 <= hi, f"Mean effect gain for u_{tag}")
    for key, (lo, hi) in peak_bounds[tag].items():
        require(lo <= values[key] <= hi, f"{key} for u_{tag}")


def run():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
    print("rfft2/irfft2, double precision, D=2, 25 sensitivity and 33 injury steps")
    with TemporaryDirectory(prefix="grids-") as work:
        folder = Path(work)
        prepare(folder)
        pairs = {
            tag: np.loadtxt(folder / file, dtype=np.int64, delimiter=",")
            for tag, file in (("S", "three.csv"), ("F", "trial.csv"))
        }
    results = []
    differences = {"J": [], "T": []}
    print("regimen  quantity       256 x 256       512 x 512        absolute difference")
    for tag in ("1", "3", "S", "F"):
        small = evaluate(tag, 256, pairs)
        path = os.getenv("LOGOS_FIELDS")
        large = evaluate(tag, 512, pairs, Path(path) if path else None)
        check_enclosures(tag, small)
        check_enclosures(tag, large)
        for key in small:
            diff = abs(large[key] - small[key])
            results.append([tag, key, small[key], large[key], diff])
            differences[key[0]].append(diff)
            print(f"u_{tag}      {key:7s}  {small[key]:.12f}  {large[key]:.12f}   {diff:.9e}")
    for key, limit in (("J", 4e-9), ("T", 7e-6)):
        largest = max(differences[key])
        print(f"Maximum difference for {key} = {largest:.10e}")
        require(largest < limit, f"Grid agreement tolerance for {key}")
    write_csv(
        "independent_grids", ["regimen", "quantity", "n256", "n512", "abs_difference"], results
    )
    print("PASS. Both grids agree with the reference enclosures and meet the grid tolerances.")


if __name__ == "__main__":
    run()
