"""Recheck both injury trial polynomials for u_S at 100 rho = 35."""

import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from inputs import REFERENCE, prepare, require
from scipy import fft

HERE = Path(__file__).resolve().parent


def module_at(work, name):
    path = work / (name + ".py")
    shutil.copyfile(HERE / path.name, path)
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def full_trial(folder):
    n = 1024
    z = np.zeros((n, n), complex)
    rows = np.loadtxt(folder / "three.csv", dtype=int, delimiter=",")
    for i, (a, b) in enumerate(rows):
        m, k = i // 3 + 1, (1, 2, 4)[i % 3]
        z[m, k] = z[-m, k] = (a + 1j * b) * 1e-10
        z[m, -k] = z[-m, -k] = z[m, k].conjugate()
    c = 1 + fft.ifft2(z, norm="forward").real
    v, s = 2 * c / (1 + c), 2 / (1 + c**2)
    j = fft.fftfreq(n, 1 / n)
    rho = 0.35
    den = 1.25 * rho + j[:, None] ** 2 + 2j * j[None, :]
    Z = 1
    for _ in range(32):
        trial = fft.fft2(v + (1.25 - s) * Z, norm="forward") * rho / den
        Z = fft.ifft2(trial, norm="forward").real
    out = fft.fft2(Z, norm="forward")
    lines = []
    for m in range(151):
        for k in range(101):
            x = round(float(out[m, k].real) * 10**16)
            y = round(float(out[m, k].imag) * 10**16) if k else 0
            if x or y:
                lines.append(f"{m},{k},{x},{y}\n")
    return "".join(lines)


def run():
    (row,) = [v for v in REFERENCE["injury_residuals"] if v[:2] == ["S", 35]]
    _, r, nx, ny, m, k, grid, pg, se, interp = row
    fac = 5 * (Q((m + 3 * 20) ** 2, nx**2) + Q((k + 3 * 4) ** 2, ny**2))
    require((r, nx, ny, fac) == (35, 768, 512, Q(99325, 294912)), "grid and factor")
    err = Q(pg + 1, 77) / (1 - fac)
    require(pg == 151 and err < se == 3, "common error bound")
    with tempfile.TemporaryDirectory(prefix="peak-check-") as name:
        work = Path(name)
        prepare(work)
        propose = module_at(work, "propose")
        peaks = module_at(work, "verify_peaks")
        (work / "coefficients").mkdir()
        target = work / "coefficients" / "three_35.csv"
        propose.make("three", 35)
        trials = [
            (
                "Spatial cosine and temporal real Fourier transforms",
                (work / "proposals" / "three_35.csv").read_text(),
            ),
            ("Full two-dimensional Fourier transform", full_trial(work)),
        ]
        for label, trial in trials:
            target.write_text(trial)
            print(label, flush=True)
            data = {}
            bounds = peaks.check_case("three", 35, details=data)
            require(data["factor"] == fac and data["degrees"] == (m, k), "degrees and factor")
            require(math.floor(data["grid_max"] * 10**7) == grid, "grid maximum")
            require(data["residual"] * 10**9 <= pg, "residual for current implementation")
            require(data["interpolation"] * 10**9 <= interp, "interpolation")
            require(data["state_error"] * 10**9 <= err, "state error")
            require(bounds == (963944, 963984), "enclosure")
    lo = Q(grid, 10**7) - Q(se, 10**9) - Q(60, 10**16)
    hi = Q(grid + 1, 10**7) + Q(se + interp, 10**9) + Q(60, 10**16)
    require(lo >= Q("0.963944") and hi <= Q("0.963984"), "enclosure from displayed bounds")
    print(f"Common bound on scaled state error excluding 60/S_Z is {err} < {se}.")
    print("PASS. Both trials and the displayed bounds give [0.963944,0.963984].")


if __name__ == "__main__":
    run()
