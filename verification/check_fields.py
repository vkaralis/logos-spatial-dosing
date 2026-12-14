"""Re-evaluate the differential equations on exported periodic grids with NumPy."""

import csv
import os
from pathlib import Path

import numpy as np
from inputs import require, write_csv


def check_state(tag, data, expected):
    n = 512
    angle = 2 * np.pi * np.arange(n) / n
    x = angle[:, None]
    product = tag in ("1", "3")
    L = 0.5 if product else 0.26
    require(data["D"] == 2 and data["L"] == L, f"Parameters for u_{tag}")
    np.testing.assert_allclose(data["x"], angle, atol=1e-14, rtol=0)
    np.testing.assert_allclose(data["t"], angle / 2, atol=1e-14, rtol=0)
    u, c, a, f = (data[key] for key in ("u", "c", "a", "f"))
    modes = np.fft.fftfreq(n, 1 / n)

    def diffusion(field, coefficient):
        # Full complex FFT. Take the real derivative, which gives zero for the
        # first derivative of the temporal Nyquist component on these nodes.
        symbol = coefficient * modes[:, None] ** 2 + 2j * modes[None, :]
        return np.fft.ifft2(np.fft.fft2(field) * symbol).real

    errors = []

    def record(name, value, limit):
        largest = float(np.max(np.abs(value)))
        require(largest < limit, f"u_{tag} {name} residual {largest} >= {limit}")
        errors.append((tag, name, largest, limit))

    def even(name, field):
        require(field.shape == (n, n), f"Shape of {name}")
        record("symmetry_" + name, field[1 : n // 2] - field[-1 : n // 2 : -1], 1e-10)

    xi = c - 1
    for name, field in (("u", u), ("c", c), ("a", a)):
        even(name, field)
    for axis in (0, 1):
        record(f"dose_mean_axis_{axis}", u.mean(axis=axis) - 8, 1e-10)
        record(f"auc_mean_axis_{axis}", c.mean(axis=axis) - 1, 1e-12)

    # Evaluate the reaction equations directly, independently of the
    # shifted fixed-point updates used to produce the fields.
    loss = 0.7 + 0.2 * xi
    gate = 0.18**8 / (0.18**8 + c**8)
    recovery = 1 - loss + L * (gate - 0.18**8 / (0.18**8 + 1))
    record("concentration", diffusion(c, 0.1) + 8 * c - u, 1e-9)
    record("sensitivity", diffusion(a, 2) - recovery * (1 - a) + loss * a, 1e-6)
    record("response", f - (1 + (0.6 + 0.15 * np.cos(x)) * xi - 0.2 * xi**2), 1e-13)
    record("J", np.mean(a * f) - expected["J"], 1e-13)
    for rho in (0.35,) if product else (0.01, 0.35):
        name = f"Z_{round(rho * 100):02d}"
        z = data[name]
        even(name, z)
        record(name, diffusion(z, 1) - rho * (2 * c / (1 + c) - 2 * z / (1 + c * c)), 1e-9)
        record(f"T_{rho}", np.max(z) - expected[f"T_{rho}"], 1e-13)
    return errors


def run():
    rows = []
    with (Path(os.environ["LOGOS_TABLES"]) / "independent_grids.csv").open(encoding="utf-8") as f:
        grid = list(csv.DictReader(f))
    for tag in ("1", "3", "S", "F"):
        target = {r["quantity"]: float(r["n512"]) for r in grid if r["regimen"] == tag}
        with np.load(Path(os.environ["LOGOS_FIELDS"]) / f"u_{tag}.npz", allow_pickle=False) as data:
            rows.extend(check_state(tag, data, target))
    write_csv("field_residuals", ["regimen", "test", "max_abs_error", "tolerance"], rows)
    print(f"PASS. {len(rows)} checks of the exported fields passed on the 512 x 512 grid.")


if __name__ == "__main__":
    run()
