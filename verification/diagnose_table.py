"""Check the outcome intervals at two resolutions. These floating-point extrema are grid maxima.
The interval enclosures use the separate integer programs and interpolation bounds.
"""

import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq


def calculate(tag, n):
    modes = 20 if tag == "S" else 40
    ks = [1, 2, 4] if tag == "S" else list(range(1, 23))
    raw = np.loadtxt("three.csv" if tag == "S" else "trial.csv", delimiter=",", dtype=np.int64)
    x = 2 * np.pi * np.arange(n) / n
    cosines = np.cos(np.outer(x, np.arange(1, modes + 1)))
    data = (raw[:, 0] + 1j * raw[:, 1]).reshape(modes, len(ks))
    xi = 4e-10 * ((cosines @ data) @ np.exp(1j * np.outer(ks, x))).real
    c = 1 + xi
    spatial = (n * fftfreq(n))[:, None] ** 2
    temporal = 2j * n * rfftfreq(n)[None, :]

    def solve(D, s, source):
        shift = (s.max() + s.min()) / 2
        inverse = 1 / (shift + D * spatial + temporal)
        y = source.mean() / s.mean()
        for step in range(256):
            new = irfft2(inverse * rfft2(source + (shift - s) * y))
            if np.max(np.abs(new - y)) < 2e-14:
                return new
            y = new
        raise ArithmeticError("No fixed point at the requested tolerance")

    h = 1 / (1 + (c / 0.18) ** 8) - 1 / (1 + (1 / 0.18) ** 8)
    b = solve(2, 1 + 0.26 * h, 0.7 + 0.2 * xi)
    effect = (1 - b) * (1 + (0.6 + 0.15 * np.cos(x[:, None])) * xi - 0.2 * xi**2)
    peaks = [solve(1, rho * 2 / (1 + c * c), rho * 2 * c / (1 + c)).max() for rho in (0.01, 0.35)]
    return [100 * (effect.mean() / 0.3 - 1)] + peaks


if __name__ == "__main__":
    print("Regimen  grid  effect change (%)  injury rho=.01  injury rho=.35")
    for tag in ("S", "F"):
        for n in (512, 1024):
            result = calculate(tag, n)
            print(tag, n, *[f"{v:.8f}" for v in result], flush=True)
            if not np.all(np.isfinite(result)):
                raise ArithmeticError("Non-finite diagnostic")
