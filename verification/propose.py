"""Generate candidate injury polynomials. Optional. No output is a certificate."""

from pathlib import Path

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent


def make(tag, r):
    nx, nt = 512, 1024
    j = np.arange(nx + 1)[:, None]
    k = np.arange(nt // 2 + 1)[None, :]

    def inv(z):
        return fft.dct(fft.irfft(z, axis=1), type=1, axis=0) * nt

    def tr(z):
        return fft.rfft(fft.dct(z, type=1, axis=0), axis=1) / (2 * nx * nt)

    data = np.loadtxt(HERE / (tag + ".csv"), delimiter=",", dtype=int)
    indices = list(range(1, 23)) if tag == "trial" else [1, 2, 4]
    z = np.zeros((nx + 1, nt // 2 + 1), complex)
    for i, (a, b) in enumerate(data):
        z[1 + i // len(indices), indices[i % len(indices)]] = (a + 1j * b) * 1e-10
    c = 1 + inv(z)
    v, s = 2 * c / (1 + c), 2 / (1 + c * c)
    rho = r / 100
    a = 1
    R = rho / (rho * 1.25 + j * j + 2j * k)
    for _ in range(32):
        a = inv(tr(v + (1.25 - s) * a) * R)
    A = tr(a)
    out = []
    for m in range(151):
        for t in range(101):
            x = round(float(A[m, t].real) * 10**16)
            y = round(float(A[m, t].imag) * 10**16) if t else 0
            if x or y:
                out.append(f"{m},{t},{x},{y}\n")
    path = HERE / "proposals"
    path.mkdir(exist_ok=True)
    (path / f"{tag}_{r}.csv").write_text("".join(out))


if __name__ == "__main__":
    for tag in ["trial", "three"]:
        for r in [1, 35]:
            make(tag, r)
