"""Optional heuristic for proposing the Fourier design. Never modifies trial.csv.
The approximate gradient uses warm-started forward and adjoint iterations.
Results may depend on the machine, software versions and stopping criteria.
A new proposal requires its own independent verification.
"""

import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import time

import numpy as np
from scipy import fft
from scipy.optimize import minimize

os.chdir(Path(__file__).resolve().parent)
name = "proposal"


def setup(nx, nt, N, M, L):
    global k, j, shape, R, beta, B, sz, active, p
    shape = nx + 1, nt
    j = np.arange(nx + 1)[:, None]
    k = np.arange(nt // 2 + 1)[None, :]
    B = 1 / (8 + 0.1 * j * j + 2j * k)
    R = 1 / (1 + 2 * j * j + 2j * k)
    beta = 0.6 + 0.15 * np.cos(np.pi * j / nx)
    sz = np.s_[1 : N + 1, 1 : M + 1]
    active = np.zeros(shape) + 0.3
    p = np.zeros(shape) + 1.0


def tr(x):
    return fft.rfft(fft.dct(x, type=1, axis=0), axis=1) / (2 * (shape[0] - 1) * shape[1])


def inv(x):
    return fft.dct(fft.irfft(x, axis=1), type=1, axis=0) * (shape[1])


def avg(x):
    return (0.5 * (x[0] + x[-1]).sum() + x[1:-1].sum()) / (shape[1] * (shape[0] - 1))


def evalx(X, pen=1, margin=0, steps=4, L=0.216, debug=False):
    global active, p
    z = np.zeros_like(R)
    z[sz] = X.view(np.complex128).reshape(N, M)
    u = inv(z) * 8
    xi = inv(z * B) * 8
    c = 1 + xi
    h = 1 / (1 + (c / 0.18) ** 8)
    hp = -8 * h * (1 - h) / c
    h -= 1 / (1 + (1 / 0.18) ** 8)
    f = 1 + xi * (beta - 0.2 * xi)
    for _ in range(steps):
        active = 0.3 + inv(tr(-0.2 * xi + L * h * (1 - active)) * R)
        p = inv(tr(f - L * h * p) * R.conj())
    gain = avg(f * active) - 0.3
    uu = np.sign(u) * np.maximum(0, (np.abs(u) - 8 + margin * 8)) / 8
    yy = np.sign(xi) * np.maximum(0, np.abs(xi) - 0.9 + margin * 0.9)
    val = -gain + pen * avg(uu**2 + yy**2)
    gradx = -(active * (beta - 0.4 * xi) + p * (-0.2 + L * hp * (1 - active))) + 2 * pen * yy
    grad = tr(gradx) * 8 * B.conj() + 2 * pen * tr(uu)
    if debug:
        print(
            "   ",
            round(L, 5),
            np.round([abs(u).max(), abs(xi).max(), avg(xi**2), gain, gain / 0.003], 8),
            flush=True,
        )
    return val, 4 * np.ascontiguousarray(grad[sz]).ravel().view(float)


N, M = 40, 22
setup(72, 144, N, M, 0.22)
v = np.loadtxt("first.txt")
q = np.zeros((N, M), complex)
q[1:20:2, :10] = (v[:10] - 1j * v[10:]) * 1e-6 / 4
X = np.ascontiguousarray(q / B[sz] / 8).ravel().view(float)
for nx, nt, pen, mar, steps, its, L in [
    (90, 120, 1, 0, 4, 360, 0.30),
    (96, 144, 6, 0, 4, 380, 0.21),
    (120, 192, 50, 0.0001, 4, 510, 0.21),
    (180, 256, 100, 0.0004, 3, 420, 0.21),
    (240, 360, 450, 0.0006, 3, 350, 0.21),
]:
    t = time.time()
    setup(nx, nt, N, M, L)
    res = minimize(
        evalx,
        X,
        args=(pen, mar, steps, L),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": its, "ftol": 1.0e-14, "maxcor": 14, "gtol": 1e-9},
    )
    X = res.x
    print(name, pen, res.nit, res.message, round(time.time() - t, 1), flush=True)
    setup(600, 1024, N, M, L)
    z = np.zeros_like(R)
    z[sz] = X.view(complex).reshape(N, M)
    fac = min(7.987 / np.max(np.abs(inv(z) * 8)), 0.89865 / np.max(np.abs(inv(z * B) * 8)))
    print(fac, flush=True)
    for l in [0.21255, 0.26, 0.50]:
        evalx(X * fac, steps=14, L=l, debug=True)

# Rescale on a denser grid, then round the positive-quadrant coefficients.
setup(1024, 2048, N, M, 0.21)
z = np.zeros_like(R)
z[sz] = X.view(complex).reshape(N, M) * 8
z /= 8 + 0.1 * j * j + 2j * k
fac = min(
    7.978 / np.max(np.abs(inv(z * (8 + 0.1 * j * j + 2j * k)))), 0.8975 / np.max(np.abs(inv(z)))
)
a = np.round(z[sz] * fac * 1e10).ravel()
pairs = np.column_stack([a.real, a.imag]).astype(np.int64)
np.savetxt("proposal.csv", pairs, fmt="%d", delimiter=",")
print(
    "Proposal identical to trial.csv:",
    np.array_equal(pairs, np.loadtxt("trial.csv", delimiter=",", dtype=np.int64)),
)
