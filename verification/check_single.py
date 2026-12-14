"""Scalar bounds for regimens with a single temporal frequency."""

import itertools
from fractions import Fraction as Q
from math import ceil, factorial, floor

from inputs import require

N = 4096
SCALE = 10**10
AMPLITUDE_SCALE = 20000


def cos_taylor(x, order):
    return sum((-1) ** i * x ** (2 * i) / factorial(2 * i) for i in range(order // 2 + 1))


def gate(z, amplitude, up):
    # W(1-A*z) on a fixed rational lattice. Perform all 8th powers in Python integers.
    den = AMPLITUDE_SCALE * SCALE
    numerator = (18 * den // 100) ** 8
    value = 0
    product = 0
    for cosine in z:
        divisor = numerator + (den - amplitude * cosine) ** 8
        w = (SCALE * numerator + (divisor - 1 if up else 0)) // divisor
        value += w
        product += w * cosine
    return Q(value, N * SCALE), Q(product, N * SCALE**2)


def cells():
    lo = [max(0, floor(SCALE * cos_taylor(Q("1.57080") * (j + 1) / N, 10))) for j in range(N)]
    hi = [min(SCALE, ceil(SCALE * cos_taylor(Q("1.57079") * j / N, 8))) for j in range(N)]
    a = Q(".18") ** 8
    w1 = a / (1 + a)
    epsilon = 8 * w1 * (1 - w1)
    z = Q(".3")
    small = a * (z**-8 - 1 + 8 * (z - 1)) / (1 - z) ** 2
    require(
        small < Q(".035") and (Q(".29") + Q(".7") * small) ** 2 < (Q(".3324") - small) / 2,
        "small-amplitude bound",
    )
    mesh = [*range(14000, 17980, 20), *range(17980, 18001)]
    require(len(mesh) == 220, "amplitude mesh")
    largest = 0
    slack = 1
    for left, right in itertools.pairwise(mesh):
        l, h = Q(left, AMPLITUDE_SCALE), Q(right, AMPLITUDE_SCALE)
        _, low = gate(lo, left, False)
        high_w, high = gate(hi, right, True)
        require(low > w1, "positive lower numerator")
        upper = high_w / l**2
        largest = max(largest, upper)
        if h <= Q(".8"):
            require(upper < Q(".09"), "B up to 0.8")
        for p in ((low - w1) / h - epsilon, high / l - epsilon):
            slack = min(slack, (Q(".3324") - upper) / 2 - (p - Q(".29")) ** 2)
    require(largest < Q(".33237") and slack > Q(".000015"), "B1 on 219 cells")
    print(
        f"219 x {N} cells. Largest upper bound {float(largest):.10f}, minimum slack {float(slack):.10f}."
    )


def kernel():
    # Bound exp(-s) by the odd and even Taylor sums. The kernel lower
    # estimate is decreasing as a function of exp(-s).
    previous = total = 0
    for time, level, weight in (
        (".5", ".22", ".60"),
        (".75", ".54", ".47"),
        ("1", ".72", ".36"),
        ("1.5", ".90", ".22"),
    ):
        s, eta, w = map(Q, (time, level, weight))
        low = sum((-s) ** i / factorial(i) for i in range(20))
        high = low + s**20 / factorial(20)
        require(w < low < high < 1 and 1 - 2 * high**2 / (1 - high**6) > eta, "kernel at " + time)
        total += (eta - previous) * w
        previous = eta
    require(3 * total / 4 == Q(".2901"), "kernel sum")
    require(Q(".5") * (Q(".3324") - Q(".328")) > Q(".0021"), "first penalty")
    require(Q(".03") * Q(".66") ** 2 * Q(".328") / 2 > Q(".0021"), "second penalty")
    require(Q(".14") * Q(".66") ** 2 * Q(".24") / (18 * Q("3.142")) > Q(".00025"), "transition")
    require(Q(".06") * Q(".328") * Q(".00025") > Q(".0021") ** 2, "third penalty")
    loss = -Q(".06") + Q(".26") * (Q(".7") * Q(".3324") + Q(".000009") - Q(".0021"))
    require(loss == Q(-2343, 50000000), "single-frequency bound")
    print(f"PASS. Heat kernel lower estimate 0.2901 and G/E upper bound {loss} at L=0.26.")


if __name__ == "__main__":
    cells()
    kernel()
