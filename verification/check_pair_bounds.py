if not __debug__:
    raise RuntimeError("Run without -O so all rational checks are active.")
from fractions import Fraction as Q

D = lambda x: Q(str(x))


def sqrt_low(z):
    from math import isqrt

    return Q(isqrt(z.numerator * 10**26 // z.denominator), 10**13)


def B(j):
    r = sqrt_low(Q(64 + 4 * j * j))
    return 8 / sqrt_low(r * (8 + r) / 2)


def out(t, b):
    assert t < D(b), (float(t), b)


for j, b in [(5, 0.694), (7, 0.574), (11, 0.418), (21, 0.243), (22, 0.234)]:
    out(B(j), b)
print("Amplitude bounds", [(i, float(B(i))) for i in [5, 7, 11, 21, 22]])
out(B(7) * Q(5, 4), 0.75)
out(D(1.415) * B(11) + (2 - D(1.415)) * B(22), 0.75)
out(D(1.155) * B(7) + (D(1.415) - D(1.155)) * B(21), 0.75)
out(D(0.694) / (1 - (D(3.142) * 10 / 240) ** 2 / 2) + D(5.657) / 120, 0.75)
v = D(0.25)
K = D(0.18) ** 8 * (v ** (-8) - 1 + 8 * (v - 1)) / (1 - v) ** 2
out(-D(0.050925) + D(0.26) * (D(1.33144) * K + D(0.000009)), -0.00648)


def h3(q):
    return -45 * q * q + 126 * q - 21


for i, (l, r, y) in enumerate([(".17797", ".17799", ".1450"), ("2.6220", "2.6221", ".2030")]):
    l, r, y = map(Q, (l, r, y))
    assert h3(l) * h3(r) < 0 and (y / Q(".18")) ** 8 < l
    C = 8 * r * max(abs(9 * l - 7), abs(9 * r - 7)) / (y * y * (1 + l) ** 3)
    print("Curvature check", i, float(C))
    out(C, 225)
assert (Q(".17") / Q(".18")) ** 8 < Q(7, 9)
out(
    D(0.4)
    + D(0.26) * D(1.514) * D(0.881) * 225
    + 2 * (D(1.514) * D(0.26) * 12 + D(1.11)) * (D(0.2) + D(0.881) * D(0.26) * 12) / D(0.99987),
    114,
)
assert D(0.24) * (D(0.8) ** 3 - D(0.66) ** 3) / (54 * D(3.142)) > D(0.000317)
assert D(0.74) ** 3 / (54 * D(3.142)) > D(0.002)
cc = D(0.26) * (D(0.7) * D(0.3324) + D(0.000009)) - D(0.06)
assert cc == D(0.00049914)
out(cc**2 / (4 * D(0.0078) * D(0.3324)) - (D(0.13) - D(0.0078) * D(0.2)) * D(0.000317), -0.000016)
out((cc - D(0.13) * D(0.2424)) * D(0.002), -0.00006)
out((D(6.284) / (1 - (D(6.284) / 10000) ** 2 / 2)) ** 2, 40)
mu = D(0.00004686)
out(57 * 80 / mu, 10000**2)
print("All rational checks passed")
# Verify the displayed, rounded constants as well as the sharper values above.
assert D("1.155") ** 2 > Q(4, 3) and D("1.415") ** 2 > 2
assert D("5.657") ** 2 > 32
assert D("1.155") * D(".574") + D(".260") * D(".243") < Q(3, 4)
assert D("1.415") * D(".418") + D(".585") * D(".234") < Q(3, 4)
for c in [D("0.1"), D("1.9")]:
    q = (c / D("0.18")) ** 8
    assert abs(8 * q * (9 * q - 7) / (c * c * (1 + q) ** 3)) < 225
assert (D(".75") - D("5.657") / 10000) * (1 - (D(6.284) / 10000) ** 2 / 2) > D(".74")
assert D(".66") ** 2 / 2 > Q(1, 5)
assert sum(9999 - k for k in range(1, 5)) + sum(119 - k for k in (5, 6)) + 4 == 40217
print("Rounded constants, amplitude floor and pair count passed.")
