"""Check lower bounds on recovery and the rounded injury residual bounds."""

from fractions import Fraction as Q
from math import ceil, floor, isqrt

from inputs import REFERENCE, require

a = Q("0.18") ** 8
peak = Q("1.24314")
require(3 / (35 * Q("0.06895")) < peak, "pointwise estimate")


def k(y):
    # Algebraic expression for the tangent remainder, including its continuous value at 1.
    poly = sum((i + 1 - (7 - i) * a) * y**i for i in range(8))
    return a * poly / ((1 + a) ** 2 * (a + y**8))


left = Q("0.1")
kl = k(left)
for i in range(1000, 19000):
    right = Q(i + 1, 10000)
    kr = k(right)
    lo, hi = sorted((kl, kr))
    if i == 1182:
        require(hi < peak, "maximum cell")
        hi = peak
    gap = Q("1.244") - hi
    require(
        all((Q("1.096") + (t - 1) * v) ** 2 <= gap for t in (left, right) for v in (lo, hi)),
        "first bound",
    )
    require(
        all((t - 1 + Q("0.882")) ** 2 <= Q("1.65") ** 2 * gap for t in (left, right)),
        "second bound",
    )
    left, kl = right, kr
print("Pointwise estimate passed on 18000 cells using 1.24314 on the maximum cell.")


# Spatial integral. Round square roots outwards on a grid of width 10^-14.
def root_lo(x):
    require(x >= 0, "nonnegative radicand")
    return Q(isqrt(floor(x * 10**28)), 10**14)


def W(x):
    return a / (a + x**8)


M, A, C = Q("0.96"), Q("0.306"), Q("0.0245")
eps = 8 * W(1) * (1 - W(1))
total = 0
for i in range(1000, 10000):
    y, z = Q(i, 10000), Q(i + 1, 10000)
    phi_hi = Q("0.0106") * (1 - y) ** 2 * (root_lo(1 - y) + Q(1, 10**14))
    B = M * (1 - z) ** 2 - W(y) + W(1) - eps * (z - 1) - 80 * z * phi_hi
    V = B + A * (1 - z) + C
    require(V >= 0 and (not 1800 <= i < 5000 or B >= 0), "Spatial mesh bounds")
    if i >= 1800:
        total += root_lo(V * Q("0.0265") * (1 - z) * root_lo(1 - z))
Khalf = a * (2**8 - 1 - 4) * 4
require(Khalf + Q("0.848") < M and C > A**2 / (4 * (M - Khalf)), "Spatial upper range")
integral_lower = 2 * total * 7 / (10000 * 22)
require(integral_lower > Q("0.02476") > C, "Spatial integral")
print("Spatial estimate passed on 9000 cells. Integral lower bound exceeds 0.02476.")

# Maximize the concave quadratic in r in the tangent bound, then check
# both outward roundings and the strict margin for the full class.
L = Q("0.0842")
AD, PD = Q("1.2"), 3
CD = (
    Q(".2") * AD
    + Q(".04") * Q(".882") * PD
    + L * (Q("1.096") * (Q(".2") * PD + Q(".7") * AD) - Q(".22"))
)
require(CD > 0, "concave quadratic")
offset = -Q(".06") + L * (Q(".7") * Q("1.244") + Q(".000009"))
penalty = Q(".7") * L - (Q(".066") + Q(".97") * L) ** 2 / (4 * CD)
gap = Q("1.244") - M
require(offset - penalty * gap < -Q("0.000052"), "Pointwise estimate strict sign")
upper, lower = map(Q, REFERENCE["tangent_coefficients"])
require(upper >= offset and 0 < lower <= penalty, "outward rounding")
require(upper - lower * gap < -Q("0.00005"), "strict sign with rounded constants")
print("Tangent bound at D=2 and L=0.0842 gives G/E < -0.000052.")
print("The rounded coefficients give G/E <=", upper - lower * gap, "< -0.00005.")

rows = REFERENCE["injury_residuals"]
require(len(rows) == 4, "injury rows")
bounds = []
for row in rows:
    which, r, nx, ny, m, k, z, pg, displayed, interpolation = row
    mx, my = (20, 4) if which == "S" else (40, 22)
    dx, dy = m + 3 * mx, k + 3 * my
    factor = 5 * (Q(dx * dx, nx * nx) + Q(dy * dy, ny * ny))
    require(factor < 1, "interpolation factor")
    err = Q(pg + 1) / ((1 - factor) * Q("2.2") * r)
    require(ceil(err) == displayed, "rounded state error")
    print(f"u_{which} r={r} degrees=({dx},{dy}) error={float(err):.6f} upper={displayed}")
    bounds.append(displayed)
require(bounds == REFERENCE["state_error_bounds"], "main residual bounds")
print("All four injury residual bounds match the reference.")
