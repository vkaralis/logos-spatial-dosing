"""Recompute fixed-schedule comparisons, covariance, and the two-profile scenarios."""

import importlib.util
import os
import shutil
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

from inputs import REFERENCE, prepare, require, write_csv

TAGS = {"1": "p1", "2": "p2", "3": "p3", "S": "sparse", "F": "new", "even": "first"}


def inside(pair, printed, label):
    lo, hi = map(Q, printed.strip("[]").split(","))
    require(lo <= pair[0] <= pair[1] <= hi, f"{label} outside {printed}: {tuple(map(float, pair))}")


def interval(pair, places=3):
    """Round rational endpoints outwards, including negative values."""
    scale = 10**places

    def fixed(value):
        return f"{'-' if value < 0 else ''}{abs(value) // scale}.{abs(value) % scale:0{places}d}"

    return f"[{fixed(floor(pair[0] * scale))},{fixed(ceil(pair[1] * scale))}]"


def covariance(sample):
    """Apply the energy bound to the computed constant coefficient."""
    rows = []
    means = []
    effects = []
    for j, tag in enumerate(("1", "3")):
        field = sample(tag, 2, 500000)
        error = 19 * (field["rms"] + Q(12, 10**9)) / Q("0.99987")
        a = (field["mean_a"] - error, field["mean_a"] + error)
        product = tuple(v * (1 - Q(".2") * Q(".81") * Q(41, 64) ** 2) for v in a)
        effect = tuple(v + Q(".3") for v in field["gain"])
        cov = (effect[0] - product[1], effect[1] - product[0])
        means.append(product)
        effects.append(effect)
        for i, (name, pair) in enumerate(
            zip(("mean_a", "product", "covariance", "J"), (a, product, cov, effect), strict=True)
        ):
            inside(pair, REFERENCE["product_metrics"][i][j], f"Covariance {tag} {name}")
            rows.append([tag, name, interval(pair, 9)])

    def difference(bounds):
        return bounds[1][0] - bounds[0][1], bounds[1][1] - bounds[0][0]

    dp, dj = difference(means), difference(effects)
    require(min(*dp, *dj) > 0, "Covariance positive differences")
    change = (dj[0] - dp[1], dj[1] - dp[0])
    share = (100 * (1 - dp[1] / dj[0]), 100 * (1 - dp[0] / dj[1]))
    for name, pair, target in (
        ("product", dp, "[0.00241357,0.00241444]"),
        ("J", dj, "[0.012498696,0.012500103]"),
        ("covariance", change, "[0.01008426,0.01008653]"),
        ("covariance_share_pct", share, "[80.68,80.70]"),
    ):
        inside(pair, target, "Covariance change in " + name)
        rows.append(["3 minus 1", name, interval(pair, 9)])
    write_csv("covariance", ["regimen", "quantity", "interval"], rows)
    print("Covariance share (%)", interval(share, 4), flush=True)


def orders():
    """Evaluate the analytical exponents when both scales equal eta."""
    rows = []
    for m in (1, 2, 3):
        shift = Q(m, 2 * (m + 1))
        rows.append([m, str(shift), str(-Q(1, 2)), str(-2 * shift)])
    write_csv(
        "analytical_orders",
        ["dimension", "threshold_exponent", "spatial_cap_exponent", "temporal_cap_exponent"],
        rows,
    )


def checks(grid):
    orders()

    @lru_cache(None)
    def sample(tag, D, strength, chi=180, power=8):
        n = 1024 if tag in ("1", "2", "3") else 2048
        data = {}
        grid.sample(TAGS[tag], D, strength, n, chi, power, details=data)
        if tag == "even":
            require(
                data["cmax"] <= Q(".8871") and data["umax"] <= Q("7.983"), "Even-schedule bounds"
            )
        return data

    def pct(*args):
        return tuple(v / Q(".003") for v in sample(*args)["gain"])

    def compare(key, index, results):
        for pair, target in zip(results, REFERENCE[key][index], strict=True):
            inside(pair, target, f"{key} row {index + 1}")
        return [interval(pair) for pair in results]

    covariance(sample)
    strength_rows = []
    for i, L in enumerate(("0", "0.5", "1", "2", "5", "15")):
        results = [pct(j, 2, int(Q(L) * 10**6)) for j in ("1", "3")]
        strength_rows.append([L, *compare("recovery_strength", i, results)])
    write_csv("recovery_strength", ["L", "u_1_pct", "u_3_pct"], strength_rows)
    law_rows = []
    for i, (chi, power) in enumerate(((162, 8), (180, 8), (198, 8), (350, 8), (180, 4), (350, 4))):
        results = [pct(j, 2, 500000, chi, power) for j in ("1", "3")]
        law_rows.append([chi / 1000, power, *compare("recovery_law", i, results)])
    write_csv("recovery_law", ["chi", "n", "u_1_pct", "u_3_pct"], law_rows)

    # Compare two profiles, add the D=0 point and verify robustness at the endpoints.
    inside(pct("1", 0, 670000), REFERENCE["profile_D0"], "Additional profile at D=0")
    write_csv("profile", ["D", "u_1_pct"], [[d, interval(pct("1", d, 670000))] for d in (0, 1, 2)])
    profile_rows = []
    for i, (tag, strength) in enumerate((("1", 670000), ("3", 670000), ("F", 210000))):
        results = [pct(tag, d, strength) for d in (1, 2)]
        profile_rows.append([strength / 1e6, tag, *compare("profile_comparison", i, results)])
    for tag in ("1", "2", "3", "even", "S"):
        results = [pct(tag, d, 210000) for d in (1, 2)]
        for d, pair in enumerate(results, 1):
            require(pair[1] < Q("-.60"), f"Profile comparison u_{tag} D={d}")
            require(sample(tag, d, 212000)["gain"][1] < Q("-.0018"), f"Robustness u_{tag} D={d}")
        profile_rows.append([0.21, tag, *map(interval, results)])
    write_csv("profile_comparison", ["L", "regimen", "D1_pct", "D2_pct"], profile_rows)
    require(sample("F", 1, 212000)["gain"][1] < Q("-.00062"), "Robustness D=1")
    require(sample("F", 2, 208000)["gain"][0] > Q(".00076"), "Robustness D=2")
    inside(pct("even", 2, 260000), "[0.030,0.031]", "Even-schedule gain")
    crossings = []
    for tag, left, right, targets in (
        ("S", 248700, 248900, ("[-8989,-8441]", "[4687,5235]")),
        ("even", 257000, 258500, None),
        ("1", 627000, 628000, ("[-8224,-7436]", "[32753,33541]")),
        ("3", 371000, 372000, ("[-23408,-22792]", "[33164,33781]")),
    ):
        for index, value in enumerate((left, right)):
            gain = sample(tag, 2, value)["gain"]
            require(gain[1] < 0 if index == 0 else gain[0] > 0, f"crossing u_{tag} at {value}")
            if targets:
                inside(tuple(g * 10**9 for g in gain), targets[index], f"gain u_{tag}")
            crossings.append([tag, value / 1e6, interval(gain, 9)])
    write_csv("crossings", ["regimen", "L", "gain"], crossings)
    print(
        "PASS. Recovery laws and strengths, covariance, fixed crossings and profile comparisons agree."
    )


def run():
    # Build and load the original integer kernel in an isolated directory.
    here = Path(__file__).resolve().parent
    original = Path.cwd()
    with TemporaryDirectory(prefix="logos-comparisons-") as directory:
        work = Path(directory)
        prepare(work)
        for filename in ("check_grid.py", "kernel.cpp"):
            shutil.copyfile(here / filename, work / filename)
        spec = importlib.util.spec_from_file_location("grid", work / "check_grid.py")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            checks(module)
        finally:
            os.chdir(original)


if __name__ == "__main__":
    run()
