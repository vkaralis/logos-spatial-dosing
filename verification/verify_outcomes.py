"""Recompute the outcome intervals from the signed Fourier coefficients.
Run with CPython 3.12, NumPy, SciPy and a C++17 compiler named g++.
Only temporary working copies are used during computation.
"""

import os
import re
import shutil
import subprocess
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory

from inputs import REFERENCE, prepare, require, write_csv

HERE = Path(__file__).resolve().parent


def rounded(interval, n):
    unit = D(1).scaleb(-n)
    return (
        interval[0].quantize(unit, rounding=ROUND_FLOOR),
        interval[1].quantize(unit, rounding=ROUND_CEILING),
    )


def display(pair):
    return "[" + ",".join(map(str, pair)) + "]"


def run():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for var in ["LOGOS_EXPORT", "LOGOS_READ", "PYTHONOPTIMIZE"]:
        env.pop(var, None)
    with TemporaryDirectory(prefix="outcomes-") as work:
        d = Path(work)
        for f in (
            "check_grid.py",
            "kernel.cpp",
            "propose.py",
            "verify_peaks.py",
            "diagnose_table.py",
        ):
            shutil.copyfile(HERE / f, d / f)

        def execute(*args):
            result = subprocess.run(
                [sys.executable, *args],
                cwd=d,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            print(result.stdout, end="", flush=True)
            return result.stdout

        prepare(d)
        # Reconstruct the active state and bound the continuous residual for each regimen.
        grid = execute(
            "-c", 'import check_grid as cg\nfor u in ("sparse","new"): cg.sample(u,2,260000,2048)'
        )
        # Reconstruct the four injury states from scratch and verify the integer bounds.
        execute("propose.py")
        (d / "proposals").rename(d / "coefficients")
        peaks = execute("verify_peaks.py")
        diag = execute("diagnose_table.py")
    G = {}
    T = {}
    for tag, lo, hi in re.findall(
        r"(sparse|new) 2 260000 .*?G \(1e-9\) \((-?\d+), (-?\d+)\)", grid
    ):
        G[tag] = [D(x).scaleb(-9) for x in (lo, hi)]
    for tag, r, lo, hi in re.findall(
        r"(three|trial) 100rho (\d+) grid [^\n]+\n[^\n]+\n[^\n]+\n1e6\*peak in (\d+) (\d+)", peaks
    ):
        T[tag, int(r)] = [D(x).scaleb(-6) for x in (lo, hi)]
    require(len(G) == 2 and len(T) == 4, "unrecognized log format")
    rows = []

    def add(name, pairs, n):
        rows.append((name, *[display(rounded(p, n)) for p in pairs]))

    add("J", [[x + D(".3") for x in G[u]] for u in ("sparse", "new")], 4)
    add("Increase in J (%)", [[x / D(".003") for x in G[u]] for u in ("sparse", "new")], 2)
    for r in (1, 35):
        q = [T[u, r] for u in ("three", "trial")]
        add("Peak at rho = " + str(D(r) / 100), q, 4)
        add("Peak reduction (%)", [[100 * (1 - x) for x in reversed(t)] for t in q], 2)
    target = [entry for pair in REFERENCE["outcomes"] for entry in pair]
    print("\nOutcome | u_S | u_F")
    for row in rows:
        print(" | ".join(row))
    require(target == [v for row in rows for v in row[1:]], "Outcome table differs")
    diagnostics = {}
    for row in diag.splitlines()[1:]:
        tag, grid_size, gain, t1, t35 = row.split()
        diagnostics[tag, int(grid_size)] = [D(x) for x in (gain, t1, t35)]
        up = "sparse" if tag == "S" else "new"
        tp = "three" if tag == "S" else "trial"
        require(G[up][0] <= D(gain) * D(".003") <= G[up][1], "diagnostic gain")
        for r, v in [(1, t1), (35, t35)]:
            require(T[tp, r][0] <= D(v) <= T[tp, r][1], "diagnostic peak")
    require(
        set(diagnostics) == {(t, n) for t in ("S", "F") for n in (512, 1024)}, "diagnostic rows"
    )
    for tag in ("S", "F"):
        for j in (1, 2):
            require(
                abs(diagnostics[tag, 512][j] - diagnostics[tag, 1024][j]) < D("0.000002"),
                "injury grid difference",
            )
    write_csv(
        "diagnostic_grids",
        ["regimen", "grid", "change_pct", "T_0.01", "T_0.35"],
        [[t, n, *measurements] for (t, n), measurements in diagnostics.items()],
    )
    write_csv(
        "outcomes",
        ["outcome", "uniform", "u_S", "u_F"],
        [
            (row[0], uniform, *row[1:])
            for row, uniform in zip(rows, [0.3, 0, 1, 0, 1, 0], strict=True)
        ],
    )
    print(
        "PASS. All 12 intervals agree with the reference outcomes. Both diagnostic grids agree with the enclosures."
    )


if __name__ == "__main__":
    run()
