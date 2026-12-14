"""Recompute four gain intervals for the fixed 22-frequency regimen."""

import json
import os
import shutil
import subprocess
import sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from inputs import REFERENCE, prepare, require, write_csv
from verify_outcomes import HERE, display, rounded
from verify_peaks import SHA


def run():
    rows = REFERENCE["fixed_crossing"]
    require(len(rows) == 4, "Expected four comparisons in the fixed crossing table")
    strengths = [int(Decimal(row[0]) * 10**6) for row in rows]
    require(strengths == [197200, 197700, 260000, 500000], "the fixed crossing table strengths")

    with TemporaryDirectory(prefix="logos-crossing-") as work:
        d = Path(work)
        prepare(d)
        require(
            sha256((d / "trial.csv").read_bytes()).hexdigest() == SHA["trial"],
            "Fourier coefficients for u_F",
        )
        for filename in ("check_grid.py", "kernel.cpp"):
            shutil.copyfile(HERE / filename, d / filename)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
        for key in ("LOGOS_EXPORT", "LOGOS_READ", "PYTHONOPTIMIZE"):
            env.pop(key, None)
        # Reconstruct each trial independently. The grid routine checks the
        # continuous error enclosure and returns outward bounds in units of 1e-9.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import check_grid as cg
import json, sys
with open('gain.json', 'w') as stream:
    json.dump([cg.sample('new', 2, int(L), 2048)[0] for L in sys.argv[1:]], stream)
""",
                *map(str, strengths),
            ],
            check=True,
            cwd=d,
            env=env,
        )
        bounds = json.loads((d / "gain.json").read_text())

    require(len(bounds) == len(rows), "Missing gain interval")
    calculated = []
    for i, ((strength, printed_gain, printed_pct), pair) in enumerate(
        zip(rows, bounds, strict=True)
    ):
        gain = display(rounded([Decimal(x) / 1000 for x in pair], 0))
        pct = display(rounded([Decimal(x) / 3000000 for x in pair], 3 if i < 2 else 2))
        require(
            (gain, pct) == (printed_gain, printed_pct), "the fixed crossing table at L=" + strength
        )
        calculated.append([strength, gain, pct])
        print(f"L={strength}  10^6 G={gain}  change (%)={pct}")
    require(bounds[0][1] < 0 < bounds[1][0], "Strict signs at the two endpoints")
    write_csv("fixed_crossing", ["L", "gain_millionths", "change_pct"], calculated)
    print("PASS. All four rows of the fixed crossing table agree. The signs bracket lambda_F only.")
    print("The full-class lower bound uses a separate tangent estimate. See check_bounds.py.")


if __name__ == "__main__":
    run()
