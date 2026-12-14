"""Reproduce the LOGOS numerical experiments without TeX or network access."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
    raise SystemExit("LOGOS requires CPython 3.12.x. Create a fresh environment with python3.12.")


import tomllib

ROOT = Path(__file__).resolve().parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
VERIFY = ROOT / "verification"
sys.path.insert(0, str(VERIFY))

CHECKS = (
    ("check_independent", "Independent-grids"),
    ("check_fields", "Field-equations"),
    ("check_bounds", "Analytical-bounds"),
    ("check_single", "Single-frequency"),
    ("check_fixed_crossing", "Fixed-crossing"),
    ("verify_outcomes", "Outcomes"),
    ("check_pair_bounds", "Pair-bounds"),
    ("check_spatial_injury", "Spatial-injury"),
    ("check_sensitivity", "Sensitivity"),
    ("check_peak_rounding", "Peak-rounding"),
    ("check_comparisons", "Comparisons"),
)


def environment(mode):
    from inputs import DIGESTS, TARGETS_SHA256, verify_inputs

    verify_inputs()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    for key in ("PYTHONOPTIMIZE", "LOGOS_EXPORT", "LOGOS_READ", "LOGOS_FIELDS", "LOGOS_TABLES"):
        env.pop(key, None)
    info = {
        "version": VERSION,
        "mode": mode,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "inputs_sha256": {**DIGESTS, "targets.json": TARGETS_SHA256},
    }
    try:
        for lib in ("numpy", "scipy", "matplotlib"):
            info[lib] = version(lib)
    except PackageNotFoundError as e:
        raise SystemExit(f"Missing {e.name}. Run python -m pip install -r requirements.txt") from e
    if mode == "full":
        compiler = env.get("CXX") or "g++"
        if not shutil.which(compiler):
            raise SystemExit(
                "Install g++ with C++17 and __int128 support, set CXX, or run --quick."
            )
        env["CXX"] = str(Path(shutil.which(compiler)).absolute())
        info["compiler"] = subprocess.check_output(
            [env["CXX"], "--version"], text=True
        ).splitlines()[0]
    return env, info


def execute(command, label, directory, env):
    print(f"Running {label} ...", flush=True)
    start = time.monotonic()
    log = directory / "logs" / f"{label}-results.txt"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-B", *command],
            env=env,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        raise SystemExit(f"{label} failed. See {log}")
    elapsed = round(time.monotonic() - start, 2)
    print(f"  OK ({elapsed:g} s)", flush=True)
    return elapsed


def summarize(directory, mode, info):
    with (directory / "tables/independent_grids.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = [
        f"# LOGOS v{VERSION} · {mode} run",
        "",
        "## Independent simulations",
        "",
        "The values below are grid estimates. The peak is the maximum over grid nodes.",
        "",
        "| Regimen | Quantity | 256 × 256 | 512 × 512 | Absolute difference |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| u_{row['regimen']} | {row['quantity']} | {float(row['n256']):.12f} | "
            f"{float(row['n512']):.12f} | {float(row['abs_difference']):.4g} |"
        )
    if mode == "quick":
        lines += [
            "",
            "This run skips the continuous bounds. Use `python reproduce.py` for all checks.",
        ]
    else:
        lines += [
            "",
            "## Regimen outcomes · Outward-rounded bounds",
            "",
            "| Outcome | Uniform | u_S | u_F |",
            "| --- | ---: | ---: | ---: |",
        ]
        with (directory / "tables/outcomes.csv").open(encoding="utf-8") as f:
            for row in list(csv.reader(f))[1:]:
                lines.append("| " + " | ".join(row) + " |")
    if mode == "full":
        lines += [
            "",
            (
                "The crossing interval (0.1972, 0.1977) concerns the fixed regimen u_F. "
                "For the full class at D = 2 the bounds are (0.0842, 0.1977)."
            ),
        ]
    lines += ["", "## Data", ""]
    for path in sorted((directory / "tables").glob("*.csv")):
        lines.append(f"- [{path.stem}](tables/{path.name})")
    lines += ["", "## Fields", ""]
    for path in sorted((directory / "fields").glob("*.npz")):
        lines.append(f"- [{path.stem}](fields/{path.name})")
    lines += ["", "## Figures", ""]
    descriptions = {
        "histories": "Concentration and tissue injury at D = 2, L = 0.5 and ρ = 0.35.",
        "thresholds": "Full-class bound and individual crossings at D = 2.",
        "regimen": "Dose rate and concentration for the fixed 22-frequency regimen.",
        "profiles": "Profile effects and lower bound on the value of profile information at L = 0.67.",
    }
    for stem in descriptions:
        if mode == "quick" and stem not in ("histories", "regimen"):
            continue
        path = directory / "figures" / f"{stem}.png"
        lines += [
            descriptions[path.stem] + f" [PDF](figures/{path.stem}.pdf)",
            "",
            f"![{path.stem}](figures/{path.name})",
            "",
        ]
    lines += ["## Passed checks", ""]
    for name in info["steps_seconds"]:
        lines.append(f"- [{name}](logs/{name}-results.txt)")
    lines += ["", "[Run environment, timings and SHA-256 digests](run.json)", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(mode, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Invalidate the previous success markers even if a preflight check fails.
    for name in ("run.json", "report.md"):
        (directory / name).unlink(missing_ok=True)
    (directory / "logs").mkdir(exist_ok=True)
    env, info = environment(mode)
    from outputs import verify_outputs

    steps = info["steps_seconds"] = {}
    # Stage only new outputs. Never use old CSVs, fields or plots to finish a rerun.
    with TemporaryDirectory(dir=directory, prefix=".work-") as work:
        stage = Path(work)
        if mode == "search":
            steps["Search"] = execute(
                [ROOT / "search/run_search.py", "--output", stage], "Search", directory, env
            )
        else:
            for name in ("tables", "fields", "figures"):
                (stage / name).mkdir()
            env.update(LOGOS_TABLES=str(stage / "tables"), LOGOS_FIELDS=str(stage / "fields"))
            checks = CHECKS[:2] if mode == "quick" else CHECKS
            for script, label in checks:
                steps[label] = execute([VERIFY / (script + ".py")], label, directory, env)
            steps["Figures"] = execute(
                [ROOT / "figures.py", stage, mode], "Figures", directory, env
            )
        info["outputs_sha256"] = verify_outputs(stage, mode)
        if mode != "search":
            summarize(stage, mode, info)
        info["completed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        (stage / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for name in info["outputs_sha256"]:
            destination = directory / name
            destination.parent.mkdir(exist_ok=True)
            (stage / name).replace(destination)
        if mode != "search":
            (stage / "report.md").replace(directory / "report.md")
        (stage / "run.json").replace(directory / "run.json")
    if mode == "search":
        for log in ("search.txt", "search_three.txt"):
            print((directory / log).read_text(encoding="utf-8").splitlines()[-1])
        print("These exploratory proposals do not change the fixed inputs.")
    else:
        print(
            f"PASS. Completed {len(checks)} numerical checks. Report in {directory / 'report.md'}"
        )
    print(f"Results in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"LOGOS v{VERSION}")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument(
        "--quick", action="store_true", help="two grids and two field plots, no compiler"
    )
    tasks.add_argument(
        "--search", action="store_true", help="only run the two optional candidate searches"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.cwd() / "results",
        help="parent of full, quick and search folders",
    )
    args = parser.parse_args()
    mode = "search" if args.search else "quick" if args.quick else "full"
    run(mode, args.output.resolve() / mode)


if __name__ == "__main__":
    main()
