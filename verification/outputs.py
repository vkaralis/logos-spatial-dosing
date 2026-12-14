"""Check the deliverables of a single run before publishing its report."""

import csv
from hashlib import file_digest

# Counts exclude the header. Each file describes a fixed set of comparisons.
GRID_ROWS = {"independent_grids": 10, "field_residuals": 62}
FULL_ROWS = {
    **GRID_ROWS,
    "analytical_orders": 3,
    "covariance": 12,
    "crossings": 8,
    "diagnostic_grids": 4,
    "fixed_crossing": 4,
    "outcomes": 6,
    "profile": 3,
    "profile_comparison": 8,
    "recovery_law": 6,
    "recovery_strength": 6,
    "sensitivity_pct": 4,
}


def check_csv(path, expected, *, proposal=False):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        width = 2 if proposal else len(next(reader, []))
        rows = list(reader)
    if len(rows) != expected or not width or any(len(row) != width for row in rows):
        raise ValueError(f"Incomplete table {path.name}, expected {expected} rows")
    if proposal:
        for row in rows:
            for value in row:
                int(value)


def verify_outputs(folder, mode):
    """Return SHA-256 digests of the checked outputs, relative to the run folder."""
    outputs = []
    if mode == "search":
        for suffix, count in (("", 880), ("_three", 60)):
            path = folder / f"proposal{suffix}.csv"
            check_csv(path, count, proposal=True)
            outputs.extend([path, folder / f"search{suffix}.txt"])
    else:
        for name, count in (FULL_ROWS if mode == "full" else GRID_ROWS).items():
            path = folder / "tables" / f"{name}.csv"
            check_csv(path, count)
            outputs.append(path)
        # check_fields.py has already loaded these four archives and tested the equations.
        outputs.extend(folder / "fields" / f"u_{tag}.npz" for tag in ("1", "3", "S", "F"))
        figures = ["histories", "regimen"]
        if mode == "full":
            figures.extend(["thresholds", "profiles"])
        for name in figures:
            for suffix in ("png", "pdf"):
                outputs.append(folder / "figures" / f"{name}.{suffix}")

    digests = {}
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty output {path.name}")
        with path.open("rb") as stream:
            digests[path.relative_to(folder).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return digests
