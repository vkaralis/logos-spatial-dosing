"""Fixed Fourier inputs and independently stored comparison targets."""

import json
import shutil
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGETS_SHA256 = "9c99a384f481b62284be018c6fe0e9d19ce318c5b6a1f1501a4c986e57588961"
# Original digests for the coefficient arrays, including their LF line endings.
DIGESTS = {
    "first.txt": "87a39000c2081a67aa4150e8f27ca4cfcf629c7bac9bdac9e3d9bf46f7a050b6",
    "trial.csv": "1d2a673f8c1f1014e7ba9d726749cbc942d6d5b977efa8ef7e12605ecd19ee45",
    "three.csv": "8de052e3e08e43952fc8a5833ed109aedbf05143ab08b2ebced5cc59ac204a6f",
}


def require(test, label):
    if not test:
        raise ArithmeticError(label)


def load_reference(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == TARGETS_SHA256, "Checksum mismatch for targets.json")
    return json.loads(raw)


REFERENCE = load_reference(ROOT / "reference" / "targets.json")


def verify_inputs(folder=DATA):
    for filename, expected in DIGESTS.items():
        actual = sha256((folder / filename).read_bytes()).hexdigest()
        require(actual == expected, f"Input checksum mismatch for {filename}")


def prepare(folder):
    for filename in DIGESTS:
        shutil.copyfile(DATA / filename, folder / filename)
    verify_inputs(folder)
    print("All three input files match the reference SHA-256 digests.", flush=True)


def write_csv(name, header, rows):
    """Export when run through reproduce.py. Standalone checks only print."""
    import csv
    import os

    if destination := os.getenv("LOGOS_TABLES"):
        with (Path(destination) / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
