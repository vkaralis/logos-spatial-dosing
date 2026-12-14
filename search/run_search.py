"""Run the two candidate searches separately from verification."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verification"))
from inputs import prepare


def run(output):
    with TemporaryDirectory(prefix="logos-search-") as tmp:
        work = Path(tmp)
        prepare(work)
        output.mkdir(parents=True, exist_ok=True)
        for script, proposal in (
            ("search.py", "proposal.csv"),
            ("search_three.py", "proposal_three.csv"),
        ):
            shutil.copyfile(HERE / script, work / script)
            print("Running", script, flush=True)
            result = subprocess.run(
                [sys.executable, "-B", script],
                cwd=work,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            (output / (Path(script).stem + ".txt")).write_text(result.stdout, encoding="utf-8")
            shutil.copyfile(work / proposal, output / proposal)
            print(result.stdout.strip().splitlines()[-1], flush=True)
    print("Both exploratory searches completed.")
    print("Verification always uses the fixed coefficients in data/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "search")
    run(parser.parse_args().output)
