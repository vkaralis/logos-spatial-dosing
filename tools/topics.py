"""List project topics or add them to an explicitly named GitHub repository."""

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", metavar="OWNER/REPO", help="add topics via authenticated GitHub CLI"
    )
    args = parser.parse_args()
    topics = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["keywords"]
    print(", ".join(topics), flush=True)
    if args.apply:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9._-]+", args.apply):
            parser.error("Pass an explicit repository as OWNER/REPO")
        subprocess.run(
            ["gh", "repo", "edit", args.apply, "--add-topic", ",".join(topics)], check=True
        )


if __name__ == "__main__":
    main()
