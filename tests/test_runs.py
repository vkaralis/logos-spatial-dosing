"""Exercise failed reruns and incomplete outputs without running the solvers."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))
from inputs import load_reference
from outputs import check_csv, verify_outputs

import reproduce


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_bad_reference_digest(self):
        target = self.folder / "targets.json"
        target.write_bytes((ROOT / "reference/targets.json").read_bytes() + b" ")
        with self.assertRaisesRegex(ArithmeticError, "targets.json"):
            load_reference(target)

    def test_failed_preflight_clears_previous_success(self):
        folder = self.folder / "full"
        folder.mkdir()
        for name in ("run.json", "report.md", "notes.txt"):
            (folder / name).write_text("previous")
        result = subprocess.run(
            [sys.executable, ROOT / "reproduce.py", "--output", self.folder],
            check=False,
            env=dict(os.environ, CXX=str(self.folder / "absent-compiler")),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CXX", result.stderr)
        self.assertFalse((folder / "run.json").exists())
        self.assertFalse((folder / "report.md").exists())
        self.assertEqual((folder / "notes.txt").read_text(), "previous")

    def test_old_output_cannot_complete_a_rerun(self):
        for suffix, count in (("", 880), ("_three", 60)):
            (self.folder / f"search{suffix}.txt").write_text("previous")
            (self.folder / f"proposal{suffix}.csv").write_text("0,0\n" * count)
        self.assertEqual(len(verify_outputs(self.folder, "search")), 4)
        with (
            patch.object(reproduce, "execute", return_value=0),
            self.assertRaises(FileNotFoundError),
        ):
            reproduce.run("search", self.folder)
        self.assertFalse((self.folder / "run.json").exists())
        self.assertEqual((self.folder / "search.txt").read_text(), "previous")

    def test_incomplete_table(self):
        path = self.folder / "outcomes.csv"
        for contents in ("label,value\nA,1\n", "label,value\nA,1\nB\n"):
            path.write_text(contents)
            with self.assertRaisesRegex(ValueError, "outcomes.csv"):
                check_csv(path, 2)

    def test_non_integer_proposal(self):
        path = self.folder / "proposal.csv"
        path.write_text("1,2.1\n")
        with self.assertRaises(ValueError):
            check_csv(path, 1, proposal=True)


if __name__ == "__main__":
    unittest.main()
