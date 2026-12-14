"""Check that the public release metadata, dependencies and runtime agree."""

import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


class ReleaseTests(unittest.TestCase):
    def test_software_attribution(self):
        (author,) = PROJECT["authors"]
        given, family = author["name"].rsplit(" ", 1)
        cff = (ROOT / "CITATION.cff").read_text()
        self.assertEqual(cff.count("  - family-names:"), 1)
        self.assertIn(f"  - family-names: {family}\n    given-names: {given}\n", cff)
        readme = (ROOT / "README.md").read_text()
        self.assertIn(f"| Code author | {author['name']} |", readme)
        self.assertIn("| Study contributor |", readme)

    def test_preview_has_no_embedded_properties(self):
        with Image.open(ROOT / "reference/histories.png") as preview:
            preview.load()
            self.assertEqual(preview.info, {})

    def test_version(self):
        version = PROJECT["version"]
        cli = subprocess.check_output(
            [sys.executable, ROOT / "reproduce.py", "--version"], text=True
        ).strip()
        self.assertEqual(cli, f"LOGOS v{version}")
        self.assertIn(f'\nversion: "{version}"', (ROOT / "CITATION.cff").read_text())
        self.assertIn(f"## [{version}] - ", (ROOT / "CHANGELOG.md").read_text())
        self.assertIn(f"v{version}", (ROOT / "README.md").read_text())

    def test_supported_interpreter(self):
        supported = (ROOT / ".python-version").read_text().strip()
        self.assertEqual(supported, f"{sys.version_info.major}.{sys.version_info.minor}")
        self.assertEqual(sys.implementation.name, "cpython")
        self.assertEqual(PROJECT["requires-python"], f"=={supported}.*")
        workflow = (ROOT / ".github/workflows/reproduce.yml").read_text()
        self.assertIn('python-version-file: ".python-version"', workflow)
        requirements = (ROOT / "requirements.txt").read_text().splitlines()
        for package in PROJECT["dependencies"]:
            self.assertIn(package, requirements)

    def test_license_and_topics(self):
        self.assertEqual(PROJECT["license"], "MIT")
        self.assertTrue((ROOT / "LICENSE").read_text().startswith("MIT License"))
        cff = (ROOT / "CITATION.cff").read_text()
        self.assertIn("license: MIT", cff)
        for keyword in PROJECT["keywords"]:
            self.assertIn(f"  - {keyword}\n", cff)
            self.assertIn(f"`{keyword}`", (ROOT / "README.md").read_text())


if __name__ == "__main__":
    unittest.main()
