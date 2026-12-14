"""Small tests of the input, normalization and comparison conventions."""

import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from check_comparisons import inside, interval
from check_independent import check_enclosures, deviation, evaluate
from inputs import DATA, prepare, verify_inputs


class NumericalTests(unittest.TestCase):
    def test_hash_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            prepare(folder)
            file = folder / "trial.csv"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ArithmeticError, "trial.csv"):
                verify_inputs(folder)

    def test_products_have_the_same_history_distribution(self):
        x = 2 * np.pi * np.arange(128) / 128
        broad, narrow = (deviation(j, x, {}) for j in ("1", "3"))
        np.testing.assert_allclose(narrow, broad[(3 * np.arange(128)) % 128], atol=5e-15)
        self.assertAlmostEqual(np.mean(broad**2), 0.81 * (41 / 64) ** 2)

    def test_signed_fourier_coefficients(self):
        for tag, file, ks, m in (
            ("S", "three.csv", [1, 2, 4], 20),
            ("F", "trial.csv", range(1, 23), 40),
        ):
            pairs = np.loadtxt(DATA / file, delimiter=",", dtype=np.int64)
            x = 2 * np.pi * np.arange(128) / 128
            field = deviation(tag, x, {tag: pairs})
            coeff = np.fft.fft2(field, norm="forward")
            expected = 1e-10 * (pairs[:, 0] + 1j * pairs[:, 1])
            np.testing.assert_allclose(coeff[1 : m + 1, ks].ravel(), expected, atol=1e-15, rtol=0)
            for axis in (0, 1):
                np.testing.assert_allclose(field.mean(axis=axis), 0, atol=1e-14)

    def test_uniform_solution(self):
        result = evaluate("S", 64, {"S": np.zeros((60, 2), dtype=np.int64)})
        self.assertAlmostEqual(result["J"], 0.3)
        self.assertAlmostEqual(result["T_0.01"], 1)
        self.assertAlmostEqual(result["T_0.35"], 1)

    def test_outward_rounding_and_interval_failures(self):
        pair = (Fraction(-17, 3000), Fraction(1, 9000))
        self.assertEqual(interval(pair), "[-0.006,0.001]")
        with self.assertRaises(ArithmeticError):
            inside(pair, "[-0.005,0.001]", "rounding")
        with self.assertRaises(ArithmeticError):
            check_enclosures("1", {"J": 0.3, "T_0.35": 1.049215})


if __name__ == "__main__":
    unittest.main()
