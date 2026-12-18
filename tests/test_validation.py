"""Failure paths for the external result comparator. No observations required."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

checks = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/verify_archive.py"))


class ReplayTests(unittest.TestCase):
    def test_tolerance_and_nonfinite(self):
        check = checks["array_check"]
        check([.5+1e-11], [.5], "x", 1e-10, 0.)
        with self.assertRaises(AssertionError):
            check([.5+1e-6], [.5], "x", 1e-10, 0.)
        with self.assertRaises(ValueError):
            check([np.nan], [np.nan], "x", 1e-8, 0.)

    def test_csv_missing_value_and_label(self):
        with TemporaryDirectory() as folder:
            a, b = [Path(folder)/name for name in ("output", "reference")]
            ref = "cr,label,y\n1,Pixels,\n2,Pixels,0.1\n"
            b.write_text(ref)
            a.write_text(ref)
            self.assertEqual(checks["check_csv"](a, b, 1e-9, 0.)["y"], 0)
            for bad in (ref[:ref.index("2,")], ref.replace("Pixels", "Pixel"),
                        ref.replace(",0.1", ","), ref.replace(",0.1", ",0.2")):
                a.write_text(bad)
                with self.assertRaises((ValueError, AssertionError)):
                    checks["check_csv"](a, b, 1e-9, 0.)

    def test_npz_different_keys_or_shape(self):
        with TemporaryDirectory() as folder:
            a, b = [Path(folder)/name for name in ("output.npz", "ref.npz")]
            np.savez(b, cr=[1,2])
            for case in ({"x": [1,2]}, {"cr": [1]}):
                np.savez(a, **case)
                with self.assertRaises(ValueError):
                    checks["check_npz"](a, b, 1e-9, 0.)
