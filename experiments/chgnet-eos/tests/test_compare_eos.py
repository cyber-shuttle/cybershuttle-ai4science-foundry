"""Check the Birch-Murnaghan curvature conversion against a known EOS."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "compare_eos", Path(__file__).resolve().parents[1] / "scripts/compare_eos.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class BirchMurnaghanTest(unittest.TestCase):
    def test_recovers_synthetic_volume_and_stiffness(self):
        volume0 = 15.0
        expected_gpa = 110.0
        bulk_derivative = 4.5
        volumes = np.linspace(13.5, 16.5, 17)
        eta_squared = (volume0 / volumes) ** (2 / 3)
        strain = eta_squared - 1
        energy = -5 + 9 * volume0 * (expected_gpa / comparison.GPA) / 16 * (
            bulk_derivative * strain**3 + strain**2 * (6 - 4 * eta_squared)
        )

        minimum, stiffness, predict = comparison.fit_energy(volumes, energy, "birch-murnaghan")
        self.assertAlmostEqual(minimum, volume0, places=9)
        self.assertAlmostEqual(stiffness, expected_gpa, places=8)
        np.testing.assert_allclose(predict(volumes), energy, atol=1e-12, rtol=0)
