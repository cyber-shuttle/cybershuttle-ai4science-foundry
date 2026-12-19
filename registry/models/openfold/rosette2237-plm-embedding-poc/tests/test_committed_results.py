"""Integration test: the committed results pass verify_results.py (internal consistency of results/)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from context import POC_DIR


class CommittedResults(unittest.TestCase):
    def test_verify_results_passes(self):
        with tempfile.TemporaryDirectory() as tmp:  # report goes to a temporary file: results/ stays untouched
            proc = subprocess.run([sys.executable, str(POC_DIR / "scripts" / "verify_results.py"),
                                   "--results", str(POC_DIR / "results"), "--report", str(Path(tmp) / "report.json")],
                                  cwd=POC_DIR, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stdout[-3000:] + proc.stderr[-3000:])
        self.assertIn("checks passed", proc.stdout)


if __name__ == "__main__":
    unittest.main()
