"""Arm registry, N_eff, scoring order and the statistics in analyze.py."""
import tempfile
import unittest
from pathlib import Path

import context  # noqa: F401
import numpy as np

from analyze import boot_mean_ci, crossing, equivalent_depth
from figures import DEPTHS
from msa_stats import n_eff
from poc_common import ARMS_TSV, POC_DIR, arm_groups, load_arms, test_groups
from score import arm_dirs


class ArmRegistry(unittest.TestCase):
    def setUp(self):
        self.arms = load_arms()

    def test_tasks_and_inputs(self):
        tasks = sorted(a["task"] for a in self.arms.values() if a["task"] is not None)
        self.assertEqual(tasks, list(range(19)))
        for name, a in self.arms.items():
            if a["model"] == "msa":
                self.assertTrue(a["inputs"].startswith("msa_depth/"), name)
                self.assertEqual(a["targets"], "msa109", name)
            elif a["model"] == "soloseq":
                self.assertTrue(a["inputs"].startswith("emb/"), name)
                self.assertEqual(a["targets"], "msa109" if name.endswith("templates") else "all181", name)

    def test_groups_follow_targets(self):
        self.assertEqual(arm_groups(self.arms["msa_n4"]), ["msa109"])
        self.assertEqual(arm_groups(self.arms["soloseq_esm1b_templates"]), ["msa109"])
        self.assertEqual(arm_groups(self.arms["soloseq_zeros"]), ["msa109", "post72", "all181"])

    def test_run_arm_default_array_is_in_registry(self):
        header = (POC_DIR / "scripts" / "run_arm.sh").read_text()
        self.assertIn("#SBATCH --array=0-17", header)
        self.assertEqual(self.arms["soloseq_esm2_650m_mlp_adapter"]["task"], 18)
        self.assertTrue(ARMS_TSV.exists())

    def test_duplicate_arm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "arms.tsv"
            row = "0\tx\tmsa\tmsa109\tmsa_depth/n1\tr\n"
            p.write_text("task\tarm\tmodel\ttargets\tinputs\trole\n" + row + row)
            with self.assertRaises(ValueError):
                load_arms(p)

    def test_score_order_reference_first_then_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            for name in ("soloseq_zeros", "msa_n2", "not_an_arm", "msa_n1"):
                (runs / name).mkdir(parents=True)
            notes = []
            dirs = arm_dirs(self.arms, Path(tmp) / "recipe_runs", runs, log=notes.append)
            self.assertEqual(list(dirs), ["msa_full", "msa_full_templates", "msa_n1", "msa_n2", "soloseq_zeros"])
            self.assertTrue(any("not_an_arm" in n for n in notes))

    def test_test_groups(self):
        manifest = [{"tag": "b", "group": "msa109"}, {"tag": "a", "group": "post72"}, {"tag": "c", "group": "msa109"}]
        self.assertEqual(test_groups(manifest), {"msa109": ["b", "c"], "post72": ["a"], "all181": ["a", "b", "c"]})


class NEff(unittest.TestCase):
    def test_identical_rows_count_once(self):
        self.assertAlmostEqual(n_eff(["ACDEFGHIKL"] * 4, device="cpu"), 1.0, places=5)

    def test_unrelated_rows_count_fully(self):
        self.assertAlmostEqual(n_eff(["AAAAAAAAAA", "CCCCCCCCCC", "DDDDDDDDDD"], device="cpu"), 3.0, places=5)

    def test_identity_threshold_ignores_gaps(self):
        # 9/10 identical (>= 80%) -> one cluster; the gapped row is identical on its 5 aligned positions
        msa = ["ACDEFGHIKL", "ACDEFGHIKM", "ACDEF-----", "WWWWWWWWWW"]
        self.assertAlmostEqual(n_eff(msa, device="cpu"), 3 * (1 / 3) + 1.0, places=5)


class Statistics(unittest.TestCase):
    def test_crossing_interpolates_on_log2_depth(self):
        means = np.linspace(0.3, 0.9, len(DEPTHS))  # one step of 0.075 per doubling
        self.assertAlmostEqual(crossing(means, 0.3), 0.0)
        self.assertAlmostEqual(crossing(means, 0.3 + 0.075 * 2.5), 2.5)
        self.assertIsNone(crossing(means, 0.95))
        self.assertIsNone(crossing(means, 0.1))

    def test_equivalent_depth_on_synthetic_curve(self):
        rng = np.random.default_rng(0)
        curve = np.vstack([np.full(50, 0.3 + 0.075 * i) for i in range(len(DEPTHS))] + [np.full(50, 0.95)])
        curve += rng.normal(0, 0.01, curve.shape)
        values = np.full(50, 0.3 + 0.075 * 4)  # exactly the N = 16 point on average
        out = equivalent_depth(curve, values, np.random.default_rng(0), n_boot=200)
        self.assertEqual(out["relation"], "inside 1-256")
        self.assertAlmostEqual(out["equivalent_depth"], 16, delta=1.5)
        lo, hi = out["equivalent_depth_ci95"]
        self.assertLessEqual(lo, out["equivalent_depth"])
        self.assertGreaterEqual(hi, out["equivalent_depth"])

    def test_bootstrap_is_seeded(self):
        x = np.random.default_rng(3).random(40)
        a, b = boot_mean_ci(x, np.random.default_rng(0)), boot_mean_ci(x, np.random.default_rng(0))
        self.assertEqual(a, b)
        self.assertLess(a[0], x.mean())
        self.assertGreater(a[1], x.mean())


if __name__ == "__main__":
    unittest.main()
