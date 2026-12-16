"""Plumbing test for scripts/ensemble_inference.py and scripts/analyze_ensemble.py.

The model is replaced by a fake that returns arrays in the same layout as upstream
autoregressive_inference. Output is stamped synthetic=True and the analysis script
refuses it unless --allow-synthetic is given. This tests code paths only; it says
nothing about FourCastNet. Run: python tests/test_pipeline_mock.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ens_stats as es  # noqa: E402
import ensemble_inference as ei  # noqa: E402

H, W, T, C = 720, 1440, 6, 20  # real grid, short rollout, to keep the test fast


class Params(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def make_params(tmp):
    tm = np.zeros((1, C, 721, W), dtype=np.float32)
    path = os.path.join(tmp, "time_means.npy")
    np.save(path, tm)
    p = Params()
    p.time_means_path = path
    return p


def fake_setup(params):
    params["means"] = np.zeros((C, 1, 1))
    params["stds"] = np.full((C, 1, 1), 2.0)
    return None, None


def make_fake_infer(truth_seed=1):
    base = np.random.default_rng(truth_seed)
    truth = base.normal(size=(T, C, H, W)).astype(np.float32)
    w = es.lat_weights(H)

    def infer(params, ic, data, model):
        level = params["n_level"] if params["perturb"] else 0.0
        noise = np.random.normal(size=(T, C, H, W)).astype(np.float32)
        # error grows with lead time, scaled by the noise level so spread is non-zero
        growth = (np.arange(T)[:, None, None, None] + 1) * 0.05
        pred = truth * 0.9 + (0.3 + level * growth * 5) * noise
        rmse = np.stack([2.0 * es.weighted_rmse(pred[:, c], truth[:, c], w) for c in range(C)], axis=1)
        acc = np.stack([es.weighted_acc(pred[:, c], truth[:, c], w) for c in range(C)], axis=1)
        return (truth[None], pred[None], rmse[None], acc[None])

    return infer


def test_run_ensemble_and_analysis():
    with tempfile.TemporaryDirectory() as tmp:
        params = make_params(tmp)
        out = {}
        for level, n in ((0.0, 1), (0.05, 4), (0.3, 4)):
            np.random.seed(0)
            res = ei.run_ensemble(params, fake_setup, make_fake_infer(), lambda s: np.random.seed(s),
                                  level, n, seed0=1000, ic=0, log=lambda s: None)
            assert res["member_acc"].shape == (n, T, C)
            assert res["z500_spread"].shape == (T,)
            assert float(res["xcheck_max_abs_diff_rmse_z500"]) < 1e-9
            assert float(res["xcheck_max_abs_diff_acc_t850"]) < 1e-9
            if n == 1:
                assert np.all(np.isnan(res["z500_spread"]))
            else:
                assert np.all(res["z500_spread"] > 0)
            res["synthetic"] = np.array(True)
            res["lead_hours"] = np.arange(T) * 6
            np.savez_compressed(os.path.join(tmp, f"ensemble_L{level:g}_N{n}.npz"), **res)

        # real-looking files must be refused unless the flag is passed
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "analyze_ensemble.py"),
               "--results-dir", tmp, "--control-csv", "nonexistent.csv", "--paper-csv", "nonexistent.csv"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode != 0 and "synthetic" in (r.stdout + r.stderr).lower()
        r = subprocess.run(cmd + ["--allow-synthetic"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        for f in ("ens_z500_acc_members.png", "ens_z500_spread_skill.png", "ens_t850_acc_members.png",
                  "ens_t850_spread_skill.png", "ensemble_summary.md", "ensemble_summary.csv"):
            assert os.path.isfile(os.path.join(tmp, f)), f
        keep = os.environ.get("KEEP_SYNTH_DIR")
        if keep:
            os.makedirs(keep, exist_ok=True)
            subprocess.run(["cp", "-r", tmp + "/.", keep])


if __name__ == "__main__":
    test_run_ensemble_and_analysis()
    print("PASS test_run_ensemble_and_analysis")
