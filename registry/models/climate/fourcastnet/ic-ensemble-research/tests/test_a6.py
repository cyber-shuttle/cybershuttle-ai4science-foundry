"""Tests for scripts/a6_stats.py, multi_ic_inference.py and a6_diagnostics.py.

Uses a fake model and a small fake h5 file (36 x 72 grid, 12 states). Output is stamped
synthetic, and the diagnostics script refuses it unless --allow-synthetic is given.
This tests code paths and arithmetic only, nothing about FourCastNet.
Run: python tests/test_a6.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ens_stats as es  # noqa: E402
import a6_stats as a6  # noqa: E402
import multi_ic_inference as mi  # noqa: E402
import a6_shift_test as sh  # noqa: E402

H, W, N, C = 36, 72, 40, 20


class Params(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_acc_variants_and_persistence():
    rng = np.random.default_rng(0)
    w = es.lat_weights(H)
    t = rng.normal(size=(5, H, W))
    clim = rng.normal(size=(H, W)) * 0.1
    v = a6.acc_variants(t, t, clim, w)
    for k, x in v.items():
        assert np.allclose(x, 1.0), k
    v2 = a6.acc_variants(-t + 2 * clim, t, clim, w)  # exactly opposite anomalies
    assert np.allclose(v2["upstream"], -1.0) and np.allclose(v2["unweighted"], -1.0)
    p = a6.persistence_acc(t, 1, clim, w)
    assert p.shape == (4,) and abs(p[0] - 1.0) < 1e-12
    z, r = a6.window_check(3.0, 2.0, 1.0, 2.0)
    assert z == 1.0 and r == 1.0


def build_fake(tmp):
    import h5py
    rng = np.random.default_rng(1)
    data = rng.normal(size=(N, C, H + 1, W)).astype(np.float32)
    ddir = os.path.join(tmp, "data")
    os.makedirs(ddir)
    with h5py.File(os.path.join(ddir, "2018.h5"), "w") as f:
        f.create_dataset("fields", data=data)
    means = np.zeros((1, C, 1, 1)); stds = np.ones((1, C, 1, 1))
    means[0, 15] = 10.0   # deliberately mismatched channel so the E3 flag path is exercised
    tm = np.zeros((1, C, H + 1, W), dtype=np.float32)
    np.save(os.path.join(tmp, "gm.npy"), means)
    np.save(os.path.join(tmp, "gs.npy"), stds)
    np.save(os.path.join(tmp, "tm.npy"), tm)
    paths = {"inf_data_path": ddir, "global_means_path": os.path.join(tmp, "gm.npy"),
             "global_stds_path": os.path.join(tmp, "gs.npy"), "time_means_path": os.path.join(tmp, "tm.npy")}
    return data, paths


def test_multi_ic_and_diagnostics():
    with tempfile.TemporaryDirectory() as tmp:
        data, paths = build_fake(tmp)
        w = es.lat_weights(H)
        calls = []

        def fake_setup(params):
            return data, None

        def fake_infer(params, ic, d, model):
            T = int(params["prediction_length"])
            calls.append((ic, T))
            assert ic + T == N, "rollout must end exactly at the end of the file"
            truth = d[ic:ic + T, :, 0:H, :].astype(np.float64)
            rng = np.random.default_rng(ic)
            pred = 0.9 * truth + 0.3 * rng.normal(size=truth.shape) * (np.arange(T)[:, None, None, None] / T)
            acc = np.stack([es.weighted_acc(pred[:, c], truth[:, c], w) for c in range(C)], 1)
            rmse = np.stack([es.weighted_rmse(pred[:, c], truth[:, c], w) for c in range(C)], 1)
            return (truth[None].astype(np.float32), pred[None].astype(np.float32),
                    rmse[None], acc[None], acc[None])

        params = Params()
        res, fields = mi.run_multi_ic(params, fake_setup, fake_infer, min_steps=6, log=lambda s: None)
        assert [c[0] for c in calls] == list(range(0, N - 6 + 1))
        assert res["acc"].shape == (N - 5, N, C)
        assert np.isnan(res["acc"][1, N - 1, 14]) and not np.isnan(res["acc"][1, N - 2, 14])
        assert not np.isnan(res["acc"][0]).any()
        assert fields["z500_pred"].shape == (N, H, W)

        res["synthetic"] = np.array(True)
        np.savez_compressed(os.path.join(tmp, "multi_ic.npz"), **res)
        np.savez_compressed(os.path.join(tmp, "ic0_fields.npz"), **fields)
        json.dump(paths, open(os.path.join(tmp, "paths.json"), "w"))
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "a6_diagnostics.py"), "--results-dir", tmp,
               "--paper-csv", os.path.join(ROOT, "reference", "paper_z500_acc_approx.csv")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode != 0 and "synthetic" in (r.stdout + r.stderr).lower()
        r = subprocess.run(cmd + ["--allow-synthetic"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        for f in ("a6_summary.md", "a6_summary.csv", "a6_acc_by_start.png", "a6_acc_definitions.png"):
            assert os.path.isfile(os.path.join(tmp, f)), f
        md = open(os.path.join(tmp, "a6_summary.md")).read()
        assert "SYNTHETIC" in md and "Channels flagged: 1 of 20" in md
        assert "ACC of the flagged channels" in md and "| t500 | 96 |" in md
        lines = md.splitlines()
        first = next(i for i, l in enumerate(lines) if l.startswith("| z500 | 96 |"))
        last = max(i for i, l in enumerate(lines) if l.startswith("| t850 | 234 |"))
        assert not any("heck" in l for l in lines[first:last + 1]), "check lines must not sit inside the E2 table"
        assert any(l.startswith("- Check, z500") for l in lines) and any(l.startswith("- Check, t850") for l in lines)
        assert "| 192 | 8 |" in md, md[:900]   # 8 starts can reach 192 h in a 40-state file
        assert "| z500 | 234 |" in md


def test_shift_run_and_summary():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(N, C, H + 1, W)).astype(np.float32)
    data[:, 15] += 7.0                       # channel 15 averages about 7 in this fake window
    wm = sh.window_mean_of(data, 15, H)
    assert abs(wm - 7.0) < 0.1, wm
    params = Params()
    params.means = np.zeros((C, 1, 1)); params.stds = np.full((C, 1, 1), 2.0)
    seen = []

    def fake_setup(p):
        return data, None

    def fake_infer(p, ic, d, model):
        T = int(p["prediction_length"])
        seen.append(float(p.means[15, 0, 0]))
        acc = np.full((T, C), 0.5)
        acc[:, 14] = 0.9 - 0.01 * abs(p.means[15, 0, 0])   # z500 ACC depends on the mean in use
        return (np.zeros((1, T, C, 2, 2)), np.zeros((1, T, C, 2, 2)), np.zeros((1, T, C)), acc[None], acc[None])

    res = sh.run_shift(params, fake_setup, fake_infer, 15, [-0.5, 0.0, 1.0], H=H, log=lambda s: None)
    assert np.allclose(seen, [-0.5 * wm, 0.0, wm]), seen
    assert params.means[15, 0, 0] == 0.0, "released mean must be restored"
    assert res["acc"].shape == (3, N, C) and float(res["window_mean"]) == wm
    assert abs(res["acc"][1, 5, 14] - 0.9) < 1e-12 and res["acc"][2, 5, 14] < res["acc"][1, 5, 14]
    L = "\n".join(sh.summarize(res, {96: 0.93, 144: 0.83, 192: 0.71, 234: 0.61}, 1.2e-07))
    assert "| +1.00 | +0.00 |" in L and "Control check" in L and "paper approx" in L, L


if __name__ == "__main__":
    test_acc_variants_and_persistence(); print("PASS test_acc_variants_and_persistence")
    test_multi_ic_and_diagnostics(); print("PASS test_multi_ic_and_diagnostics")
    test_shift_run_and_summary(); print("PASS test_shift_run_and_summary")
