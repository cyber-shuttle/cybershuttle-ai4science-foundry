"""Numpy helpers for the Assignment 6 diagnostics (no torch, no h5py).

Fields are (T, H, W) z-score normalized, as in inference.py. `w` is the latitude
weight vector from ens_stats.lat_weights(H).
"""
import numpy as np


def _acc(p, t, w):
    wp = w[:, None]
    num = np.sum(wp * p * t, axis=(-1, -2))
    den = np.sqrt(np.sum(wp * p ** 2, axis=(-1, -2)) * np.sum(wp * t ** 2, axis=(-1, -2)))
    return num / den


def acc_variants(pred, truth, clim, w):
    """ACC per lead under four anomaly definitions. clim is (H, W), normalized.

    upstream:    latitude weighted, anomalies relative to clim (time_means.npy). This is
                 what inference.py reports.
    unweighted:  same anomalies, no latitude weights.
    centered:    upstream anomalies with each field's own area-weighted mean removed
                 (the "centered" ACC used by many verification centers).
    window_mean: anomalies relative to the mean of the truth over the whole window,
                 so the seasonal offset from clim cannot contribute.
    """
    ones = np.ones_like(w)
    pa, ta = pred - clim, truth - clim
    out = {"upstream": _acc(pa, ta, w), "unweighted": _acc(pa, ta, ones)}
    wm = lambda x: np.sum(w[:, None] * x, axis=(-1, -2), keepdims=True) / (w.sum() * x.shape[-1])
    out["centered"] = _acc(pa - wm(pa), ta - wm(ta), w)
    wclim = truth.mean(axis=0, keepdims=True)
    out["window_mean"] = _acc(pred - wclim, truth - wclim, w)
    return out


def persistence_acc(truth, ic, clim, w):
    """ACC of 'the state at ic stays the same' against truth at ic+lead, for lead 0..T-1-ic."""
    ta = truth[ic:] - clim
    pa = np.repeat(ta[:1], ta.shape[0], axis=0)
    return _acc(pa, ta, w)


def window_check(window_mean, window_std, global_mean, global_std):
    """Compare a channel's window statistics with the released stats_v0 values.

    Returns (z, ratio): z = (window mean - global mean) / global std, and
    ratio = window std / global std. A channel with matched statistics has a small z
    and a ratio near 1. This detects a swapped or mismatched stats file, not a subtle
    difference in how the stats were computed.
    """
    return (window_mean - global_mean) / global_std, window_std / global_std
