"""Numpy statistics for the FourCastNet initial-condition ensemble experiment.

Everything here mirrors the latitude weighting used by NVlabs/FourCastNet
(utils/weighted_acc_rmse.py at commit 93360c1) so ensemble numbers are
directly comparable to the per-member RMSE and ACC that inference.py writes.
No torch dependency, so it can be unit tested anywhere.

Array conventions: fields are (T, H, W) with H = 720 latitudes, W = 1440
longitudes, already z-score normalized the way inference.py normalizes them.
RMSE-like outputs are multiplied by the channel's physical std at the end.
"""
import numpy as np

PI_UPSTREAM = 3.1416  # upstream uses 3.1416, not np.pi; keep it for parity


def lat_weights(num_lat=720):
    """Latitude weights, mean 1 over latitude. Same as latitude_weighting_factor_torch."""
    j = np.arange(num_lat, dtype=np.float64)
    lat = 90.0 - j * 180.0 / float(num_lat - 1)
    c = np.cos(PI_UPSTREAM / 180.0 * lat)
    return num_lat * c / c.sum()


def weighted_rmse(pred, tar, w):
    """Latitude-weighted RMSE over the last two axes. Returns shape pred.shape[:-2]."""
    return np.sqrt(np.mean(w[:, None] * (pred - tar) ** 2, axis=(-1, -2)))


def weighted_acc(pred_anom, tar_anom, w):
    """Latitude-weighted anomaly correlation over the last two axes."""
    wp = w[:, None]
    num = np.sum(wp * pred_anom * tar_anom, axis=(-1, -2))
    den = np.sqrt(np.sum(wp * pred_anom ** 2, axis=(-1, -2))
                  * np.sum(wp * tar_anom ** 2, axis=(-1, -2)))
    return num / den


class OnlineEnsemble:
    """Running sum and sum of squares, so members never have to be stored together."""

    def __init__(self, shape):
        self.n = 0
        self.s = np.zeros(shape, dtype=np.float64)
        self.ss = np.zeros(shape, dtype=np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.s += x
        self.ss += x * x
        self.n += 1

    def mean(self):
        return self.s / self.n

    def var(self):
        """Unbiased ensemble variance. Needs at least 2 members."""
        if self.n < 2:
            return np.full_like(self.s, np.nan)
        m = self.mean()
        return np.maximum((self.ss - self.n * m * m) / (self.n - 1), 0.0)


def ensemble_scores(ens, truth_norm, clim_norm, std, w):
    """Ensemble-mean RMSE and ACC, spread, and spread/skill ratios, each of shape (T,).

    spread: sqrt of the domain-averaged (latitude-weighted) ensemble variance.
    spread_skill_raw: spread / ensemble-mean RMSE.
    spread_skill_adj: raw ratio times sqrt(1 + 1/N), the standard finite-size
        correction. A statistically reliable ensemble gives a value near 1.
    """
    m = ens.mean()
    ens_rmse = std * weighted_rmse(m, truth_norm, w)
    ens_acc = weighted_acc(m - clim_norm, truth_norm - clim_norm, w)
    var = ens.var()
    spread = std * np.sqrt(np.mean(w[:, None] * var, axis=(-1, -2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = spread / ens_rmse
    adj = raw * np.sqrt(1.0 + 1.0 / ens.n)
    return {
        "ens_mean_rmse": ens_rmse,
        "ens_mean_acc": ens_acc,
        "spread": spread,
        "spread_skill_raw": raw,
        "spread_skill_adj": adj,
    }
