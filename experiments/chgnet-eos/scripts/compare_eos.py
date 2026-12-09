"""Compare equation-of-state fits and quantify residual shear on a saved scan."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

GPA = 160.21766208
WINDOWS = (5, 9, 13, 17)
MODELS = ("quadratic", "birch-murnaghan")


def fit_energy(volume, energy, model):
    """Fit in a centered coordinate and find a bracketed, stable minimum."""
    scale = np.mean(volume)
    degree = 2 if model == "quadratic" else 3
    exponent = 1 if model == "quadratic" else -2 / 3

    def transform(v):
        return (v / scale) ** exponent - 1

    x = transform(volume)
    polynomial = np.polynomial.Polynomial.fit(x, energy - min(energy), degree).convert()
    candidates = []
    for root in polynomial.deriv().roots():
        if abs(root.imag) > 1e-10:
            continue
        root = float(root.real)
        curvature = polynomial.deriv(2)(root)
        if x.min() < root < x.max() and curvature > 0:
            v0 = scale * (1 + root) ** (1 / exponent)
            dx_dv = exponent * (1 + root) / v0
            candidates.append((polynomial(root), v0, GPA * v0 * curvature * dx_dv**2))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one bracketed positive-curvature minimum")
    _, v0, stiffness = candidates[0]
    return v0, stiffness, lambda v: polynomial(transform(v)) + min(energy)


def study(records):
    groups = defaultdict(list)
    for row in records:
        if row["mode"] == "relaxed" and not row["converged"]:
            raise ValueError("The scan contains an unconverged geometry")
        groups[row["material"], row["mode"]].append(row)
    if set(groups) != {(m, s) for m in ("Si", "LiMnO2") for s in ("frozen", "relaxed")}:
        raise ValueError("Expected both materials and both geometry treatments")
    fits, stresses = [], []
    for (material, mode), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["volume_A3_atom"])
        v = np.array([r["volume_A3_atom"] for r in rows])
        e = np.array([r["energy_eV_atom"] for r in rows])
        if len(rows) != 17 or not np.isfinite(v).all() or not np.isfinite(e).all():
            raise ValueError("Expected seventeen finite states per curve")
        if min(v) <= 0 or np.any(np.diff(v) <= 0):
            raise ValueError("Expected distinct positive volumes")
        center = int(np.argmin(e))
        for count in WINDOWS:
            start = min(max(0, center - count // 2), len(rows) - count)
            vv, ee = v[start:start + count], e[start:start + count]
            for model in MODELS:
                v0, stiffness, predict = fit_energy(vv, ee, model)
                errors = []
                for holdout in range(1, count - 1):
                    keep = np.arange(count) != holdout
                    _, _, predict_holdout = fit_energy(vv[keep], ee[keep], model)
                    errors.append(float(predict_holdout(vv[holdout]) - ee[holdout]))
                fits.append(dict(material=material, mode=mode, points=count, model=model,
                                 first_index=start, last_index=start + count - 1,
                                 volume_A3_atom=v0, stiffness_GPa=stiffness,
                                 fit_rmse_meV_atom=float(1000 * np.sqrt(np.mean((predict(vv) - ee)**2))),
                                 interior_loo_rmse_meV_atom=float(1000 * np.sqrt(np.mean(np.square(errors))))))
        sigma = np.array([r["stress_GPa"] for r in rows])
        pressure = -np.trace(sigma, axis1=1, axis2=2) / 3
        if not np.allclose(pressure, [r["pressure_GPa"] for r in rows], atol=1e-5):
            raise ValueError("Archived pressure and stress trace disagree")
        dev = sigma + pressure[:, None, None] * np.eye(3)
        equivalent = np.sqrt(1.5 * np.sum(dev**2, axis=(1, 2)))
        crossings = np.flatnonzero((pressure[:-1] >= 0) & (pressure[1:] < 0))
        if len(crossings) != 1:
            raise ValueError("Expected one compressive-to-tensile crossing")
        i = int(crossings[0])
        w = pressure[i] / (pressure[i] - pressure[i + 1])
        dev_zero = (1 - w) * dev[i] + w * dev[i + 1]
        stresses.append(dict(material=material, mode=mode,
                             zero_pressure_volume_A3_atom=float((1 - w) * v[i] + w * v[i + 1]),
                             zero_pressure_von_mises_GPa=float(np.sqrt(1.5 * np.sum(dev_zero**2))),
                             pressure_bracket_GPa=pressure[i:i + 2].tolist(),
                             points=[dict(volume_A3_atom=float(vv), pressure_GPa=float(pp),
                                          von_mises_GPa=float(dd)) for vv, pp, dd in zip(v, pressure, equivalent)]))
    return fits, stresses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.scan.read_bytes()
    fits, stresses = study(json.loads(raw))
    result = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                  scan_sha256=hashlib.sha256(raw).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fits=fits, stress_analysis=stresses)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Compared {len(fits)} fits and {len(stresses)} stress curves from {len(json.loads(raw))} states.")
    for row in stresses:
        print(row["material"], row["mode"], f'zero-pressure von Mises = {row["zero_pressure_von_mises_GPa"]:.6g} GPa')


if __name__ == "__main__":
    main()
