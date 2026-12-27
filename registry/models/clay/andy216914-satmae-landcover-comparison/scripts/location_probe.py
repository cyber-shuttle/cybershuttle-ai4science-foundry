#!/usr/bin/env python3
"""Does Clay use its location input? Probes on three versions of Clay's
features, plus two checks of how much the location alone reveals.

Clay's features (class token) for the same 27,000 images, computed with
three location inputs (embed_clay.py --latlon); time is zero in all three:
  clay                     zeros, as in job 3 (must reproduce job 4)
  clay_location            each image's own location
  clay_location_shuffled   the real locations, given to the wrong images
How to read the comparisons:
  location vs. shuffled    the information in the correct location
  shuffled vs. zeros       the effect of any plausible location
  location vs. zeros       the total effect of the input

The probe is linear_probe.py's own code (standardization from the training
split, logistic regression, C from {0.01, 0.1, 1, 10} chosen on validation,
test split used once). Paired differences: exact McNemar tests, with a
Bonferroni correction for the three comparisons.

Location-only checks, without any image:
  nearest neighbors on the map   the class predicted from the k nearest
                                 training images (k chosen on validation):
                                 how much of the label the location gives away
  distance to the nearest training image, for every test image: EuroSAT's
                                 split is random, so a test image can lie next
                                 to a training image from the same scene
Also reported: how far the location input moves Clay's features (cosine
similarity between the features of the same image), and accuracy per class.

Writes <results>/location.json, location.md and
figures/nearest_training_distance.png.
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker as mticker
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import BallTree, KNeighborsClassifier

from linear_probe import C_GRID, bootstrap_ci, fit, mcnemar, standardize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = {   # name -> (file in --emb, description)
    "clay": ("clay.npz", "zeros for location (Assignment 5)"),
    "clay_location": ("clay_location.npz", "each image's own location"),
    "clay_location_shuffled": ("clay_location_shuffled.npz", "real locations given to the wrong images"),
}
COMPARISONS = [("clay_location", "clay"), ("clay_location_shuffled", "clay"),
               ("clay_location", "clay_location_shuffled")]
K_GRID = [1, 5, 25, 100]
EARTH_RADIUS_KM = 6371.0
INK, INK_2, GRID, AXIS, MARK = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def unit_vectors(lon, lat):
    """Points on the unit sphere, so that straight-line distance follows distance on Earth."""
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def cosine(a, b):
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def stats(v):
    return {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()),
            "p05": float(np.percentile(v, 5)), "max": float(v.max())}


def plot_distances(km, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.logspace(np.log10(max(km.min(), 0.05)), np.log10(km.max() * 1.05), 50)
    ax.hist(np.clip(km, bins[0], None), bins=bins, color=MARK, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(np.median(km), color=INK, linewidth=1)
    ax.annotate(f"median {np.median(km):.2f} km", (np.median(km), ax.get_ylim()[1] * 0.92), xytext=(6, 0),
                textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("distance from a test image to the nearest training image (km, log scale)", fontsize=9, color=INK_2)
    ax.set_ylabel("test images", fontsize=9, color=INK_2)
    ax.set_title(f"How close EuroSAT's random split puts test and training images ({len(km):,} test images)",
                 fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="folder written by prepare_eurosat.py and locate_eurosat.py")
    p.add_argument("--emb", required=True, type=Path,
                   help="folder with clay.npz, clay_location.npz and clay_location_shuffled.npz")
    p.add_argument("--results", required=True, type=Path)
    a = p.parse_args()

    meta = json.loads((a.data / "meta.json").read_text())
    classes = meta["classes"]
    y = np.load(a.data / "labels.npy")
    split = np.load(a.data / "split.npy")
    tr, va, te = split == 0, split == 1, split == 2
    loc = np.load(a.data / "locations.npz")
    lon, lat = loc["lon"], loc["lat"]
    raw = {name: np.load(a.emb / file)["cls"] for name, (file, _) in VARIANTS.items()}

    # ---- the same probe as job 4, on the three versions of Clay's features ----
    mats = {name: standardize(x, tr) for name, x in raw.items()}
    tasks = [(name, c) for name in mats for c in C_GRID]
    workers = min(len(tasks), int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
    print(f"== {len(tasks)} fits on {workers} parallel workers", flush=True)
    t0 = time.perf_counter()
    fits = dict(zip(tasks, Parallel(n_jobs=workers)(delayed(fit)(mats[k], y, tr, va, te, c) for k, c in tasks)))
    print(f"== all fits done in {time.perf_counter() - t0:.0f} s", flush=True)

    job4 = a.results / "metrics.json"
    job4 = json.loads(job4.read_text())["results"] if job4.exists() else {}
    results, ok = {}, {}
    for name, (_, desc) in VARIANTS.items():
        val_acc = {str(c): fits[(name, c)][0] for c in C_GRID}
        best_c = max(C_GRID, key=lambda c: (val_acc[str(c)], -c))     # same rule as linear_probe.py
        _, pred, not_converged, _ = fits[(name, best_c)]
        ok[name] = pred == y[te]
        cm = confusion_matrix(y[te], pred, labels=range(len(classes)))
        results[name] = {
            "description": desc, "best_C": best_c, "validation_accuracy_by_C": val_acc,
            "test_accuracy": float(ok[name].mean()), "test_accuracy_ci95": list(bootstrap_ci(ok[name])),
            "test_macro_f1": float(f1_score(y[te], pred, average="macro")),
            "per_class_accuracy": {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(classes)},
            "converged": not not_converged,
        }
        print(f"== {name:24s} test accuracy {ok[name].mean():.4f}  best C {best_c}", flush=True)
    if "clay" in job4:
        results["clay"]["matches_job4"] = results["clay"]["test_accuracy"] == job4["clay"]["test_accuracy"]

    tests = {}
    for x, z in COMPARISONS:
        t = mcnemar(ok[x], ok[z])
        t["p_bonferroni"] = min(1.0, t["p_value"] * len(COMPARISONS))
        tests[f"{x} vs {z}"] = t

    # ---- how far the location input moves Clay's features ----
    feature_change = {"clay vs clay_location": stats(cosine(raw["clay"], raw["clay_location"])),
                      "clay vs clay_location_shuffled": stats(cosine(raw["clay"], raw["clay_location_shuffled"])),
                      "clay_location vs clay_location_shuffled":
                          stats(cosine(raw["clay_location"], raw["clay_location_shuffled"]))}

    # ---- location only: nearest training images on the map ----
    xyz = unit_vectors(lon, lat)
    knn_val = {k: float((KNeighborsClassifier(n_neighbors=k).fit(xyz[tr], y[tr]).predict(xyz[va]) == y[va]).mean())
               for k in K_GRID}
    best_k = max(K_GRID, key=lambda k: (knn_val[k], -k))
    knn_ok = KNeighborsClassifier(n_neighbors=best_k).fit(xyz[tr], y[tr]).predict(xyz[te]) == y[te]
    tree = BallTree(np.radians(np.column_stack([lat[tr], lon[tr]])), metric="haversine")
    km = tree.query(np.radians(np.column_stack([lat[te], lon[te]])), k=1)[0][:, 0] * EARTH_RADIUS_KM
    location_only = {
        "nearest_neighbors_on_map": {"features": "image center on the unit sphere", "k_grid": K_GRID,
                                     "validation_accuracy_by_k": {str(k): v for k, v in knn_val.items()},
                                     "best_k": best_k, "test_accuracy": float(knn_ok.mean()),
                                     "test_accuracy_ci95": list(bootstrap_ci(knn_ok))},
        "distance_to_nearest_training_image_km": {
            **stats(km), "share_same_spot_under_10m": float((km < 0.01).mean()),
            "share_under_1km": float((km < 1).mean()), "share_under_5km": float((km < 5).mean()),
            "share_under_50km": float((km < 50).mean())},
    }
    print(f"== location only: {best_k}-nearest training images on the map, test accuracy {knn_ok.mean():.4f}; "
          f"median distance to the nearest training image {np.median(km):.2f} km", flush=True)

    a.results.mkdir(parents=True, exist_ok=True)
    out = {"time_input": "zeros in every version (EuroSAT has no dates)", "classifier": "as linear_probe.py",
           "parallel_workers": workers, "results": results, "paired_tests_mcnemar_exact": tests,
           "feature_change_cosine": feature_change, "location_only": location_only}
    (a.results / "location.json").write_text(json.dumps(out, indent=2) + "\n")

    rows = "".join(f"| {k}: {r['description']} | {r['best_C']} | {r['test_accuracy']:.4f} "
                   f"[{r['test_accuracy_ci95'][0]:.4f}, {r['test_accuracy_ci95'][1]:.4f}] | {r['test_macro_f1']:.4f} |\n"
                   for k, r in results.items())
    knn = location_only["nearest_neighbors_on_map"]
    rows += (f"| location only: class of the {best_k} nearest training images on the map | - | "
             f"{knn['test_accuracy']:.4f} [{knn['test_accuracy_ci95'][0]:.4f}, {knn['test_accuracy_ci95'][1]:.4f}] | - |\n")
    trows = "".join(f"| {k} | {v['a_right_b_wrong']} | {v['a_wrong_b_right']} | {v['p_value']:.2e} | "
                    f"{v['p_bonferroni']:.2e} |\n" for k, v in tests.items())
    per_class = {n: results[n]["per_class_accuracy"] for n in VARIANTS}
    crows = "".join(f"| {c} | " + " | ".join(f"{per_class[n][c]:.4f}" for n in VARIANTS)
                    + f" | {(per_class['clay_location'][c] - per_class['clay'][c]) * 100:+.1f} |\n" for c in classes)
    frows = "".join(f"| {k} | {v['mean']:.4f} | {v['min']:.4f} |\n" for k, v in feature_change.items())
    d = location_only["distance_to_nearest_training_image_km"]
    (a.results / "location.md").write_text(
        f"# Clay with and without its location input (test split, {int(te.sum())} images)\n\n"
        "| Features | Best C | Test accuracy [95% CI] | Macro-F1 |\n|---|---|---|---|\n" + rows +
        "\n## Paired differences (exact McNemar test, Bonferroni x3)\n\n"
        "| A vs B | A right, B wrong | A wrong, B right | p | p corrected |\n|---|---|---|---|---|\n" + trows +
        "\n## Accuracy per class\n\n| Class | " + " | ".join(VARIANTS) + " | location - zeros (points) |\n"
        "|---|---|---|---|---|\n" + crows +
        "\n## How far the location input moves the features (cosine similarity, same image)\n\n"
        "| Pair | Mean | Lowest |\n|---|---|---|\n" + frows +
        f"\n## Distance from each test image to the nearest training image\n\n"
        f"Median {d['median']:.2f} km; same spot (under 10 m): {d['share_same_spot_under_10m']:.1%}; "
        f"under 1 km: {d['share_under_1km']:.1%}; under 5 km: "
        f"{d['share_under_5km']:.1%}; under 50 km: {d['share_under_50km']:.1%}.\n")
    (a.results / "figures").mkdir(exist_ok=True)
    plot_distances(km, a.results / "figures" / "nearest_training_distance.png")
    print("LOCATION PROBES COMPLETED")


if __name__ == "__main__":
    main()
