"""Repeat frozen AstroPT probes and compare stellar-mass OLS with tuned Ridge."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEEDS = (42, 123, 456, 789, 2026)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
TEST_FRACTION = 0.25
CV_FOLDS = 5


def regression_metrics(actual, predicted):
    return {
        "mse": float(mean_squared_error(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def summary_stats(per_seed, task, model, metric):
    values = np.array([row[task][model][metric] for row in per_seed], dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1))}


def morphology_labels(smooth, featured, threshold):
    valid = (
        np.isfinite(smooth) & np.isfinite(featured)
        & (smooth >= 0) & (smooth <= 1)
        & (featured >= 0) & (featured <= 1)
    )
    labels = np.full(len(smooth), -1, dtype=np.int8)
    labels[valid & (smooth >= threshold) & (smooth > featured)] = 0
    labels[valid & (featured >= threshold) & (featured > smooth)] = 1
    return labels, valid


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_a5_data(embedding_path, reference_path):
    if not embedding_path.is_file():
        raise FileNotFoundError(
            f"Missing {embedding_path}. Copy multitask_embeddings.npz from the "
            "original Assignment 5 ICE run; it is ignored by Git."
        )
    reference = json.loads(reference_path.read_text())
    required = {
        "embeddings", "redshift", "elpetro_mass_log", "smooth_fraction",
        "featured_fraction", "num_examples", "embedding_dimension",
    }
    with np.load(embedding_path, allow_pickle=False) as saved:
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f"Embedding archive lacks fields: {sorted(missing)}")
        arrays = {name: saved[name].copy() for name in required}

    X = arrays["embeddings"]
    n = reference["embedded_examples"]
    dimension = reference["embedding_dimension"]
    if n != 3000 or X.shape != (n, dimension) or dimension != 768:
        raise ValueError("Expected the Assignment 5 matrix of 3000 x 768 embeddings")
    if int(arrays["num_examples"]) != n or int(arrays["embedding_dimension"]) != dimension:
        raise ValueError("Embedding archive metadata disagrees with Assignment 5 results")
    if not np.isfinite(X).all():
        raise ValueError("Embedding matrix contains non-finite values")
    for name in ("redshift", "elpetro_mass_log", "smooth_fraction", "featured_fraction"):
        if arrays[name].shape != (n,):
            raise ValueError(f"Unexpected shape for {name}: {arrays[name].shape}")
    if reference["model"] != "Smith42/astroPT_v2.0" or reference["checkpoint"] != "astropt/095M":
        raise ValueError("Reference results identify a different AstroPT checkpoint")

    threshold = float(reference["tasks"]["morphology"]["threshold"])
    labels, valid_votes = morphology_labels(
        arrays["smooth_fraction"], arrays["featured_fraction"], threshold
    )
    expected = reference["tasks"]["morphology"]["class_counts"]
    counts = {
        "smooth": int(np.sum(labels == 0)),
        "featured_or_disk": int(np.sum(labels == 1)),
        "ambiguous_excluded": int(np.sum(valid_votes & (labels < 0))),
        "invalid_vote_fractions_excluded": int(np.sum(~valid_votes)),
    }
    if counts != expected:
        raise ValueError("Morphology counts disagree with Assignment 5 results")
    for name, task in (("redshift", "redshift"), ("elpetro_mass_log", "stellar_mass")):
        usable = int(np.sum(np.isfinite(arrays[name]) & (arrays[name] > 0)))
        if usable != reference["tasks"][task]["usable_examples"]:
            raise ValueError(f"{name} usable count disagrees with Assignment 5 results")
    return X, arrays, labels, counts, threshold, reference


def regression_split(X, targets, seed, tune_ridge=False):
    indices = np.flatnonzero(np.isfinite(targets) & (targets > 0))
    if len(indices) < 8:
        raise ValueError("At least eight usable targets are needed for regression")
    train, test = train_test_split(indices, test_size=TEST_FRACTION, random_state=seed)
    X_train, X_test = X[train], X[test]
    y_train, y_test = targets[train], targets[test]

    linear = make_pipeline(StandardScaler(), LinearRegression())
    linear.fit(X_train, y_train)
    baseline_value = float(y_train.mean())
    result = {
        "usable_examples": int(len(indices)),
        "train_examples": int(len(train)),
        "test_examples": int(len(test)),
        "linear_probe": regression_metrics(y_test, linear.predict(X_test)),
        "mean_baseline": {
            "value": baseline_value,
            **regression_metrics(y_test, np.full(len(test), baseline_value)),
        },
    }
    if tune_ridge:
        cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
        search = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": RIDGE_ALPHAS},
            cv=cv,
            scoring="neg_mean_squared_error",
            refit=True,
            n_jobs=1,
        )
        # The outer test rows are never passed to the search or its scaler.
        search.fit(X_train, y_train)
        result["ridge_probe"] = {
            "alpha": float(search.best_params_["ridge__alpha"]),
            "inner_cv_mse": float(-search.best_score_),
            **regression_metrics(y_test, search.predict(X_test)),
        }
    return result


def morphology_split(X, labels, seed):
    indices = np.flatnonzero(labels >= 0)
    if min(np.sum(labels == 0), np.sum(labels == 1)) < 4:
        raise ValueError("At least four examples per morphology class are needed")
    train, test = train_test_split(
        indices, test_size=TEST_FRACTION, random_state=seed,
        stratify=labels[indices],
    )
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
    )
    classifier.fit(X[train], labels[train])
    predicted = classifier.predict(X[test])
    probabilities = classifier.predict_proba(X[test])[:, 1]
    majority = int(np.bincount(labels[train]).argmax())
    baseline = np.full(len(test), majority, dtype=np.int8)
    result = {
        "usable_examples": int(len(indices)),
        "train_examples": int(len(train)),
        "test_examples": int(len(test)),
        "train_class_counts": {
            "smooth": int(np.sum(labels[train] == 0)),
            "featured_or_disk": int(np.sum(labels[train] == 1)),
        },
        "test_class_counts": {
            "smooth": int(np.sum(labels[test] == 0)),
            "featured_or_disk": int(np.sum(labels[test] == 1)),
        },
        "logistic_probe": {
            "accuracy": float(accuracy_score(labels[test], predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(labels[test], predicted)),
            "f1_featured_or_disk": float(f1_score(labels[test], predicted, pos_label=1)),
            "roc_auc": float(roc_auc_score(labels[test], probabilities)),
        },
        "majority_baseline": {
            "class": "smooth" if majority == 0 else "featured_or_disk",
            "accuracy": float(accuracy_score(labels[test], baseline)),
            "balanced_accuracy": float(balanced_accuracy_score(labels[test], baseline)),
            "f1_featured_or_disk": float(f1_score(labels[test], baseline, pos_label=1, zero_division=0)),
        },
    }
    return result


def summarize(per_seed):
    summary = {}
    specification = {
        "redshift": {
            "linear_probe": ("mse", "mae", "r2"),
            "mean_baseline": ("mse", "mae", "r2"),
        },
        "stellar_mass": {
            "linear_probe": ("mse", "mae", "r2"),
            "ridge_probe": ("mse", "mae", "r2"),
            "mean_baseline": ("mse", "mae", "r2"),
        },
        "morphology": {
            "logistic_probe": ("accuracy", "balanced_accuracy", "f1_featured_or_disk", "roc_auc"),
            "majority_baseline": ("accuracy", "balanced_accuracy", "f1_featured_or_disk"),
        },
    }
    for task, models in specification.items():
        summary[task] = {
            model: {metric: summary_stats(per_seed, task, model, metric) for metric in metrics}
            for model, metrics in models.items()
        }
    summary["stellar_mass"]["ridge_vs_linear"] = {
        "seeds_with_lower_ridge_mse": int(sum(
            row["stellar_mass"]["ridge_probe"]["mse"]
            < row["stellar_mass"]["linear_probe"]["mse"]
            for row in per_seed
        )),
        "mean_mse_difference_ridge_minus_linear": float(np.mean([
            row["stellar_mass"]["ridge_probe"]["mse"]
            - row["stellar_mass"]["linear_probe"]["mse"]
            for row in per_seed
        ])),
    }
    return summary


def make_plots(per_seed, output_dir):
    seeds = [row["seed"] for row in per_seed]
    x = np.arange(len(seeds))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, model, label in (
        (-width, "linear_probe", "OLS"),
        (0, "ridge_probe", "Tuned Ridge"),
        (width, "mean_baseline", "Mean baseline"),
    ):
        ax.bar(
            x + offset,
            [row["stellar_mass"][model]["mse"] for row in per_seed],
            width, label=label,
        )
    ax.set_xticks(x, seeds)
    ax.set_xlabel("Outer split seed")
    ax.set_ylabel("Held-out stellar-mass MSE")
    ax.legend()
    fig.tight_layout()
    mass_plot = output_dir / "a6_stellar_mass_mse_by_seed.png"
    fig.savefig(mass_plot, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = (
        ("redshift", "r2", ("linear_probe", "mean_baseline"), "Redshift R²"),
        ("stellar_mass", "r2", ("linear_probe", "ridge_probe", "mean_baseline"), "Stellar mass R²"),
        ("morphology", "balanced_accuracy", ("logistic_probe", "majority_baseline"), "Morphology balanced accuracy"),
    )
    for ax, (task, metric, models, title) in zip(axes, panels):
        for model in models:
            ax.plot(seeds, [row[task][model][metric] for row in per_seed], "o-", label=model)
        ax.set_title(title)
        ax.set_xlabel("Outer split seed")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
    fig.tight_layout()
    stability_plot = output_dir / "a6_split_stability.png"
    fig.savefig(stability_plot, dpi=150)
    plt.close(fig)
    return [mass_plot, stability_plot]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=Path("outputs/multitask_embeddings.npz"))
    parser.add_argument("--reference-results", type=Path, default=Path("outputs/multitask_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    start = time.perf_counter()
    X, arrays, labels, counts, threshold, reference = load_a5_data(
        args.embeddings, args.reference_results
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for seed in SEEDS:
        per_seed.append({
            "seed": seed,
            "redshift": regression_split(X, arrays["redshift"], seed),
            "stellar_mass": regression_split(X, arrays["elpetro_mass_log"], seed, tune_ridge=True),
            "morphology": morphology_split(X, labels, seed),
        })

    plots = make_plots(per_seed, args.output_dir)
    results = {
        "experiment": "Assignment 6 frozen AstroPT multi-split probes and stellar-mass Ridge comparison",
        "source": {
            "embeddings_path": str(args.embeddings),
            "embeddings_sha256": sha256_file(args.embeddings),
            "assignment5_results_path": str(args.reference_results),
            "model": reference["model"],
            "checkpoint": reference["checkpoint"],
            "dataset": reference["dataset"],
            "dataset_revision": reference["dataset_revision"],
            "split": reference["split"],
            "num_examples": int(X.shape[0]),
            "embedding_dimension": int(X.shape[1]),
            "morphology_threshold": threshold,
            "morphology_class_counts": counts,
            "redshift_usable_examples": per_seed[0]["redshift"]["usable_examples"],
            "stellar_mass_usable_examples": per_seed[0]["stellar_mass"]["usable_examples"],
        },
        "methods": {
            "outer_split_seeds": list(SEEDS),
            "outer_test_fraction": TEST_FRACTION,
            "regression_target_filter": "finite and > 0",
            "morphology_split": "stratified on labels from Assignment 5 threshold",
            "scaling": "StandardScaler fit on outer training data only; inside each Ridge CV fold",
            "ridge_alpha_candidates": list(RIDGE_ALPHAS),
            "ridge_inner_cv_folds": CV_FOLDS,
            "ridge_inner_cv": "shuffled KFold on outer training rows only, seeded per outer split",
            "ridge_selection_metric": "negative mean squared error",
            "summary_std": "sample standard deviation across five outer splits (ddof=1)",
        },
        "per_seed": per_seed,
        "summary": summarize(per_seed),
        "plots": [str(path) for path in plots],
        "runtime_seconds": time.perf_counter() - start,
    }
    output_path = args.output_dir / "a6_results.json"
    output_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    print("=== AstroPT Assignment 6 Probe Results ===")
    print(f"Embeddings: {X.shape}; source: {args.embeddings}")
    print(f"Usable redshift: {results['source']['redshift_usable_examples']}; "
          f"stellar mass: {results['source']['stellar_mass_usable_examples']}")
    print(f"Morphology threshold: {threshold}; class counts: {counts}")
    for row in per_seed:
        print(f"Seed {row['seed']}:")
        for task in ("redshift", "stellar_mass"):
            models = ("linear_probe", "ridge_probe", "mean_baseline") if task == "stellar_mass" else ("linear_probe", "mean_baseline")
            for model in models:
                m = row[task][model]
                alpha = f", alpha={m['alpha']:g}" if model == "ridge_probe" else ""
                print(f"  {task} {model}: MSE={m['mse']:.6f}, MAE={m['mae']:.6f}, R²={m['r2']:.6f}{alpha}")
        for model in ("logistic_probe", "majority_baseline"):
            m = row["morphology"][model]
            auc = f", ROC-AUC={m['roc_auc']:.6f}" if "roc_auc" in m else ""
            print(f"  morphology {model}: accuracy={m['accuracy']:.6f}, "
                  f"balanced accuracy={m['balanced_accuracy']:.6f}, "
                  f"F1={m['f1_featured_or_disk']:.6f}{auc}")
    print("Mean ± sample SD across seeds:")
    for task, models in results["summary"].items():
        for model, metrics in models.items():
            if model == "ridge_vs_linear":
                continue
            print(f"  {task} {model}: " + ", ".join(
                f"{metric}={values['mean']:.6f} ± {values['std']:.6f}"
                for metric, values in metrics.items()
            ))
    comparison = results["summary"]["stellar_mass"]["ridge_vs_linear"]
    print(f"Ridge lower MSE than OLS on {comparison['seeds_with_lower_ridge_mse']} of {len(SEEDS)} splits")
    print(f"Runtime: {results['runtime_seconds']:.2f} s")
    print(f"Saved: {output_path}")
    for path in plots:
        print(f"Saved: {path}")
    print("=== ASSIGNMENT 6 VALIDATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
