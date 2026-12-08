"""Validate paired ICE outputs and generate the Assignment 6 tables and figures."""
from __future__ import annotations

import argparse
import csv
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from make_subset import sha256_file
from unified_evaluate import MODELS, read_json, read_predictions
from unified_inputs import write_json

D = "disagreement_ev_per_angstrom"
LABELS = {"chgnet": "CHGNet", "mace": "MACE-MP-0"}
COLORS = {"chgnet": "#21599a", "mace": "#bf501e"}
STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
TIMING_METRICS = ("median_ms", "p90_ms", "initialization_s", "peak_allocated_mib")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_complete(results: dict, count: int) -> None:
    for name, result in results.items():
        if (result["failed"] or result["successful"] != count or result["warmup_failures"]
                or any("error" in row or "prediction" not in row for row in result["rows"])):
            raise ValueError(f"{name} did not complete all {count} cases")


def mean_force_difference(first, second) -> float:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected aligned finite nonempty N×3 forces")
    return float(np.linalg.norm(a - b, axis=1).mean())


def silicon_rows(inputs: dict, results: dict) -> list[dict]:
    require_complete(results, len(inputs["records"]))
    rows = []
    site_i, site_j = inputs["site_indices"]
    for index, record in enumerate(inputs["records"]):
        row = {key: value for key, value in record.items() if key != "structure"}
        forces = {}
        for name in MODELS:
            prediction = results[name]["rows"][index]["prediction"]
            baseline = results[name]["rows"][0]["prediction"]["energy_per_atom"]
            forces[name] = prediction["forces_ev_per_angstrom"]
            norms = np.linalg.norm(forces[name], axis=1)
            stress = np.asarray(prediction["stress_gpa"])
            values = {
                "relative_energy_mev_per_atom": 1000 * (prediction["energy_per_atom"] - baseline),
                "mean_force_ev_per_angstrom": float(norms.mean()),
                "max_force_ev_per_angstrom": float(norms.max()),
                "site_i_force_ev_per_angstrom": float(norms[site_i]),
                "site_j_force_ev_per_angstrom": float(norms[site_j]),
                "mean_normal_stress_gpa": float(np.trace(stress) / 3),
            }
            for component, (i, j) in zip(STRESS_COMPONENTS, ((0, 0), (1, 1), (2, 2),
                                                          (0, 1), (0, 2), (1, 2)), strict=True):
                values[f"stress_{component}_gpa"] = float(stress[i, j])
            row.update({f"{name}_{key}": value for key, value in values.items()})
        row[D] = mean_force_difference(forces["chgnet"], forces["mace"])
        rows.append(row)
    return rows


def error_key(model: str) -> str:
    return f"{model}_dft_error_ev_per_angstrom"


def dft_rows(inputs: dict, results: dict, subset_path: Path) -> list[dict]:
    require_complete(results, len(inputs["records"]))
    if inputs["source_sha256"] != sha256_file(subset_path):
        raise ValueError("MPtrj label file hash differs from the prediction input source")
    rows = []
    for index, (case, frame) in enumerate(zip(inputs["records"], read_json(subset_path)["records"],
                                               strict=True)):
        if (case["id"] != f"{frame['material_id']}/{frame['frame_id']}"
                or case["structure"] != frame["structure"]):
            raise ValueError("Prediction input and DFT frame differ")
        row = {"material_id": frame["material_id"], "frame_id": frame["frame_id"],
               "n_atoms": len(frame["structure"]["sites"])}
        forces = {}
        for name in MODELS:
            forces[name] = results[name]["rows"][index]["prediction"]["forces_ev_per_angstrom"]
            if len(forces[name]) != row["n_atoms"]:
                raise ValueError(f"Unexpected force array size for {name}/{case['id']}")
            labels = frame["reference"]["force"]
            row[error_key(name)] = mean_force_difference(forces[name], labels)
            row[f"{name}_component_mae_ev_per_angstrom"] = float(
                np.abs(np.asarray(forces[name]) - labels).mean())
        row[D] = mean_force_difference(forces["chgnet"], forces["mace"])
        rows.append(row)
    return rows


def pearson(x, y):
    a, b = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(np.sum(a * b, axis=-1) / norm, -1, 1)


def correlations(rows: list[dict], cohort: str) -> list[dict]:
    x = np.array([row[D] for row in rows])
    samples = np.random.default_rng(42).integers(0, len(x), (2000, len(x)))
    output = []
    for name in MODELS:
        y = np.array([row[error_key(name)] for row in rows])
        pairs = (
            ("Pearson", pearson(x, y), pearson(x[samples], y[samples])),
            ("Spearman", pearson(rankdata(x), rankdata(y)),
             pearson(rankdata(x[samples], axis=1), rankdata(y[samples], axis=1))),
        )
        for method, estimate, distribution in pairs:
            finite = distribution[np.isfinite(distribution)]
            ci = [float(value) for value in np.percentile(finite, [2.5, 97.5])] if len(finite) else [None, None]
            output.append({
                "cohort": cohort, "n": len(rows), "model": name, "method": method,
                "estimate": float(estimate) if np.isfinite(estimate) else None,
                "ci95_low": ci[0], "ci95_high": ci[1], "valid_bootstrap": len(finite),
            })
    return output


def quartiles(rows: list[dict], cohort: str) -> tuple[list[dict], list[dict]]:
    def sort_by(key):
        return sorted(range(len(rows)), key=lambda idx: (rows[idx][key], rows[idx]["material_id"]))

    if len(rows) < 4:
        raise ValueError("At least four structures are required for quartiles")
    groups = np.array_split(sort_by(D), 4)
    top_error = {name: set(np.array_split(sort_by(error_key(name)), 4)[-1]) for name in MODELS}
    summaries, low_high = [], []
    for quartile, group in enumerate(groups, start=1):
        points = [rows[idx] for idx in group]
        result = {
            "cohort": cohort, "disagreement_quartile": quartile, "n": len(points),
            "min_disagreement": points[0][D], "max_disagreement": points[-1][D],
        }
        for name in MODELS:
            errors = [row[error_key(name)] for row in points]
            result[f"{name}_mean_error"] = float(np.mean(errors))
            result[f"{name}_median_error"] = float(np.median(errors))
        summaries.append(result)
    for idx in groups[0]:
        flags = {f"top_quartile_{name}": bool(idx in top_error[name]) for name in MODELS}
        if any(flags.values()):
            low_high.append({"cohort": cohort, **rows[idx], **flags})
    return summaries, low_high


def timing_row(inputs: dict, result: dict, trial, first: str, second: str) -> dict:
    require_complete({result["model"]: result}, len(inputs["records"]))
    ids = [row["id"] for row in inputs["records"]]
    if (result["repeats"] != 3 or result["warmup_ids"] != ids[:3]
            or result["device"] != "cuda" or not result["gpu"]):
        raise ValueError("Timing trial did not use the Assignment 5 GPU protocol")
    samples = np.array([row["seconds"] for row in result["rows"]])
    if samples.shape != (len(ids), 3) or not np.isfinite(samples).all() or np.any(samples <= 0):
        raise ValueError("Each timing case must have three positive synchronized repeats")
    times = np.median(samples, axis=1) * 1000
    return {
        "trial": trial, "model": result["model"], "first": first, "second": second,
        "gpu": result["gpu"], "cuda_build": result["cuda_build"], "cpu_threads": result["cpu_threads"],
        "median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)),
        "initialization_s": result["initialization_seconds"],
        "peak_allocated_mib": result["torch_gpu_memory_bytes"]["peak_allocated"] / 2**20,
    }


def timing(core: Path, baseline: Path) -> tuple[list[dict], list[dict]]:
    historical_inputs, historical = read_predictions(baseline, "benchmark")
    rows = [timing_row(historical_inputs, historical[name], "A5", *MODELS) for name in MODELS]
    with (core / "trial_order.csv").open(newline="") as handle:
        orders = list(csv.DictReader(handle))
    for index, order in enumerate(orders, start=1):
        first, second = order["first"], order["second"]
        expected = MODELS[::-1] if index % 2 else MODELS
        if int(order["trial"]) != index or (first, second) != expected:
            raise ValueError(f"Unexpected trial order: {order}")
        inputs, results = read_predictions(core, "benchmark", output_name=f"trial-{index}")
        for name, result in results.items():
            if (result["input_sha256"] != historical[name]["input_sha256"]
                    or result["checkpoint"]["sha256"] != historical[name]["checkpoint"]["sha256"]):
                raise ValueError("Timing comparison requires the original inputs and checkpoints")
        if inputs != historical_inputs:
            raise ValueError("Timing inputs differ from Assignment 5")
        rows.extend(timing_row(inputs, results[name], index, first, second) for name in MODELS)
    if len(orders) != 6 or len({(row["gpu"], row["cuda_build"], row["cpu_threads"])
                               for row in rows if row["trial"] != "A5"}) != 1:
        raise ValueError("Expected six trials with identical hardware settings on one allocation")
    groups = []
    for name in MODELS:
        model_rows = [row for row in rows if row["model"] == name]
        for label in ("all A6", "A6 first", "A6 second"):
            group = [row for row in model_rows if row["trial"] != "A5"
                     and (label == "all A6" or row[label.split()[1]] == name)]
            for key in TIMING_METRICS:
                samples = [row[key] for row in group]
                groups.append({
                    "model": name, "group": label, "metric": key, "n": len(samples),
                    "a5": model_rows[0][key], "median": float(np.median(samples)),
                    "min": min(samples), "max": max(samples),
                    "sample_sd": float(np.std(samples, ddof=1)),
                })
    return rows, groups


def make_figures(output: Path, silicon: list[dict], dft: list[dict], blind: list[dict],
                 stats: list[dict], timing_rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})

    def save(fig, name):
        fig.savefig(output / f"{name}.pdf")
        fig.savefig(output / f"{name}.png", dpi=300)
        plt.close(fig)

    x = [row["pair_distance_angstrom"] for row in silicon]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), sharex=True, layout="constrained")
    panels = (
        ("relative_energy_mev_per_atom", "Relative energy (meV/atom)"),
        ("mean_force_ev_per_angstrom", "Mean atomic force (eV/Å)"),
        ("mean_normal_stress_gpa", "Mean normal stress (GPa)"),
    )
    for ax, (field, ylabel) in zip(axes.flat, panels):
        for name in MODELS:
            ax.plot(x, [row[f"{name}_{field}"] for row in silicon], "o-", ms=3,
                    color=COLORS[name], label=LABELS[name])
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False)
    axes[1, 1].plot(x, [row[D] for row in silicon], "o-", ms=3, color="#633b86")
    axes[1, 1].set_ylabel("Force disagreement (eV/Å)")
    axes[1, 1].invert_xaxis()
    for ax in axes[1]:
        ax.set_xlabel("Verified Si–Si distance (Å)")
    for ax in axes.flat:
        ax.grid(axis="y", color="0.9", lw=0.6)
    save(fig, "silicon_bond_sweep")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, MODELS, strict=True):
        key = error_key(name)
        ax.scatter([row[D] for row in dft], [row[key] for row in dft], s=13, alpha=.58,
                   color=COLORS[name], edgecolors="none", label="Sampled material")
        flags = [row for row in blind if row[f"top_quartile_{name}"]]
        if flags:
            ax.scatter([row[D] for row in flags], [row[key] for row in flags], s=41,
                       color="black", marker="+", linewidths=1.1, label="Low disagreement / high error")
        estimates = {row["method"]: row["estimate"] for row in stats if row["model"] == name}
        ax.set(title=f"{LABELS[name]} | r = {estimates['Pearson']:.2f}, ρ = {estimates['Spearman']:.2f}",
               xlabel="Force disagreement (eV/Å)", xscale="symlog", yscale="symlog")
        ax.set_xscale("symlog", linthresh=.02)
        ax.set_yscale("symlog", linthresh=.02)
        ax.grid(color="0.92", lw=.6)
        if flags:
            ax.legend(loc="lower right", frameon=False, fontsize=7)
    axes[0].set_ylabel("Mean atomic force error vs DFT (eV/Å)")
    save(fig, "disagreement_vs_dft")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), sharex=True, layout="constrained")
    for ax, key, title in zip(axes.flat, TIMING_METRICS,
                              ("Median latency (ms)", "P90 latency (ms)",
                               "Initialization (s)", "Peak allocated (MiB)"), strict=True):
        for name in MODELS:
            history, *trials = [row for row in timing_rows if row["model"] == name]
            color = COLORS[name]
            ax.plot([row["trial"] for row in trials], [row[key] for row in trials],
                    "o-", ms=3, lw=1, color=color, label=LABELS[name])
            ax.axhline(history[key], c=color, ls=":", lw=1)
        ax.set(ylabel=title, xticks=range(1, 7))
        ax.grid(axis="y", color="0.92", lw=.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Assignment 6 trial")
    save(fig, "gpu_timing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("core", "expanded", "subset", "original-subset", "assignment5", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    inputs, predictions = read_predictions(args.core, "bond-sweep",
                                           input_name="bond_sweep", output_name="bond_sweep")
    si = silicon_rows(inputs, predictions)
    inputs, predictions = read_predictions(args.expanded, "disagreement",
                                           input_name="expanded", output_name="expanded")
    expanded = dft_rows(inputs, predictions, args.subset)
    original_frames = read_json(args.original_subset)["records"]
    if len(expanded) != 200 or len(original_frames) != 24 or (
            read_json(args.subset)["records"][:24] != original_frames):
        raise ValueError("Expected the exact original 24 frames nested within 200 frames")
    baseline_inputs, baseline_predictions = read_predictions(args.assignment5, "benchmark")
    historical = dft_rows(baseline_inputs, baseline_predictions, args.original_subset)
    trial_rows, timing_summary = timing(args.core, args.assignment5)

    stats, quartile_rows, blind_spots = [], [], []
    cohorts = {"expanded-200": expanded, "nested-24": expanded[:24], "historical-a5-24": historical}
    for cohort, rows in cohorts.items():
        stats.extend(correlations(rows, cohort))
        summaries, blind = quartiles(rows, cohort)
        quartile_rows.extend(summaries)
        blind_spots.extend(blind)

    outputs = {
        "silicon_bond_sweep": si, "mptrj_200": expanded, "mptrj_nested_24": expanded[:24],
        "mptrj_historical_24": historical, "correlations": stats, "disagreement_quartiles": quartile_rows,
        "high_error_low_disagreement": blind_spots, "gpu_trials": trial_rows, "gpu_variation": timing_summary,
    }
    for name, rows in outputs.items():
        if not rows:
            # An empty blind-spot table is a valid result.
            fields = ["cohort", *expanded[0], "top_quartile_chgnet", "top_quartile_mace"]
            (args.output / f"{name}.csv").write_text(",".join(fields) + "\n")
        else:
            write_csv(args.output / f"{name}.csv", rows)
    make_figures(args.output, si, expanded, [row for row in blind_spots if row["cohort"] == "expanded-200"],
                 [row for row in stats if row["cohort"] == "expanded-200"], trial_rows)
    write_json(args.output / "analysis_metadata.json", {
        "command": sys.argv, "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
        "bootstrap": {"seed": 42, "resamples": 2000, "unit": "paired material rows"},
        "input_artifacts": {str(path): sha256_file(path) for path in (
            args.subset, args.original_subset, args.core / "artifact_checksums.sha256",
            args.expanded / "artifact_checksums.sha256",
        )},
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "cases": {name: len(rows) for name, rows in cohorts.items()},
        "silicon_cases": len(si), "new_paired_gpu_trials": len(trial_rows) // 2 - 1,
    })
    print(f"Analyzed {len(si)} silicon cases, {len(expanded)} MPtrj frames, and six paired GPU trials")


if __name__ == "__main__":
    main()
