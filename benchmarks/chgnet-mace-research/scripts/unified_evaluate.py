"""Evaluate matched predictions and plot the measured silicon response."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from make_subset import sha256_file
from metrics import average_errors, convert_stress_kbar_to_gpa

MODELS = ("chgnet", "mace")


def read_json(path):
    return json.loads(path.read_text())


def read_predictions(run, mode, *, input_name=None, output_name=None):
    input_path = run / "inputs" / f"{input_name or mode}.json"
    inputs = read_json(input_path)
    digest = sha256_file(input_path)
    ids = [case["id"] for case in inputs["records"]]
    results = {}
    for model in MODELS:
        result = read_json(run / model / f"{output_name or mode}.json")
        if (result["model"], result["mode"], result["input_sha256"]) != (model, mode, digest):
            raise ValueError(f"Incompatible run metadata for {model}/{mode}")
        if [row["id"] for row in result["rows"]] != ids or len(set(ids)) != len(ids):
            raise ValueError(f"Incompatible case IDs or ordering for {model}/{mode}")
        results[model] = result
    return inputs, results


def dft_errors(prediction, reference, *, compatible_energy):
    force = np.asarray(prediction["forces_ev_per_angstrom"])
    label_force = np.asarray(reference["force"])
    if force.shape != label_force.shape:
        raise ValueError(f"Mismatched force shapes: {force.shape}, {label_force.shape}")
    errors = {
        "force_mev_per_angstrom": (1000 * np.abs(force - label_force)).ravel().tolist(),
        "stress_gpa": np.abs(np.asarray(prediction["stress_gpa"])
                             - convert_stress_kbar_to_gpa(reference["stress"])).ravel().tolist(),
    }
    if compatible_energy:
        errors["energy_mev_per_atom"] = [1000 * abs(prediction["energy_per_atom"]
                                                    - reference["energy_per_atom"])]
    return errors


def successful_rows(result):
    return {row["id"]: row for row in result["rows"] if "error" not in row}


def benchmark(inputs, results, subset_path):
    if inputs["source_sha256"] != sha256_file(subset_path):
        raise ValueError("DFT reference subset checksum mismatch")
    subset = read_json(subset_path)
    references = {f"{row['material_id']}/{row['frame_id']}": row["reference"]
                  for row in subset["records"]}
    valid = {name: successful_rows(result) for name, result in results.items()}
    paired = [case_id for case_id in references if all(case_id in valid[name] for name in MODELS)]
    summary = {}
    for name, rows in valid.items():
        errors = average_errors([dft_errors(rows[case_id]["prediction"], references[case_id],
                                             compatible_energy=name == "chgnet")
                                 for case_id in paired])
        del errors["magmom_mu_b"]
        times = [1000 * np.median(rows[case_id]["seconds"]) for case_id in paired]
        summary[name] = {
            "requested": len(references), "successful": len(rows),
            "failed": len(references) - len(rows), "success_rate": len(rows) / len(references),
            "mae": errors,
            "median_inference_ms": float(np.median(times)) if times else None,
            "p90_inference_ms": float(np.percentile(times, 90)) if times else None,
            "initialization_seconds": results[name]["initialization_seconds"],
            "torch_gpu_memory_bytes": results[name]["torch_gpu_memory_bytes"],
        }
    fields = ("gpu", "device", "cuda_build", "cpu_threads")
    if any(results["chgnet"][key] != results["mace"][key] for key in fields):
        raise ValueError("Models did not run with comparable hardware settings")
    return {"subset_sha256": inputs["source_sha256"], "paired_case_ids": paired,
            "hardware": {key: results["chgnet"][key] for key in fields},
            "models": summary}


def perturbations(inputs, results):
    valid = {name: successful_rows(result) for name, result in results.items()}
    baselines = {
        name: rows.get("pristine", {}).get("prediction", {}).get("energy_per_atom")
        for name, rows in valid.items()
    }
    details = []
    for case in inputs["records"]:
        case_id = case["id"]
        row = {key: case[key] for key in ("id", "seed", "rms_displacement_angstrom")}
        forces = {}
        for name in MODELS:
            prediction = valid[name].get(case_id, {}).get("prediction")
            row[f"{name}_success"] = prediction is not None
            row[f"{name}_delta_energy_mev_per_atom"] = None
            row[f"{name}_mean_force_ev_per_angstrom"] = None
            if prediction is not None:
                forces[name] = np.asarray(prediction["forces_ev_per_angstrom"])
                if baselines[name] is not None:
                    row[f"{name}_delta_energy_mev_per_atom"] = 1000 * (
                        prediction["energy_per_atom"] - baselines[name])
                row[f"{name}_mean_force_ev_per_angstrom"] = float(
                    np.linalg.norm(forces[name], axis=1).mean())
        row["mean_force_disagreement_ev_per_angstrom"] = (
            float(np.linalg.norm(forces["chgnet"] - forces["mace"], axis=1).mean())
            if len(forces) == 2 else None)
        details.append(row)
    return details


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = Counter(row["rms_displacement_angstrom"] for row in rows)
    colors = {"chgnet": "#21599A", "mace": "#C45216", "paired": "#5C3D86"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True, layout="constrained")
    panels = (
        ("Relative energy (meV/atom)", [(f"{name}_delta_energy_mev_per_atom", name) for name in MODELS]),
        ("Mean atomic force (eV/Å)", [(f"{name}_mean_force_ev_per_angstrom", name) for name in MODELS]),
        ("Mean force disagreement (eV/Å)", [("mean_force_disagreement_ev_per_angstrom", "paired")]),
    )
    labels = {"chgnet": "CHGNet", "mace": "MACE-MP", "paired": "CHGNet vs. MACE-MP"}
    for axis, (ylabel, series) in zip(axes, panels, strict=True):
        for key, name in series:
            grouped = defaultdict(list)
            for row in rows:
                if row[key] is not None:
                    grouped[row["rms_displacement_angstrom"]].append(row[key])
            magnitudes = sorted(counts)
            values = [grouped[magnitude] for magnitude in magnitudes]
            means = [np.mean(group) if group else np.nan for group in values]
            mins = [min(group) if group else np.nan for group in values]
            maxs = [max(group) if group else np.nan for group in values]
            axis.plot(magnitudes, means, "o-", color=colors[name], ms=3.5, label=labels[name])
            axis.fill_between(magnitudes, mins, maxs, color=colors[name], alpha=0.16, linewidth=0)
        axis.set(xlabel="RMS displacement (Å)", ylabel=ylabel, xticks=(0, 0.1, 0.2, 0.3))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="0.9", linewidth=0.6)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Silicon displacement response · Seed mean and range · No DFT labels", fontsize=11)
    fig.savefig(output / "silicon_response.pdf")
    fig.savefig(output / "silicon_response.png", dpi=250)
    plt.close(fig)


def table(summary):
    lines = ["| Model | Success | Force MAE (meV/Å) | Stress MAE (GPa) | Energy MAE (meV/atom) "
             "| Init (s) | Median / P90 (ms) | Peak allocated (MiB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def format_value(value):
        return "—" if value is None else f"{value:.3f}"

    for name, row in summary["models"].items():
        errors = [format_value(row["mae"][key]["mae"]) for key in
                  ("force_mev_per_angstrom", "stress_gpa", "energy_mev_per_atom")]
        timing = " / ".join(format_value(row[key]) for key in ("median_inference_ms", "p90_inference_ms"))
        memory = row["torch_gpu_memory_bytes"]
        peak = format_value(memory["peak_allocated"] / 2**20 if memory else None)
        lines.append(f"| {name} | {row['successful']}/{row['requested']} | {' | '.join(errors)} | "
                     f"{row['initialization_seconds']:.3f} | {timing} | {peak} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--subset", type=Path, default=Path("inputs/mptrj_subset.json"))
    args = parser.parse_args()
    _, smoke = read_predictions(args.run, "smoke")
    if any(not result["checks"] or not all(check["pass"] for check in result["checks"].values())
           for result in smoke.values()):
        raise ValueError("Both models must pass smoke validation for DFT comparison")
    inputs, results = read_predictions(args.run, "benchmark")
    summary = benchmark(inputs, results, args.subset)
    (args.run / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.run / "comparison.md").write_text(table(summary))
    inputs, results = read_predictions(args.run, "perturbation")
    rows = perturbations(inputs, results)
    with (args.run / "perturbation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.run)
    print(table(summary))


if __name__ == "__main__":
    main()
