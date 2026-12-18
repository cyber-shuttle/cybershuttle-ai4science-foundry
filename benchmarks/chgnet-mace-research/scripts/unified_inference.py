"""Run one pretrained potential with the common E/F/stress output contract."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from ase.units import GPa
from pymatgen.core import Structure

from make_subset import sha256_file
from unified_inputs import FORCE_STEP, as_ase_atoms, write_json

CHGNET_CHECKPOINT = "chgnet_0.3.0_e29f68s314m37.pth.tar"
MACE_CHECKPOINT = "2023-12-03-mace-128-L1_epoch-199.model"


def checked_array(value, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite shape {shape}, got {array.shape}")
    return array


def normalize(energy, forces, stress, count: int, *, energy_is_total: bool,
              stress_is_ev_per_angstrom3: bool) -> dict:
    energy = float(checked_array(energy, ()))
    stress = checked_array(stress, (3, 3))
    if not np.allclose(stress, stress.T, rtol=1e-5, atol=1e-7 if stress_is_ev_per_angstrom3 else 1e-5):
        raise ValueError("Expected a symmetric Cartesian stress tensor")
    return {
        "energy_ev": energy if energy_is_total else energy * count,
        "energy_per_atom": energy / count if energy_is_total else energy,
        "forces_ev_per_angstrom": checked_array(forces, (count, 3)).tolist(),
        "stress_gpa": (stress / GPa if stress_is_ev_per_angstrom3 else stress).tolist(),
    }


def load_adapter(name: str, device: str, checkpoint: Path | None):
    if name == "chgnet":
        import chgnet
        from chgnet.model.model import CHGNet

        checkpoint = Path(chgnet.__file__).parent / "pretrained" / "0.3.0" / CHGNET_CHECKPOINT
        model = CHGNet.load(model_name="0.3.0", use_device=device)

        def predict(structure):
            raw = model.predict_structure(structure, task="efs")
            return normalize(np.asarray(raw["e"]).item(), raw["f"], raw["s"], len(structure),
                             energy_is_total=False, stress_is_ev_per_angstrom3=False)
    else:
        from mace.calculators import MACECalculator

        if checkpoint is None or checkpoint.name != MACE_CHECKPOINT or not checkpoint.is_file():
            raise ValueError(f"Pass the official MACE-MP-0 medium file ({MACE_CHECKPOINT})")
        model = MACECalculator(model_paths=str(checkpoint), device=device, default_dtype="float32")

        def predict(structure):
            atoms = as_ase_atoms(structure)
            model.reset()
            atoms.calc = model
            energy = atoms.get_potential_energy()
            return normalize(energy, atoms.get_forces(), atoms.get_stress(voigt=False), len(atoms),
                             energy_is_total=True, stress_is_ev_per_angstrom3=True)

    return predict, checkpoint


def smoke_validation(rows: list[dict], structures: dict[str, Structure]) -> dict:
    predictions = {row["id"]: row["prediction"] for row in rows}
    base = predictions["silicon"]

    def derivative(plus, minus, step):
        return (predictions[plus]["energy_ev"] - predictions[minus]["energy_ev"]) / step

    force = base["forces_ev_per_angstrom"][0][0]
    numeric_force = -derivative("force_plus", "force_minus", 2 * FORCE_STEP)
    stress = float(np.trace(predictions["strain_center"]["stress_gpa"]) / 3)
    delta_volume = structures["strain_plus"].volume - structures["strain_minus"].volume
    numeric_stress = derivative("strain_plus", "strain_minus", delta_volume) / GPa
    checks = {
        "finite_shapes_and_conversion": {"pass": True, "structures": len(rows),
                                         "properties": ["energy", "forces", "stress"]},
        "translation_ev_per_atom": {"observed": abs(base["energy_per_atom"]
                                                   - predictions["translated"]["energy_per_atom"]),
                                    "tolerance": 0.001},
        "net_force_ev_per_angstrom": {
            "observed": float(np.linalg.norm(np.sum(base["forces_ev_per_angstrom"], axis=0))),
            "tolerance": 0.1,
        },
        "force_derivative_ev_per_angstrom": {
            "analytic": force, "central_difference": numeric_force,
            "observed": abs(force - numeric_force),
            "tolerance": 0.15 + 0.05 * max(abs(force), abs(numeric_force)),
        },
        "stress_derivative_gpa": {
            "analytic": stress, "central_difference": numeric_stress,
            "observed": abs(stress - numeric_stress), "tolerance": 0.5 + 0.05 * abs(stress),
        },
    }
    for check in checks.values():
        if "observed" in check:
            check["pass"] = check["observed"] < check["tolerance"]
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("chgnet", "mace"))
    parser.add_argument("mode", choices=("smoke", "benchmark", "perturbation", "bond-sweep", "disagreement"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    synchronize = torch.cuda.synchronize if cuda else lambda: None
    payload = json.loads(args.input.read_text())
    structures = {row["id"]: Structure.from_dict(row["structure"]) for row in payload["records"]}
    if not structures or len(structures) != len(payload["records"]):
        raise ValueError("Expected nonempty input with unique structure IDs")
    repeats = 3 if args.mode == "benchmark" else 1
    synchronize()
    start = time.perf_counter()
    predict, path = load_adapter(args.model, args.device, args.checkpoint)
    synchronize()
    init_seconds = time.perf_counter() - start
    warmup_ids = list(structures)[:3] if args.mode == "benchmark" else []
    warmup_failures = []
    for case_id in warmup_ids:
        try:
            predict(structures[case_id])
            synchronize()
        except Exception as exc:
            warmup_failures.append({"id": case_id, "error": f"{type(exc).__name__}: {exc}"})
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated() if cuda else None
    rows = []
    for case_id, structure in structures.items():
        row = {"id": case_id, "n_atoms": len(structure), "seconds": []}
        rows.append(row)
        try:
            as_ase_atoms(structure)
            for repeat in range(repeats):
                synchronize()
                start = time.perf_counter()
                prediction = predict(structure)
                synchronize()
                row["seconds"].append(time.perf_counter() - start)
                if repeat == 0:
                    row["prediction"] = prediction
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {case_id} {row['error']}", flush=True)
    failed = sum("error" in row for row in rows)
    output = {
        "model": args.model, "mode": args.mode, "command": sys.argv,
        "input_sha256": sha256_file(args.input), "source_sha256": payload.get("source_sha256"),
        "checkpoint": {"file": str(path), "sha256": sha256_file(path)},
        "energy_reference": "MP2020 corrected DFT" if args.model == "chgnet" else "raw VASP DFT",
        "stress_convention": "tension positive",
        "versions": {name: version(name) for name in ("torch", "ase", "pymatgen", "numpy",
                                                      "chgnet" if args.model == "chgnet" else "mace-torch")},
        "cuda_build": torch.version.cuda, "device": args.device,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "cpu_threads": torch.get_num_threads(), "initialization_seconds": init_seconds,
        "warmup_ids": warmup_ids, "warmup_failures": warmup_failures,
        "repeats": repeats, "successful": len(rows) - failed, "failed": failed,
        "torch_gpu_memory_bytes": {
            "baseline_allocated": baseline,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
        } if cuda else None,
        "rows": rows,
    }
    checks = smoke_validation(rows, structures) if args.mode == "smoke" and not failed else {}
    output["checks"] = checks
    write_json(args.output, output)
    print(f"{args.model}/{args.mode} {output['successful']}/{len(rows)} successful")
    if checks:
        print(json.dumps(checks, indent=2))
    if failed or warmup_failures or not all(check["pass"] for check in checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
