"""Generate the exact ordered structures consumed by both potentials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from make_subset import sha256_file

PERTURBATION_SEEDS = (42, 43, 44, 45, 46)
DISPLACEMENTS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
FORCE_STEP = 0.005
STRAIN_STEP = 0.001


def as_ase_atoms(structure: Structure):
    if not structure.is_ordered or not all(structure.lattice.pbc) or not len(structure):
        raise ValueError("Expected a nonempty, ordered, fully periodic crystal")
    atoms = AseAtomsAdaptor.get_atoms(structure)
    checks = (
        np.array_equal(atoms.numbers, structure.atomic_numbers),
        np.array_equal(atoms.pbc, structure.lattice.pbc),
        np.allclose(atoms.cell.array, structure.lattice.matrix, rtol=0, atol=1e-12),
        np.allclose(atoms.positions, structure.cart_coords, rtol=0, atol=1e-12),
    )
    if not all(checks):
        raise ValueError("ASE conversion changed atomic numbers/order, PBC, cell or positions")
    return atoms


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    path.with_suffix(".tmp").replace(path)


def silicon() -> Structure:
    return Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])


def smoke_cases(structure: Structure) -> dict[str, Structure]:
    shifted = structure.copy()
    shifted.translate_sites(range(len(shifted)), [0.13, -0.11, 0.07],
                            frac_coords=False, to_unit_cell=False)
    cases = {"silicon": structure, "translated": shifted}
    for suffix, sign in (("plus", 1), ("minus", -1)):
        displaced = structure.copy()
        displaced.translate_sites([0], [sign * FORCE_STEP, 0, 0],
                                  frac_coords=False, to_unit_cell=False)
        cases[f"force_{suffix}"] = displaced
    for name, scale in (("strain_center", 1.02), ("strain_plus", 1.02 + STRAIN_STEP),
                        ("strain_minus", 1.02 - STRAIN_STEP)):
        cases[name] = Structure(Lattice(scale * structure.lattice.matrix),
                                structure.species, structure.frac_coords)
    return cases


def perturbation_cases(structure: Structure) -> list[dict]:
    records = [{"id": "pristine", "seed": None, "rms_displacement_angstrom": 0.0,
                "structure": structure.as_dict()}]
    for seed in PERTURBATION_SEEDS:
        direction = np.random.default_rng(seed).normal(size=(len(structure), 3))
        direction -= direction.mean(axis=0)
        direction /= np.sqrt(np.mean(np.sum(direction**2, axis=1)))
        for magnitude in DISPLACEMENTS:
            displaced = Structure(structure.lattice, structure.species,
                                  structure.cart_coords + magnitude * direction,
                                  coords_are_cartesian=True)
            records.append({"id": f"seed-{seed}-{magnitude:.3f}", "seed": seed,
                            "rms_displacement_angstrom": magnitude,
                            "structure": displaced.as_dict()})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    smoke = Structure.from_dict(json.loads(args.smoke.read_text())["structure"])
    subset = json.loads(args.subset.read_text())
    benchmark = [
        {"id": f"{row['material_id']}/{row['frame_id']}", "structure": row["structure"]}
        for row in subset["records"]
    ]
    write_json(args.out_dir / "smoke.json", {
        "source_sha256": sha256_file(args.smoke),
        "records": [{"id": name, "structure": structure.as_dict()}
                    for name, structure in smoke_cases(smoke).items()],
    })
    write_json(args.out_dir / "benchmark.json", {
        "source_sha256": sha256_file(args.subset), "records": benchmark,
    })
    write_json(args.out_dir / "perturbation.json", {"records": perturbation_cases(silicon())})


if __name__ == "__main__":
    main()
