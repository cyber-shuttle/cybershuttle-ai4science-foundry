"""Prepare identical silicon sweep and MPtrj inputs for both adapters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from make_subset import sha256_file
from unified_inputs import write_json

FINAL_DISTANCE = 1.6
STEP = 0.05
GEOMETRY_TOLERANCE = 1e-8


def distances(structure: Structure) -> tuple[np.ndarray, float]:
    # Include self images in the global minimum for a complete PBC check.
    matrix = structure.distance_matrix.copy()
    _, _, _, lengths = structure.get_neighbor_list(float(matrix.max()) + GEOMETRY_TOLERANCE)
    if not len(lengths):
        raise ValueError("No periodic neighbors found")
    return matrix, float(lengths.min())


def bond_sweep(pristine: Structure) -> dict:
    if len(pristine) != 8 or set(pristine.atomic_numbers) != {14} or not all(pristine.lattice.pbc):
        raise ValueError("Expected the pristine eight-site fully periodic silicon cell")
    matrix, minimum = distances(pristine)
    pairs = np.column_stack(np.triu_indices(len(pristine), k=1))
    tied = np.isclose(matrix[pairs[:, 0], pairs[:, 1]], minimum, rtol=0, atol=GEOMETRY_TOLERANCE)
    i, j = (int(site) for site in pairs[tied][0])
    first, second = pristine.frac_coords[[i, j]]
    start, image = pristine.lattice.get_distance_and_image(first, second)

    if not np.isclose(start, 2.351, atol=0.002, rtol=0):
        raise ValueError(f"Unexpected pristine Si–Si distance: {start}")

    displacement = pristine.lattice.get_cartesian_coords(second + image - first)
    unit_vector = displacement / start
    targets = np.linspace(start, FINAL_DISTANCE, round((start - FINAL_DISTANCE) / STEP) + 1)
    records = []

    for index, target in enumerate(targets):
        structure = pristine.copy()
        # Move the two sites symmetrically along the selected image bond.
        shift = 0.5 * (start - target) * unit_vector
        structure.translate_sites(i, shift, frac_coords=False, to_unit_cell=False)
        structure.translate_sites(j, -shift, frac_coords=False, to_unit_cell=False)
        matrix, minimum = distances(structure)
        actual = float(matrix[i, j])
        image_distance = float(structure.get_distance(i, j, jimage=image))
        if not all(np.isclose(value, target, atol=GEOMETRY_TOLERANCE, rtol=0)
                   for value in (actual, image_distance, minimum)):
            raise ValueError(f"Target {target} Å, selected PBC pair {actual} Å, "
                             f"fixed image {image_distance} Å, cell minimum {minimum} Å")
        records.append({
            "id": f"si-{index:02d}", "target_angstrom": float(target),
            "pair_distance_angstrom": actual, "min_distance_angstrom": minimum,
            "structure": structure.as_dict(),
        })
    return {
        "site_indices": [i, j], "second_site_image": image.tolist(),
        "movement": "symmetric about the original minimum-image bond midpoint",
        "geometry_tolerance_angstrom": GEOMETRY_TOLERANCE,
        "records": records,
    }


def prepare_benchmark(path: Path) -> dict:
    records = json.loads(path.read_text())["records"]
    if len({row["material_id"] for row in records}) != len(records):
        raise ValueError("Expected distinct materials")
    return {
        "source_sha256": sha256_file(path),
        "records": [{"id": f"{row['material_id']}/{row['frame_id']}",
                     "structure": row["structure"]} for row in records],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bond-sweep", "benchmark"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "bond-sweep":
        original = json.loads(args.source.read_text())["records"][0]
        if original["id"] != "pristine":
            raise ValueError("Expected the Assignment 5 pristine perturbation reference")
        payload = bond_sweep(Structure.from_dict(original["structure"]))
        payload["source_sha256"] = sha256_file(args.source)
    else:
        payload = prepare_benchmark(args.source)
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
