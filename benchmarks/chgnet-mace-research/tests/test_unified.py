import sys
from pathlib import Path

import numpy as np
import pytest
from ase.units import GPa
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from unified_evaluate import dft_errors, perturbations
from unified_inference import normalize
from unified_inputs import DISPLACEMENTS, PERTURBATION_SEEDS, as_ase_atoms, perturbation_cases, silicon


def test_ase_conversion_preserves_triclinic_cell_order_and_unwrapped_positions():
    lattice = Lattice.from_parameters(3.1, 4.8, 6.1, 101, 82, 75)
    structure = Structure(lattice, ["O", "Si", "O"], [[-0.2, 0.3, 1.1], [0, 0, 0], [0.4, 0.2, 0]])
    atoms = as_ase_atoms(structure)
    assert atoms.get_chemical_symbols() == ["O", "Si", "O"]
    np.testing.assert_array_equal(atoms.pbc, True)
    np.testing.assert_allclose(atoms.cell.array, lattice.matrix, rtol=0, atol=1e-12)
    np.testing.assert_allclose(atoms.positions, structure.cart_coords, rtol=0, atol=1e-12)
    assert atoms.get_scaled_positions(wrap=False)[0, 0] == pytest.approx(-0.2)


def test_ase_conversion_rejects_partial_periodicity():
    lattice = Lattice(np.eye(3), pbc=(True, True, False))
    with pytest.raises(ValueError, match="fully periodic"):
        as_ase_atoms(Structure(lattice, ["Si"], [[0, 0, 0]]))


def test_output_normalization_preserves_shear_and_per_atom_energy():
    stress = np.array([[1, 5, -4], [5, -2, 3], [-4, 3, 9]])
    forces = np.array([[1, -3, 2], [-1, 3, -2]])
    chgnet = normalize(-5.0, forces, stress, 2, energy_is_total=False,
                       stress_is_ev_per_angstrom3=False)
    mace = normalize(-10.0, forces, stress * GPa, 2, energy_is_total=True,
                     stress_is_ev_per_angstrom3=True)
    assert chgnet["energy_ev"] == mace["energy_ev"] == -10
    assert chgnet["energy_per_atom"] == mace["energy_per_atom"] == -5
    np.testing.assert_allclose(mace["stress_gpa"], chgnet["stress_gpa"])
    np.testing.assert_array_equal(mace["forces_ev_per_angstrom"], forces)


@pytest.mark.parametrize("forces", [[[0, 0, 0]], [[0, 0, 0], [0, np.nan, 0]]])
def test_output_normalization_rejects_invalid_forces(forces):
    with pytest.raises(ValueError, match="Expected finite shape"):
        normalize(-10.0, forces, np.eye(3), 2, energy_is_total=True,
                  stress_is_ev_per_angstrom3=False)


def test_dft_stress_sign_and_incompatible_energy():
    raw = np.array([[10, 15, 0], [15, -20, 0], [0, 0, 30]])
    reference = {"energy_per_atom": -2.0, "force": [[0, 0, 0]], "stress": raw}
    prediction = {"energy_per_atom": -2.02, "forces_ev_per_angstrom": [[0.5, 0, 0]],
                  "stress_gpa": -0.1 * raw}
    errors = dft_errors(prediction, reference, compatible_energy=False)
    assert "energy_mev_per_atom" not in errors
    assert errors["force_mev_per_angstrom"] == [500, 0, 0]
    assert errors["stress_gpa"] == [0] * 9
    compatible = dft_errors(prediction, reference, compatible_energy=True)
    assert compatible["energy_mev_per_atom"] == pytest.approx([20])


def test_perturbations_are_seeded_fixed_cell_with_exact_rms_displacement():
    base = silicon()
    cases = perturbation_cases(base)
    assert cases == perturbation_cases(base)
    assert len(cases) == 1 + len(PERTURBATION_SEEDS) * len(DISPLACEMENTS)
    for case in cases:
        structure = Structure.from_dict(case["structure"])
        delta = structure.cart_coords - base.cart_coords
        assert structure.species == base.species
        np.testing.assert_allclose(structure.lattice.matrix, base.lattice.matrix)
        np.testing.assert_allclose(delta.mean(axis=0), 0, atol=1e-12)
        assert np.sqrt(np.mean(np.sum(delta**2, axis=1))) == pytest.approx(
            case["rms_displacement_angstrom"], abs=1e-12)


def test_perturbation_evaluation_uses_independent_energy_zeros():
    inputs = {"records": [{"id": "pristine", "seed": None, "rms_displacement_angstrom": 0.0},
                          {"id": "shift", "seed": 42, "rms_displacement_angstrom": 0.30}]}
    results = {}
    for name, zero, force in (("chgnet", -5.0, 3.0), ("mace", -50.0, 2.0)):
        results[name] = {"rows": [
            {"id": "pristine", "prediction": {"energy_per_atom": zero,
                                             "forces_ev_per_angstrom": [[0, 0, 0]]}},
            {"id": "shift", "prediction": {"energy_per_atom": zero + 0.25,
                                           "forces_ev_per_angstrom": [[force, 0, 0]]}},
        ]}
    row = perturbations(inputs, results)[1]
    assert row["chgnet_delta_energy_mev_per_atom"] == 250
    assert row["mace_delta_energy_mev_per_atom"] == 250
    assert row["mean_force_disagreement_ev_per_angstrom"] == 1
