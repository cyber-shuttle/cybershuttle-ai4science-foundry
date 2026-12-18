import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from potential_comparison_analysis import D, correlations, error_key, mean_force_difference, quartiles, timing_row
from potential_comparison_inputs import bond_sweep
from unified_inputs import silicon


@pytest.mark.parametrize("wrap_across_cell", [False, True])
def test_sweep_uses_minimum_image_and_preserves_other_atoms(wrap_across_cell):
    pristine = silicon()
    if wrap_across_cell:
        pristine.translate_sites(1, [1, 0, 0], to_unit_cell=False)
    sweep = bond_sweep(pristine)
    i, j = sweep["site_indices"]
    assert any(sweep["second_site_image"]) == wrap_across_cell
    assert len(sweep["records"]) == 16
    fixed = sorted(set(range(len(pristine))) - {i, j})
    for row in sweep["records"]:
        structure = Structure.from_dict(row["structure"])
        assert structure.species == pristine.species
        np.testing.assert_array_equal(structure.lattice.matrix, pristine.lattice.matrix)
        np.testing.assert_allclose(structure.cart_coords[fixed], pristine.cart_coords[fixed])
        np.testing.assert_allclose(structure.cart_coords[[i, j]].mean(axis=0),
                                   pristine.cart_coords[[i, j]].mean(axis=0))
        assert structure.get_distance(i, j) == pytest.approx(row["target_angstrom"], abs=1e-8)
        assert row["min_distance_angstrom"] == pytest.approx(row["target_angstrom"], abs=1e-8)
    assert sweep["records"][-1]["pair_distance_angstrom"] == pytest.approx(1.6)


def test_force_metric_averages_atom_vector_norms_with_shape_guard():
    a = [[3, 4, 0], [0, 0, 1]]
    assert mean_force_difference(a, np.zeros((2, 3))) == 3
    for invalid in ([[0, 0, 0]], [[0, 0, 0], [float("nan"), 0, 0]], []):
        with pytest.raises(ValueError, match="finite nonempty"):
            mean_force_difference(a, invalid)


def test_quartiles_and_rank_correlations_detect_shared_high_error():
    rows = [{"material_id": f"mp-{i}", D: i, error_key("chgnet"): 7 - i,
             error_key("mace"): i} for i in range(8)]
    summaries, blind = quartiles(rows, "example")
    assert [row["n"] for row in summaries] == [2, 2, 2, 2]
    assert [row["material_id"] for row in blind] == ["mp-0", "mp-1"]
    assert all(row["top_quartile_chgnet"] and not row["top_quartile_mace"] for row in blind)
    assert summaries[0]["chgnet_median_error"] == 6.5
    stats = correlations(rows, "example")
    assert [row["estimate"] for row in stats] == pytest.approx([-1, -1, 1, 1])


def test_constant_disagreement_has_undefined_correlations():
    rows = [{"material_id": f"mp-{i}", D: 1.0, error_key("chgnet"): i,
             error_key("mace"): i} for i in range(4)]
    assert all(row["estimate"] is None and row["valid_bootstrap"] == 0
               for row in correlations(rows, "example"))


def test_timing_uses_frame_medians_and_checks_warmup():
    ids = ["first", "second", "third"]
    cases = {"records": [{"id": case} for case in ids]}
    result = {
        "model": "chgnet", "failed": 0, "successful": 3, "warmup_failures": [],
        "repeats": 3, "warmup_ids": ids, "device": "cuda", "gpu": "test GPU",
        "cuda_build": "12.4", "cpu_threads": 4, "initialization_seconds": 2.0,
        "torch_gpu_memory_bytes": {"peak_allocated": 12 * 2**20},
        "rows": [{"prediction": {}, "seconds": row} for row in
                 [[.001, .002, .03], [.004, .006, .07], [.008, .012, .09]]],
    }
    summary = timing_row(cases, result, 1, "mace", "chgnet")
    assert summary["median_ms"] == 6
    assert summary["p90_ms"] == pytest.approx(10.8)
    assert summary["peak_allocated_mib"] == 12
    result["warmup_ids"] = []
    with pytest.raises(ValueError, match="GPU protocol"):
        timing_row(cases, result, 1, "mace", "chgnet")
