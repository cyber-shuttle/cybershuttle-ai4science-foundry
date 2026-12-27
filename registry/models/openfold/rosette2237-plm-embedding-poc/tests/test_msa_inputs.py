"""MSA depth interface (prepare_inputs.py): the rewritten MSA must be exactly what OpenFold would build itself."""
import os
import tempfile
import unittest
from pathlib import Path

import context  # noqa: F401
import numpy as np
from openfold.data import data_pipeline, parsers

from prepare_inputs import (DEPTHS, dedup_msa, depth_subsets, eligible_training_pool, sample_training_chains,
                            to_a3m)

QUERY = "MKTAYIAKQR"
# Two alignment files as OpenProteinSet ships them: the query first in each, lowercase = insertions,
# duplicates within and across files (identical once insertions are removed).
UNIREF = f""">query
{QUERY}
>UniRef90_A1 desc
MKTAYIAKQK
>UniRef90_A2
MKT-YIAKQR
>UniRef90_A3 duplicate of A1 with an insertion
MKTaaAYIAKQK
"""
BFD = f""">query
{QUERY}
>bfd_B1
MRTAYIAKQR
>bfd_B2 duplicate of UniRef90_A2
MKT-YIAKQR
>bfd_B3
--TAYIgAKQR
"""


def openfold_msa_features(aln_dir):
    """What OpenFold's data pipeline makes of an alignment directory (os.listdir order, deduplication)."""
    msas = [parsers.parse_a3m((aln_dir / f).read_text()) for f in os.listdir(aln_dir) if f.endswith(".a3m")]
    return data_pipeline.make_msa_features(msas)


class DedupMatchesOpenFold(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.aln = Path(self.tmp.name) / "aln"
        self.aln.mkdir()
        (self.aln / "uniref90_hits.a3m").write_text(UNIREF)
        (self.aln / "bfd_uniclust_hits.a3m").write_text(BFD)
        (self.aln / "pdb70_hits.hhr").write_text("not an MSA\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_rewritten_full_msa_gives_identical_features(self):
        entries = dedup_msa(self.aln, QUERY)
        out = Path(self.tmp.name) / "rewritten"
        out.mkdir()
        (out / "msa.a3m").write_text(to_a3m(entries))
        ref, ours = openfold_msa_features(self.aln), openfold_msa_features(out)
        self.assertEqual(int(ours["num_alignments"][0]), len(entries))
        self.assertEqual(int(ref["num_alignments"][0]), int(ours["num_alignments"][0]))
        np.testing.assert_array_equal(ref["msa"], ours["msa"])
        np.testing.assert_array_equal(ref["deletion_matrix_int"], ours["deletion_matrix_int"])

    def test_duplicates_removed_and_insertions_kept(self):
        entries = dedup_msa(self.aln, QUERY)
        stripped = [raw.translate(str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")) for _, raw in entries]
        self.assertEqual(len(stripped), len(set(stripped)))
        self.assertEqual(len(entries), 5)  # query, A1, A2, B1, B3: A3, B2 and the second query are duplicates
        self.assertTrue(any(c.islower() for _, raw in entries for c in raw), "insertion columns were dropped")

    def test_query_must_come_first(self):
        with self.assertRaises(ValueError):
            dedup_msa(self.aln, "MKTAYIAKQX")

    def test_stockholm_files_are_rejected(self):
        (self.aln / "mgnify_hits.sto").write_text("# STOCKHOLM 1.0\n//\n")
        with self.assertRaises(ValueError):
            dedup_msa(self.aln, QUERY)


class DepthSubsets(unittest.TestCase):
    def test_nested_query_first_and_sized(self):
        subsets = depth_subsets(100)
        previous = {0}
        for n in DEPTHS:
            keep = subsets[n]
            self.assertEqual(keep[0], 0)
            self.assertEqual(keep, sorted(keep))
            self.assertEqual(len(keep), min(n, 100))
            self.assertTrue(previous <= set(keep), f"n={n} does not contain the smaller subset")
            previous = set(keep)

    def test_small_msa_keeps_everything_and_seed_is_fixed(self):
        self.assertEqual(depth_subsets(3)[256], [0, 1, 2])
        self.assertEqual(depth_subsets(500), depth_subsets(500))
        self.assertNotEqual(depth_subsets(500, seed=1)[8], depth_subsets(500, seed=0)[8])


class AdapterTrainingPool(unittest.TestCase):
    def test_selection_rules(self):
        ok = "A" * 60
        records = [
            ("1abc_A", "mol:protein", ok),                 # kept
            ("1abc_B", "mol:protein", "C" * 60),           # same entry as 1abc_A: one chain per entry
            ("2abc_A", "mol:na", "G" * 60),                # not protein
            ("3abc_A", "mol:protein", "D" * 60),           # released after the cutoff
            ("4abc_A", "mol:protein", "E" * 40),           # too short
            ("5abc_A", "mol:protein", "F" * 59 + "X"),     # non-standard residue
            ("6abc_A", "mol:protein", "H" * 60),           # identical to a test sequence
            ("7abc_A", "mol:protein", "I" * 60),           # entry of a test chain
            ("8abc_A", "mol:protein", ok),                 # duplicate sequence of 1abc_A
            ("9abc_A", "mol:protein", "K" * 600),          # kept (upper length bound is inclusive)
        ]
        dates = {p: "2020-01-01" for p in ("1abc", "2abc", "4abc", "5abc", "6abc", "7abc", "8abc", "9abc")}
        dates["3abc"] = "2021-09-01"
        pool = eligible_training_pool(records, dates, "2021-08-18", test_seqs={"H" * 60}, test_pdbs={"7abc"})
        self.assertEqual([c for c, _, _ in pool], ["1abc_A", "9abc_A"])

    def test_sampling_is_seeded_and_ordered(self):
        pool = [(f"{i:04d}_A", "A", "2020-01-01") for i in range(50)]
        a, b = sample_training_chains(pool, n=10), sample_training_chains(pool, n=10)
        self.assertEqual(a, b)
        self.assertEqual(a, sorted(a))
        self.assertEqual(len(set(a)), 10)


if __name__ == "__main__":
    unittest.main()
