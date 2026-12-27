"""Embedding interface and adapters (poc_adapters.py, embed.py): file format OpenFold loads, split, ridge, fidelity."""
import tempfile
import unittest
from pathlib import Path

import context  # noqa: F401
import torch
from openfold.data.data_pipeline import DataPipeline

from embed import ESM1B_MAX_RESIDUES, batches, read_fasta
from poc_adapters import (ESM1B_DIM, embedding_path, fidelity, load_soloseq_embedding, normal_equations, ridge_apply,
                          ridge_solve, save_soloseq_embedding, validation_mask)


class EmbeddingFile(unittest.TestCase):
    def test_openfold_reads_what_we_write(self):
        emb = torch.randn(7, ESM1B_DIM)
        with tempfile.TemporaryDirectory() as tmp:
            path = embedding_path(Path(tmp), "esm1b", "1abc_A")
            save_soloseq_embedding(path, "1abc_A", emb)
            self.assertEqual(path, Path(tmp) / "emb" / "esm1b" / "1abc_A" / "1abc_A.pt")
            # the exact function run_pretrained_openfold.py uses in SoloSeq (seqemb) mode
            feats = DataPipeline._process_seqemb_features(None, str(path.parent))
            torch.testing.assert_close(feats["seq_embedding"], emb)
            torch.testing.assert_close(load_soloseq_embedding(path), emb)

    def test_rejects_wrong_width_and_non_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_soloseq_embedding(Path(tmp) / "a.pt", "a", torch.zeros(5, 480))
            bad = torch.zeros(5, ESM1B_DIM)
            bad[2, 3] = float("nan")
            with self.assertRaises(ValueError):
                save_soloseq_embedding(Path(tmp) / "b.pt", "b", bad)


class Split(unittest.TestCase):
    def test_whole_chains_one_fifth_deterministic(self):
        lengths = torch.randint(5, 50, (100,), generator=torch.Generator().manual_seed(1))
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)])
        val = validation_mask(offsets)
        self.assertEqual(len(val), int(offsets[-1]))
        chains = [bool(val[offsets[i]]) for i in range(100)]
        for i in range(100):  # no chain is split between training and validation
            self.assertTrue(bool((val[offsets[i] : offsets[i + 1]] == chains[i]).all()))
        self.assertEqual(sum(chains), 20)
        self.assertTrue(torch.equal(val, validation_mask(offsets)))


class Ridge(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.X = torch.randn(1000, 6, generator=g, dtype=torch.float64)
        self.W = torch.randn(6, 3, generator=g, dtype=torch.float64)
        self.b = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        self.Y = self.X @ self.W + self.b

    def test_chunked_normal_equations_equal_unchunked(self):
        G1, C1 = normal_equations(self.X, self.Y, "cpu", chunk=97)
        G2, C2 = normal_equations(self.X, self.Y, "cpu", chunk=10_000)
        torch.testing.assert_close(G1, G2)
        torch.testing.assert_close(C1, C2)

    def test_recovers_linear_map_with_bias(self):
        W = ridge_solve(*normal_equations(self.X, self.Y, "cpu"), alpha=1e-12)
        torch.testing.assert_close(W[:-1], self.W, atol=1e-6, rtol=0)
        torch.testing.assert_close(W[-1], self.b, atol=1e-6, rtol=0)
        torch.testing.assert_close(ridge_apply(W, self.X), self.Y.float(), atol=1e-4, rtol=0)

    def test_bias_is_not_penalized(self):
        W = ridge_solve(*normal_equations(self.X, self.Y, "cpu"), alpha=1e9)
        self.assertLess(float(W[:-1].abs().max()), 1e-5)            # weights shrink to zero ...
        torch.testing.assert_close(W[-1], self.Y.mean(0), atol=1e-3, rtol=0)  # ... the bias predicts the mean


class Fidelity(unittest.TestCase):
    def test_perfect_and_mean_predictions(self):
        Y = torch.randn(200, 8, generator=torch.Generator().manual_seed(2))
        perfect = fidelity(Y, Y)
        self.assertAlmostEqual(perfect["r2"], 1.0, places=6)
        self.assertAlmostEqual(perfect["mean_cosine"], 1.0, places=5)
        self.assertAlmostEqual(fidelity(Y.mean(0).expand_as(Y), Y)["r2"], 0.0, places=5)


class EmbedBatching(unittest.TestCase):
    def test_every_sequence_once_within_budget(self):
        items = [(f"s{i}", "A" * n) for i, n in enumerate([5, 300, 40, 1000, 7, 120, 2000, 64])]
        out = list(batches(items, toks_per_batch=1024))
        seen = [label for b in out for label, _ in b]
        self.assertEqual(sorted(seen), sorted(label for label, _ in items))
        for b in out:
            longest = max(len(s) for _, s in b) + 2
            self.assertTrue(len(b) == 1 or longest * len(b) <= 1024)
        lengths = [len(s) for b in out for _, s in b]
        self.assertEqual(lengths, sorted(lengths))

    def test_read_two_line_fasta(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.fasta"
            p.write_text(">1abc_A some description\nMKT\n>2abc_B\nAAA\n")
            self.assertEqual(read_fasta([p]), [("1abc_A", "MKT"), ("2abc_B", "AAA")])

    def test_esm1b_limit(self):
        self.assertEqual(ESM1B_MAX_RESIDUES, 1022)


if __name__ == "__main__":
    unittest.main()
