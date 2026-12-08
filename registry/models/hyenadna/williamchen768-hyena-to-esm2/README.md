# Can HyenaDNA predict what ESM-2 sees in a protein?

HyenaDNA is a DNA model and ESM-2 is a protein model. This experiment checks whether HyenaDNA's
embedding of a gene's DNA can predict ESM-2's embedding of the protein that gene makes.

Both models stay frozen. A simple linear model (ridge regression) learns the mapping from
HyenaDNA's vector to ESM-2's vector on some genes, then is tested on genes it has never seen.
Related genes always stay on the same side of the split.

## Status
The research is finished as a proof of concept. Everything below was run on 2000 human protein-coding
genes (GENCODE v46), and every log and result file is in `evidence/`.

| Input to the adapter (2000 genes, ESM-2 8M target) | R² | Correct protein found (top-1) |
|---|---|---|
| HyenaDNA embedding | 0.326 | 15.8% |
| Codon frequencies (simple baseline) | 0.370 | 38.1% |
| HyenaDNA + codon frequencies | 0.448 | 49.5% |
| Codon frequencies + shuffled HyenaDNA (control) | 0.354 | 36.4% |
| HyenaDNA, shuffled gene-protein pairs (control) | 0.001 | 0.3% |

Chance for top-1 is about 0.2%. What the numbers say:
- HyenaDNA's vector predicts ESM-2's vector far above chance, so the two models are aligned.
- HyenaDNA alone is not better than counting codons. Added to codon counts, it improves R² by
  +0.078 in 5 of 5 splits (sd 0.007), and the gain grows with more training genes (`evidence/learning_curve/`).
- The +0.078 depends on the adapter. A small neural network (`fit_mlp_adapter.py`, `evidence/mlp/`) found nothing
  to add for HyenaDNA, but it raised the codon baseline from R² 0.370 to 0.436, so against that nonlinear baseline
  HyenaDNA's gain is only +0.012 ± 0.035 (positive in 2 of 5 splits).
- A bigger HyenaDNA (medium-160k) changes R² by about 0.01. A bigger ESM-2 (150M) is a harder target for
  every input, including the codon baseline, and HyenaDNA's gain over codons is still positive
  (+0.063 to +0.066). See `evidence/bigger_models/`.
- This shows the two models are aligned. It does not show that HyenaDNA is useful for a biological task.
  No such task was tested.

## What's in this folder
- `setup_env.sh`, `requirements.txt` - builds the pinned Python environment (run once)
- `fetch_cds.py` - downloads GENCODE v46 and builds the gene/protein dataset
- `embed_hyena.py` - runs HyenaDNA on each gene
- `embed_esm2.py` - runs ESM-2 on each protein
- `fit_adapter.py` - the gene-level test, with baselines and controls
- `fit_codon_adapter.py` - the same test, one codon at a time
- `fit_learning_curve.py` - the gene-level test with more and more training genes
- `fit_mlp_adapter.py` - the gene-level test with a small neural network added on top of ridge
- `run_embed.sbatch`, `run_embed_esm2.sbatch` - Slurm jobs for the two embedding steps
- `inspect_embeddings.py` - a quick look at the saved embeddings
- `evidence/` - the logs and result files behind the report:
  - `fit_7164028/` - main 2000-gene result (`fit_7163620/` is the earlier 500-gene result)
  - `codon_run/` - the per-codon test
  - `learning_curve/` - results and plot for the training-size test
  - `bigger_models/` - medium HyenaDNA and ESM-2 150M results, with their embedding logs
  - `logs/` - the Slurm logs for the earlier runs

## Before you start (PACE ICE)
- Build the `hyenadna_env` environment (torch 2.5.1, transformers 5.17.0) once on a login node with
  `bash setup_env.sh` from this folder. It installs the pinned packages in `requirements.txt`, which
  already includes `matplotlib` for the learning curve plot. Set `SCRATCH_DIR=/path` first if your
  scratch folder is not `~/scratch`.
- Set your Slurm account and partition, then make a logs folder:
  ```
  export SBATCH_ACCOUNT=<your account>
  export SBATCH_PARTITION=<your gpu partition>
  mkdir -p logs
  ```
  On PACE ICE the `coc-gpu` partition also needs `--gres=gpu:1`. The fitting steps need no GPU and
  can run on a CPU partition.
- Models are pinned so results repeat:
  - HyenaDNA `LongSafari/hyenadna-small-32k-seqlen-hf`, revision `8fe770c78eb13fe33bf81501612faeddf4d6f331`
  - ESM-2 `facebook/esm2_t6_8M_UR50D`, revision `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`

## Run
Run these from this folder.

1. **Build the dataset.** Makes 500 genes by default (use `--max-genes 2000 --outdir data2000` for the larger run).
   ```
   python fetch_cds.py
   ```
2. **Embed the DNA.**
   ```
   FASTA=data/genes_cds.fasta sbatch run_embed.sbatch
   ```
3. **Embed the proteins.**
   ```
   FASTA=data/genes_protein.fasta sbatch run_embed_esm2.sbatch
   ```
   Wait for both jobs to finish (`squeue -u $USER`). Results appear in `outputs/run_<jobid>/`.
4. **Run the gene-level test.** Takes a couple of minutes.
   ```
   python fit_adapter.py --hyena outputs/run_<hyena job>/embeddings.pt --esm outputs/run_<esm job>/esm2_embeddings.pt
   ```
   For the 2000-gene data, also add:
   `--manifest data2000/genes_manifest.tsv --cds data2000/genes_cds.fasta --protein data2000/genes_protein.fasta`
5. **Run the per-codon test.** This needs the per-base and per-amino-acid vectors, so don't use
   `--no-per-base` or `--no-per-residue` in steps 2 and 3.
   ```
   python fit_codon_adapter.py --hyena <embeddings.pt> --esm <esm2_embeddings.pt>
   ```
6. **Run the learning curve.** Same inputs as step 4. It fits on 100, 200, 400, 800 and all training genes
   (change with `--sizes`) over 5 splits, and saves `learning_curve.png` as well as the tables.
   ```
   python fit_learning_curve.py --hyena <embeddings.pt> --esm <esm2_embeddings.pt> \
       --manifest data2000/genes_manifest.tsv --cds data2000/genes_cds.fasta --protein data2000/genes_protein.fasta
   ```

7. **Run the neural-network test (optional).** Same inputs and the same splits as step 4. Ridge makes the
   base prediction and a small network learns a correction on top (it can learn nothing, which gives plain
   ridge). Takes about 10 to 15 minutes on a CPU node.
   ```
   python fit_mlp_adapter.py --hyena <embeddings.pt> --esm <esm2_embeddings.pt> \
       --manifest data2000/genes_manifest.tsv --cds data2000/genes_cds.fasta --protein data2000/genes_protein.fasta
   ```

Each test prints a results table and saves `.txt` and `.json` copies in `outputs/` (or in `OUT_DIR` if you set it).

### Trying a bigger model
The embedding jobs read the model name from an environment variable, so no code change is needed. For
the 2000-gene data (per-base and per-residue vectors are skipped to save space):
```
# ESM-2 150M (640-dim vectors)
ESM_MODEL=facebook/esm2_t30_150M_UR50D EXTRA_ARGS=--no-per-residue FASTA=data2000/genes_protein.fasta sbatch run_embed_esm2.sbatch

# HyenaDNA medium-160k
HYENA_MODEL=LongSafari/hyenadna-medium-160k-seqlen-hf EXTRA_ARGS=--no-per-base FASTA=data2000/genes_cds.fasta sbatch run_embed.sbatch
```
Then run step 4 on the new embeddings. The pinned revisions above apply only to the small models. The
bigger models run at whatever the latest revision is, and the exact commit is saved in the
`*_embeddings_meta.json` file (ESM-2 150M `a695f6045e2e32885fa60af20c13cb35398ce30c`, HyenaDNA medium
`7ebf71773d22c0ede2cc55cb2be15ee8c289e1ce`). R² on the 150M target is on a different scale (640 dimensions
instead of 320), so compare it only with the codon baseline from the same run.

## Built-in checks
The embedding scripts stop with an error if a check fails:
1. The model's output head reproduces its predictions from the saved vectors.
2. Running the same sequence twice gives the same vector.
3. Different sequences give different vectors. (On the 2000-gene data this fails once, because two
   genes have the exact same coding sequence. The test split keeps that pair together. It fails the
   same way for both HyenaDNA sizes.)

Every test also runs controls that should score about zero: shuffled gene-protein pairs, and real
features paired with shuffled HyenaDNA vectors.

## Known limitations
- One species (human), one annotation (GENCODE v46), 2000 genes. The per-codon test used 500 genes and 3 splits.
- The main adapter is linear (ridge). A small neural network was tried once with a small grid of settings
  (dropout, weight decay). It helped the codon baseline but not HyenaDNA, so the size of HyenaDNA's gain over
  codons depends on the adapter. HyenaDNA's gene vector is an average over the gene, so per-position methods
  or a better-tuned network might still find more.
- No downstream biological task was tested, so the results show alignment, not usefulness.
- The ± values are the spread over 5 random splits. The splits overlap, so this is not a formal confidence interval.
- Each bigger model was run once. The medium HyenaDNA and ESM-2 150M revisions are recorded, not pinned in code.
- A layer-by-layer comparison of HyenaDNA was not done.

## For the next contributor
Good next steps, roughly in order of value:
1. Test a downstream task (for example, predicting a protein property or gene function from the HyenaDNA
   vector, with and without the codon baseline).
2. Tune the neural-network adapter (`fit_mlp_adapter.py` is a starting point) or try per-position vectors, and
   compare with the same splits.
3. Compare HyenaDNA layers instead of only the final one.
4. Run more genes or a second species, and pin the bigger models' revisions in `config.py`.

Re-running a fit with the same inputs and `--seed` gives the same numbers. The learning curve takes about 3 minutes on a CPU node.

## Notes
- HyenaDNA reads left to right, so its state at base *i* has only seen bases 0 to *i*.
- Results and discussion are in the report. Logs and result files are in `evidence/`.
