# Research proof of concept: species classification from HyenaDNA embeddings

Builds on [the HyenaDNA inference recipe](../../README.md) in this registry entry.
This is exploratory work, not a Foundry-schema registry entry, and is not
expected to be merge-ready.

## Research objective

**Question:** Does `hyenadna-tiny-1k-seqlen` — pretrained only on the human
reference genome with a generic next-nucleotide language-modeling objective,
never fine-tuned on any classification task — produce embeddings that
separate DNA sequences by species? And if so, do those embeddings offer any
advantage over a trivial nucleotide-composition baseline?

**Motivation:** The existing reproduction only exercises HyenaDNA's
pretraining objective directly (next-nucleotide log-likelihood on one human
sequence). This asks whether the same frozen model, with no task-specific
training at all, produces *representations* useful for a different,
genuinely scientific task: species identification from a DNA barcode, the
real-world basis of molecular taxonomy (e.g., the Barcode of Life Data
System). This also directly extends the "downstream species-classification
task" item in the semester plan.

**Approach:** Extract one mean-pooled embedding vector per sequence from the
model's hidden states (no fine-tuning, no gradient steps — purely a frozen
feature extractor), then train a lightweight linear probe (logistic
regression) on top via cross-validation, since there is no classification
head for this task in the pretrained checkpoint. Compare against a trivial
4-mer nucleotide-frequency baseline computed with no model at all, to find
out whether the pretrained representation adds anything over raw sequence
composition.

**Anticipated technical challenges:**
- `hyenadna-tiny-1k-seqlen` has only 128 hidden dimensions, 2 layers, and a
  1024-token context — it's the smallest member of the HyenaDNA family and
  was pretrained only on the human genome, so there's no guarantee it
  generalizes to non-human sequences, let alone separates species from them.
- Real species-level sequence data is small and imbalanced in practice;
  getting a clean, comparably-sized dataset per species requires querying
  NCBI directly rather than using a pre-packaged benchmark.
- With only 1024 tokens of context, whole genes rather than full genomes have
  to be used, so the task has to use a single, consistently-amplified marker
  gene across species.

## Implementation

Code: this directory, on branch
[`kyin68/species-classification-poc`](https://github.com/Elliptic461/cybershuttle-ai4science-foundry/tree/kyin68/species-classification-poc/registry/models/biology/hyenadna/experiments/species-classification-poc).

| File | What it does |
|---|---|
| `fetch_coi.py` | Fetches real COI ("DNA barcode") gene sequences for 6 species spanning vertebrates and insects from NCBI nuccore via E-utilities, 10 sequences/species, length-filtered to 500–750 bp (fits the model's 1024-token context). |
| `fetch_coi_hard.py` | Same, but for 3 closely-related *Drosophila* sibling species (the "melanogaster subgroup") — a harder tier. |
| `extract_embeddings.py` | Loads the pretrained `hyenadna-tiny-1k-seqlen` checkpoint using the same loading code as [`../../scripts/run_inference.py`](../../scripts/run_inference.py) (same pinned upstream commit `d553021`), runs a forward pass per sequence, and mean-pools the per-position hidden states into one fixed-length (128-dim) vector per sequence. |
| `classify.py` | Trains a logistic-regression probe on the HyenaDNA embeddings and, separately, on a 4-mer frequency baseline, both evaluated with stratified 5-fold cross-validation; also runs a shuffled-label sanity control. |
| `cluster_quality.py` | Computes the silhouette score (cluster separation quality, independent of any classifier) for both feature spaces, since both saturate at 100% classification accuracy and accuracy alone can't distinguish whether one feature space separates species *more cleanly* than the other. |

**Why COI specifically:** cytochrome c oxidase subunit I (COI) is the
standard mitochondrial marker gene used for real-world DNA barcoding, so this
is a genuine scientific task rather than a synthetic one — and because it's
well annotated and consistently short (~500–750 bp) across animal taxa, it
fits inside the tiny checkpoint's context window without truncation.

## Environment & procedure

Run entirely on a laptop CPU — the checkpoint has only ~451K parameters, so
no GPU or cluster access is needed for this experiment (unlike the main
inference recipe's H100 validation).

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.26.1 einops "numpy<2" omegaconf huggingface_hub scikit-learn

git clone https://github.com/HazyResearch/hyena-dna.git vendor-hyena-dna
git -C vendor-hyena-dna checkout d553021b483b82980aa4b868b37ec2d4332e198a

# 1. Fetch real sequence data from NCBI
python fetch_coi.py          # -> data/coi_sequences.fasta       (6 species, 60 seqs)
python fetch_coi_hard.py     # -> data/coi_sequences_hard.fasta  (3 species, 30 seqs)

# 2. Extract frozen HyenaDNA embeddings (no training)
python extract_embeddings.py --input_fasta data/coi_sequences.fasta \
  --vendor_dir vendor-hyena-dna --checkpoints_dir checkpoints \
  --output_npz outputs/embeddings.npz --device cpu
python extract_embeddings.py --input_fasta data/coi_sequences_hard.fasta \
  --vendor_dir vendor-hyena-dna --checkpoints_dir checkpoints \
  --output_npz outputs/embeddings_hard.npz --device cpu

# 3. Classify + baseline + shuffled-label control
python classify.py --embeddings_npz outputs/embeddings.npz \
  --fasta data/coi_sequences.fasta --output_json outputs/classification_results.json
python classify.py --embeddings_npz outputs/embeddings_hard.npz \
  --fasta data/coi_sequences_hard.fasta --output_json outputs/classification_results_hard.json

# 4. Cluster-quality comparison
python cluster_quality.py --embeddings_npz outputs/embeddings.npz \
  --fasta data/coi_sequences.fasta --tier_name easy_tier
python cluster_quality.py --embeddings_npz outputs/embeddings_hard.npz \
  --fasta data/coi_sequences_hard.fasta --tier_name hard_tier
```

The checkpoint itself (`LongSafari/hyenadna-tiny-1k-seqlen`) is fetched the
same way as in the main recipe and is not committed here; `data/` and
`outputs/` *are* committed since both are small (sequences: ~70 KB total;
embeddings: 128×60 and 128×30 floats).

## Experimental evidence

All raw outputs are committed under `outputs/`:

- `embeddings.npz`, `embeddings_hard.npz` — the actual extracted 128-dim HyenaDNA embeddings (plus labels/headers) for both tiers.
- `classify_easy_tier_output.txt`, `classify_hard_tier_output.txt` — full console output: per-fold cross-validation accuracy, classification reports, and confusion matrices for HyenaDNA, the k-mer baseline, and the shuffled-label control, on both tiers.
- `classification_results.json`, `classification_results_hard.json` — the same results as structured JSON.
- `cluster_quality_output.txt` — silhouette scores for both feature spaces, both tiers.

**Headline numbers:**

| Tier | Species | N | HyenaDNA accuracy (5-fold CV) | 4-mer baseline accuracy | Shuffled-label control |
|---|---|---|---|---|---|
| Easy | 6 (human, mouse, chicken, zebrafish, fruit fly, honeybee) | 60 | **1.0000** | **1.0000** | 0.0333 |
| Hard | 3 (*D. melanogaster*, *D. simulans*, *D. sechellia* — sibling species) | 30 | **1.0000** | **1.0000** | 0.2000 |

| Tier | Silhouette score, HyenaDNA embeddings | Silhouette score, 4-mer baseline |
|---|---|---|
| Easy | 0.5559 | **0.6028** |
| Hard | 0.6924 | **0.7266** |

## Observations & next steps

**What worked:** The pipeline runs end to end on real, freshly-fetched NCBI
data, reusing the exact same checkpoint-loading code as the main inference
recipe. Both species tiers — including the deliberately harder tier of three
near-sibling *Drosophila* species — are perfectly linearly separable from
frozen HyenaDNA embeddings via a simple logistic-regression probe. The
shuffled-label control collapsing to near/below chance (3.3% and 20% on 6-
and 3-class problems respectively) confirms this isn't a pipeline bug or
label leakage — the signal is real.

**The limitation this surfaced:** 100% accuracy from *both* methods on both
tiers is a weaker result than it first looks, because COI is specifically
chosen by biologists as a barcode gene *because* it reliably separates
species, including morphologically cryptic sibling species — this is a
well-established empirical fact in the DNA-barcoding literature, not a novel
finding here. Classification accuracy alone can't tell us whether HyenaDNA's
pretrained representation is contributing anything beyond what raw
nucleotide composition already provides. The silhouette-score comparison
answers that more directly: in both tiers, the trivial 4-mer frequency
baseline forms **slightly cleaner** clusters than the HyenaDNA embeddings
(0.603 vs. 0.556 easy tier; 0.727 vs. 0.692 hard tier). So, on this task, with
this checkpoint, mean-pooling, and probe design, the smallest pretrained
HyenaDNA checkpoint does **not** demonstrate an advantage over a hand-built
compositional feature — a genuine, documented limitation rather than a
success story, consistent with this assignment's allowance that "well
supported unsuccessful experiments" are a valid outcome.

**Why this might be the case (unresolved, worth investigating further):**
- `hyenadna-tiny-1k-seqlen` is the smallest checkpoint in the family (128
  hidden dim, 2 layers) and was pretrained only on the human genome — a
  larger checkpoint (e.g. `hyenadna-small-32k-seqlen`) or one pretrained on
  multi-species data might encode more transferable structure.
- Mean-pooling across all positions may dilute whatever position-specific
  signal the model does carry; pooling only the final-token hidden state (as
  a causal LM's natural "sequence summary"), or probing an intermediate
  layer instead of the output layer, might behave differently.
- COI alone may simply be too easy a marker for either method to show a
  meaningful gap — a next step would be a marker gene or genomic region
  known to have a narrower "barcoding gap" (closer within-species variation
  to between-species variation), where a learned representation might
  actually outperform raw composition if it generalizes better.
- This experiment only tested linear probes; a more expressive classifier on
  top of the same frozen embeddings might reveal structure a linear model
  can't exploit, though this would weaken the "frozen representation quality"
  framing.

**Next steps:** try a larger/longer-context HyenaDNA checkpoint on the same
task; test a harder marker/region with a documented barcoding gap; compare
last-token pooling against mean pooling; and extend to a genuinely
cross-model question (e.g., whether a protein-level embedding model shows
the same pattern on the protein this gene encodes, cytochrome c oxidase
subunit I, as a check on whether this is a DNA-representation-specific
finding or a more general one about frozen pretrained embeddings vs.
composition baselines on short, highly diagnostic marker sequences).
