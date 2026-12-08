# CHGNet and MACE-MP research on PACE ICE

Sreekara Dandibhotla · CyberShuttle AI4Science Foundry · Assignments 5–6

This project compares two published pretrained interatomic potentials through a
shared periodic structure and energy, force, and stress interface. Assignment 5
established the adapters, derivative checks, a 24-material DFT comparison, and
a random silicon displacement experiment. Assignment 6 controls a single
periodic bond length, tests whether force disagreement tracks DFT force error,
and repeats the original timing workload in both model orders.

The Foundry contributions are [original inference PR #50](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/50)
and [research PR #65](https://github.com/cyber-shuttle/cybershuttle-ai4science-foundry/pull/65).
Assignment 5 measurements and method are in [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md).
Assignment 6 results and interpretation are in [ASSIGNMENT6_SUMMARY.md](ASSIGNMENT6_SUMMARY.md).

## Code and evidence

| Path | Contents |
|---|---|
| `scripts/unified_inference.py`, `scripts/unified_inputs.py` | Shared structure checks, model adapters, smoke tests and Assignment 5 inputs |
| `scripts/assignment6_inputs.py`, `scripts/make_subset.py` | Periodic Si scan and deterministic MPtrj sampling |
| `scripts/assignment6_analyze.py`, `scripts/unified_evaluate.py` | Paired evaluation, CSV tables and PDF/PNG plots |
| `jobs/assignment6_{data,gpu,analysis}.sbatch` | Dataset preparation, GPU inference, tests and analysis |
| `tests/` | Sampler, units, adapter, geometry, correlation and timing tests |
| `results/assignment-5/` | Preserved Assignment 5 execution and outputs |
| `results/assignment-6/` | Assignment 6 job directories, commands, checksums, Slurm evidence, predictions and analysis |

The completed ICE allocation IDs were 7644652 (archive sampling), 7644678
(silicon and timing), 7644679 (expanded inference), and 7644711 (tests and
analysis). See the [Slurm accounting](results/assignment-6/slurm_accounting.txt),
[stdout and stderr](results/assignment-6/logs/), and
[analysis output](results/assignment-6/analysis-7644711/).
The public PR includes prediction records, derived force comparisons, and
the recorded input checksums. The handoff contains the expanded labeled
subset and its serialized model input. You can regenerate the sampled
records using the archive and commands below.

## Models and measurement conventions

- CHGNet 0.4.2 uses the official 0.3.0 weights packaged with CHGNet. The
  crystal graph uses periodic neighborhoods and angle information. During
  pretraining, site magnetic moments help encode electronic environments.
- MACE-Torch 0.3.12 uses the official MACE-MP-0 medium checkpoint and the
  default e3nn execution path in float32. MACE uses equivariant higher-order
  many-body message passing. The adapter converts the same Pymatgen structure
  to ASE, verifies species order, positions, cell and PBC, and clears the
  calculator cache before each evaluation.
- The common output is total energy in eV, energy per atom, Cartesian force
  vectors in eV/Å, and the tension-positive Cartesian stress tensor in GPa.
  CHGNet reports energy per atom. MACE reports total energy and ASE stress in
  eV/Å³. Silicon energies are referenced independently to each model's
  pristine prediction. The models use different absolute energy conventions.
- Force disagreement and DFT force error both use the mean of per-atom
  Euclidean vector differences. Correlations and descriptive bootstrap
  intervals use a material as the unit. The ancillary component MAE in the CSV
  uses absolute component errors for comparison with older benchmarks.
- Silicon sweep predictions have no DFT labels. Both checkpoints were trained
  with MPtrj data. The MPtrj sampling establishes a reproducible diagnostic
  without a verified held-out split or uncertainty calibration.

## Install the two Python environments

Use Python 3.11 and a CUDA-compatible PyTorch 2.5.1 build. The historical and
new ICE runs record complete resolutions under the model-specific job folders.
On PACE ICE, load the Anaconda module first if your shell needs it. A
previously validated environment can be reused.

```bash
conda env create -f environment.yml
conda activate chgnet-repro
CHGNET_PYTHON="$(command -v python)"
"$CHGNET_PYTHON" -m pip install -r requirements-analysis.txt
"$CHGNET_PYTHON" -m pip check
"$CHGNET_PYTHON" -m pytest -q tests

mkdir -p logs results inputs
MACE_ENV="$PWD/mace-env"
MACE_WEIGHTS="$PWD/weights/2023-12-03-mace-128-L1_epoch-199.model"
SETUP=$(sbatch --parsable -p coc-cpu --qos=coc-ice jobs/prepare_mace.sbatch \
  "$CHGNET_PYTHON" "$MACE_ENV" "$MACE_WEIGHTS")
SETUP=${SETUP%%;*}
```

Wait for setup to complete and verify it with
`sacct -j "$SETUP" -X -o JobID,State,ExitCode`. The setup job verifies the
MACE-MP checkpoint digest before loading it. The GPU job independently
verifies both checkpoint hashes. Adjust the partition, QoS and scratch paths
to your allocation.

## Acquire MPtrj and reproduce the runs

The archive is the Figshare v2 release, file `41619375`, 12,188,168,685 bytes.
Expected SHA-256
`05a675acd4f17a1dadd8a4ea6ea79fe58d3ffb28ca20277383b8f990d4787cf6`.
Use an approved data-transfer host or cluster download job and keep the
archive in shared scratch. Reuse an existing byte-identical copy if present.
The pristine silicon cell and timing baseline come from the saved Assignment 5
run.

```bash
ARCHIVE=/absolute/shared/scratch/mptrj_source
"$CHGNET_PYTHON" scripts/download_mptrj.py --output "$ARCHIVE"

# The standalone Assignment 2–4 repository stores the exact original subset.
BASELINE=https://raw.githubusercontent.com/SreeDan/chgnet-ice-repro/3d4f1e1826cbb07277418da84742e1abdb1f6d1b
curl -fL "$BASELINE/inputs/mptrj_subset.json" -o inputs/mptrj_subset.json
sha256sum -c inputs/mptrj_subset.sha256
```

The sampler takes the lexicographically first eligible frame per material
with 2–64 atoms, ranks materials by SHA-256 of `42:<material_id>`, and
retains the 200 lowest ranks. The preparation job verifies the archive hash
and confirms the original 24 frame records are the first 24 expanded records.
The original subset file hash also binds it to the historical timings. Running
the sampler again retains the same records, while local download timestamps
and paths in the embedded manifest can change a newly serialized file's hash.

```bash
MACE_PYTHON="$MACE_ENV/bin/python"
DATA=$(sbatch --parsable -p coc-cpu --qos=coc-ice jobs/assignment6_data.sbatch \
  "$CHGNET_PYTHON" "$ARCHIVE")
DATA=${DATA%%;*}
CORE=$(sbatch --parsable -p coc-gpu --qos=coc-ice --gres=gpu:rtx_6000:1 \
  jobs/assignment6_gpu.sbatch core "$CHGNET_PYTHON" "$MACE_PYTHON" "$MACE_WEIGHTS")
CORE=${CORE%%;*}
EXPANDED=$(sbatch --parsable -p coc-gpu --qos=coc-ice --gres=gpu:1 \
  --dependency="afterok:$DATA" --kill-on-invalid-dep=yes jobs/assignment6_gpu.sbatch \
  expanded "$CHGNET_PYTHON" "$MACE_PYTHON" "$MACE_WEIGHTS" \
  "results/assignment-6/data-$DATA/mptrj-200.json")
EXPANDED=${EXPANDED%%;*}
ANALYSIS=$(sbatch --parsable -p coc-cpu --qos=coc-ice \
  --dependency="afterok:$DATA:$CORE:$EXPANDED" --kill-on-invalid-dep=yes \
  jobs/assignment6_analysis.sbatch "$CHGNET_PYTHON" "$DATA" "$CORE" "$EXPANDED")
ANALYSIS=${ANALYSIS%%;*}
squeue -j "$DATA,$CORE,$EXPANDED,$ANALYSIS"
```

After completion, preserve jobs and steps in the accounting table.

```bash
sacct -j "$DATA,$CORE,$EXPANDED,$ANALYSIS" -P \
  -o JobID,JobName,Partition,QOS,State,ExitCode,Elapsed,AllocTRES,MaxRSS,NodeList \
  > results/assignment-6/slurm_accounting.txt
```

The silicon job checks the target bond, its minimum image and the global
periodic minimum for each of 16 points. The same allocation runs six fresh
process pairs in alternating order, starting with MACE. Each benchmark process
warms up on the first three frames, synchronizes CUDA around each of three
calls per frame, and resets PyTorch's peak allocation statistics after warmup.
The median of a frame's repeats contributes one observation to the median and
P90 across 24 frames. Initialization includes backend import and checkpoint
loading after CUDA context initialization. Peak allocated memory includes live
weights and excludes the CUDA context, non-PyTorch allocations and the
initialization peak.

For an Assignment 5 replay, download the historical smoke geometry to
`results/slurm-6150476/smoke_predictions.json` from the same pinned standalone
repository used for the original subset. The `jobs/unified_gpu.sbatch`
script accepts the two Python executables and MACE checkpoint used above.
Its outputs can be evaluated with `scripts/unified_evaluate.py --run <run-directory>`.

## Continue the research

For changes to sampling or checkpoints, use a new run directory, preserve the
historical IDs and checksums, and test on the original 24 frames before scaling.
Add tests for changes to order, force-vector shape, periodic geometry or timing.
A new run should capture commands, package versions, hashes, per-case failure
counts, and Slurm job and step states. Archive labeled raw datasets and
weights separately from reviewable code and derived tables.

Useful extensions are converged DFT single points along the silicon scan, a
chemistry-grouped dataset screened against both training sets, and repeated
timing across independent allocations with matched GPU types.

## References

- Deng et al., *CHGNet as a pretrained universal neural network potential for
  charge-informed atomistic modelling*, Nature Machine Intelligence (2023).
  [Paper](https://doi.org/10.1038/s42256-023-00716-3) · [Code and checkpoint](https://github.com/CederGroupHub/chgnet)
- Batatia et al., *A foundation model for atomistic materials chemistry*.
  [Paper](https://arxiv.org/abs/2401.00096) · [MACE-MP-0 checkpoint release](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0)
- Bowen Deng, *Materials Project Trajectory (MPtrj) Dataset*, Figshare v2.
  [Dataset](https://doi.org/10.6084/m9.figshare.23713842.v2) · [Versioned metadata](https://api.figshare.com/v2/articles/23713842/versions/2)
