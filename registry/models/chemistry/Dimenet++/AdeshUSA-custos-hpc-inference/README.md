# Custos-Authenticated DimeNet++ Molecular Inference on HPC

**Author:** Adesh Srivastava (`AdeshUSA`)  
**Collaborator:** Temitope Aderibigbe (`TemitopeAderibigbe` — Apache Custos / Keycloak Gateway)

## Overview
This research contribution extends the baseline CyberShuttle DimeNet++ inference recipe to investigate role-based access control (via Apache Airavata Custos) and pre-trained GPU inference scaling on Georgia Tech PACE ICE (`Tesla V100-PCIE-16GB`) for QM9 Target 7 ($U_0$, internal energy at 0 K).

## Primary Files & Execution Evidence
- `benchmark_ablation.py`: Controlled evaluation comparing pre-permuted vs. canonical QM9 target indexing, cold-start checkpoint load overhead, single-molecule gateway latency (`n=10`), and full QM9 test split throughput (`n=10,831`).
- `run_ablation.slurm`: SLURM batch script for PACE ICE `coc-gpu`.
- `requirements.txt`: Pinned dependency matrix resolving NumPy 2.x (`np.math`), `torch-sparse`, `torch-scatter`, and `TensorFlow` checkpoint conversion requirements.
- `logs/poc_gpu_7244501.log` & `logs/ablation_gpu_*.log`: Raw NVIDIA V100 SLURM execution logs.

## Reproduction Instructions (PACE ICE)
1. Activate `dimenet-env` with scratch-backed caches (`PIP_CACHE_DIR=$HOME/scratch/pip_cache`).
2. Pre-cache QM9 and DimeNet++ Target 7 weights on a login node (compute nodes lack outbound internet):
   `python -c 'from torch_geometric.datasets import QM9; from torch_geometric.nn import DimeNetPlusPlus; d=QM9("../data"); DimeNetPlusPlus.from_qm9_pretrained("../data", d, 7)'`
3. Submit `sbatch run_ablation.slurm`.

## Current Status & Known Limitations
- **Independently Validated:** Local Docker Keycloak/Custos RBAC gateway (`401`/`403`/`200` + audit logging) and PACE ICE V100 pre-trained DimeNet++ inference (`~5.6 meV` aligned MAE, `9.03s` full test set) are independently verified.
- **Next Steps:** Export weights to a pure PyTorch `.pt` `state_dict` (removing the `TensorFlow` runtime dependency) and connect the Custos gateway directly to a persistent PACE ICE FastAPI GPU worker.
