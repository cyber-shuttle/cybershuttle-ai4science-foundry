#!/usr/bin/env python3

import json
import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.paired_dropout.yaml") as f:
    config = yaml.safe_load(f)

data_dir = (ROOT / config["dataset"]["data_dir"]).resolve()
data_dir.mkdir(parents=True, exist_ok=True)
os.environ["CEBRA_DATADIR"] = str(data_dir)

import sklearn.metrics
import torch
from cebra.integrations.sklearn.utils import check_device

import cebra
import cebra.datasets


def to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def nested_masks(n_features, fractions, seed):
    order = np.random.default_rng(seed).permutation(n_features)
    return [np.sort(order[:round(fraction * n_features)]) for fraction in fractions]


def position_scores(decoder_model, embedding, labels_test, decoder):
    pos_col = int(decoder["position_column"])
    y_test = labels_test[:, pos_col]
    pred = np.asarray(decoder_model.predict(embedding))
    err = np.abs(pred - y_test)
    cm = float(decoder["position_to_cm_scale"])
    return {
        "r2_position": float(sklearn.metrics.r2_score(y_test, pred)),
        "median_absolute_error_position": float(np.median(err)),
        "median_absolute_error_position_cm": float(np.median(err) * cm),
    }


print(f"cebra {cebra.__version__}")
print(f"torch {torch.__version__}")

seed = int(config["seed"]["value"])
torch.manual_seed(seed)
np.random.seed(seed)

name = config["dataset"]["name"]
dataset = cebra.datasets.init(name)
neural = np.array(to_numpy(dataset.neural), dtype=np.float32, copy=True)
labels = np.array(to_numpy(dataset.continuous_index), dtype=np.float32, copy=True)
print(f"neural shape {neural.shape}")

test_ratio = float(config["split"]["test_ratio"])
split_idx = int(len(neural) * (1.0 - test_ratio))
neural_train, neural_test = neural[:split_idx], neural[split_idx:]
labels_train = labels[:split_idx]
labels_test = labels[split_idx:]
print(f"split train {len(neural_train)} test {len(neural_test)}")

model_config = dict(config["model"])
device = check_device(model_config["device"])
print(f"fitting model for {model_config['max_iterations']} iterations on {device}")
model = cebra.CEBRA(**model_config)
model.fit(neural_train, labels_train)
emb_train = np.asarray(model.transform(neural_train))

decoder = config["decoder"]
pos_decoder = cebra.KNNDecoder(
    n_neighbors=int(decoder["n_neighbors"]),
    metric=decoder["metric"],
)
pos_decoder.fit(emb_train, labels_train[:, int(decoder["position_column"])])

fractions = config["robustness"]["zero_fractions"]
dropout_seeds = config["robustness"]["dropout_seeds"]
baseline = position_scores(pos_decoder, model.transform(neural_test), labels_test, decoder)
runs = []
for mask_seed in dropout_seeds:
    pair = []
    masks = nested_masks(neural_test.shape[1], fractions, mask_seed)
    for fraction, dropped in zip(fractions, masks):
        masked = neural_test.copy()
        masked[:, dropped] = 0
        scores = position_scores(pos_decoder, model.transform(masked), labels_test, decoder)
        pair.append(dict(fraction=fraction, dropped_features=dropped.tolist(), **scores))
    deltas = {key: pair[1][key] - pair[0][key] for key in baseline}
    runs.append(dict(seed=mask_seed, conditions=pair, delta_50_minus_25=deltas))

summary = {}
for key in baseline:
    deltas = [run["delta_50_minus_25"][key] for run in runs]
    summary[key] = dict(mean=float(np.mean(deltas)), sd=float(np.std(deltas, ddof=1)))

out_dir = ROOT / "results" / f"assignment6-{os.environ.get('SLURM_JOB_ID', 'local')}"
out_dir.mkdir(parents=True, exist_ok=False)
results = dict(
    baseline=baseline,
    runs=runs,
    paired_difference=summary,
    metadata=dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        hostname=socket.gethostname(),
        python=platform.python_version(),
        torch=torch.__version__,
        cebra=cebra.__version__,
        device=device,
        config=config,
        split_index=split_idx,
    ),
)
(out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(dict(baseline=baseline, paired_difference=summary), indent=2))
print(f"ASSIGNMENT 6 PASS: {out_dir / 'metrics.json'}")
