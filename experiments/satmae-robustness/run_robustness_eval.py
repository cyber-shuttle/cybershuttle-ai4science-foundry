#!/usr/bin/env python3
"""Assignment 5 robustness experiment: SatMAE vs. missing/noisy Sentinel-2 bands.

Research question: how does the fine-tuned SatMAE ViT-Base `group_c`
classifier's land-use accuracy change when one of its three spectral
channel groups (visible+NIR, red-edge, SWIR -- see band_config.py) is
masked out or corrupted with noise, relative to an unperturbed baseline?

This script reuses the exact model-building and checkpoint-loading code
from scripts/satmae_evaluate.py (imported, not copied) and the exact
upstream dataset class (SentinelIndividualImageDataset) and preprocessing
transform used by the verified Assignment 2/4 inference pipeline. The
checkpoint, image files, and labels are identical across every condition;
only the perturbation applied to the input tensor changes.

Two perturbation mechanisms, each applied at a clearly documented point:

1. Band masking (--conditions includes mask_<group>): uses the dataset's
   own upstream `masked_bands` argument, which replaces the *raw* pixel
   values of the named raw band indices with that band's raw per-band mean
   (SentinelIndividualImageDataset.mean), BEFORE SentinelNormalize runs.
   After normalization this maps the masked channels to (mean-mean)/std ==
   0 in the model's input tensor -- i.e. masking reproduces exactly the
   value a feature-wise "neutral" absence looks like post-normalization,
   not an arbitrary physical zero (zero raw reflectance would be a
   physically nonsensical, out-of-distribution value here).

2. Band corruption (--conditions includes noise_<group>_s<scale>): this
   script's PerturbedSentinelDataset subclass adds i.i.d. Gaussian noise
   to the named *raw* band indices, in raw physical units, with per-pixel
   sigma = noise_sigma_scale * SentinelIndividualImageDataset.std[band]
   (i.e. "scale" is in units of that band's own training-set standard
   deviation). This also happens on the raw image array, before
   SentinelNormalize/ToTensor/band-dropping -- the same point in the
   pipeline as masking, so the two perturbation types are directly
   comparable. Noise is seeded per-sample (base_seed + dataset_index) so
   results are reproducible across reruns and independent of DataLoader
   worker count or batch size.

Baseline predictions/confidences are cached in-memory (same csv -> same
deterministic row order, shuffle=False) so every perturbed condition's
"agreement with baseline" and "confidence change" are computed against the
literal baseline model outputs on the literal same images, not recomputed
approximations.
"""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(EXPERIMENT_DIR))

import satmae_evaluate as base  # noqa: E402  (reused, not duplicated)
from band_config import SPECTRAL_GROUPS, DROPPED_BANDS  # noqa: E402

SATMAE_ROOT = base.SATMAE_ROOT
from util.datasets import SentinelIndividualImageDataset, CATEGORIES  # noqa: E402


class PerturbedSentinelDataset(SentinelIndividualImageDataset):
    """SentinelIndividualImageDataset + deterministic additive band noise.

    Noise is injected on the raw (h, w, c) float32 array returned by
    open_image(), on the raw band indices in `noise_bands`, BEFORE
    `masked_bands` handling, `self.transform` (SentinelNormalize + ToTensor
    + Resize/CenterCrop), and `dropped_bands` removal -- i.e. at the same
    pipeline stage as upstream `masked_bands`, in raw physical units.
    """

    def __init__(self, *args, noise_bands=None, noise_sigma_scale=0.0,
                 noise_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.noise_bands = noise_bands or []
        self.noise_sigma_scale = noise_sigma_scale
        self.noise_seed = noise_seed

    def __getitem__(self, idx):
        selection = self.df.iloc[idx]
        images = self.open_image(selection["image_path"])  # (h, w, c), raw units

        if self.noise_bands and self.noise_sigma_scale > 0:
            # Per-sample RNG seeded by (base_seed, dataset_index): identical
            # noise every run regardless of batch size / num_workers /
            # DataLoader worker assignment, since idx (not iteration order
            # within a worker) determines the seed.
            rng = np.random.default_rng(self.noise_seed + idx)
            std_arr = np.array(self.std, dtype=np.float32)
            h, w = images.shape[0], images.shape[1]
            for b in self.noise_bands:
                sigma = self.noise_sigma_scale * std_arr[b]
                images[:, :, b] = images[:, :, b] + rng.normal(0, sigma, (h, w)).astype(np.float32)

        if self.masked_bands is not None:
            images[:, :, self.masked_bands] = np.array(self.mean, dtype=np.float32)[self.masked_bands]

        labels = self.categories.index(selection["category"])
        img_as_tensor = self.transform(images)
        if self.dropped_bands is not None:
            keep_idxs = [i for i in range(img_as_tensor.shape[0]) if i not in self.dropped_bands]
            img_as_tensor = img_as_tensor[keep_idxs, :, :]
        return img_as_tensor, labels


def default_conditions():
    """The experiment's fixed condition list (Task 4: baseline + >=2 perturbations).

    3 spectral groups x (1 mask + 1 noise level) + baseline = 7 conditions.
    All three spectral groups are covered by both perturbation types; this
    drops the sigma=1.0/3.0 dose-response comparison (a nice-to-have, not
    the core result) in favor of one clearly-perturbing noise level
    (sigma_scale=3.0) per group, to keep the run small.
    """
    conditions = [{"name": "baseline", "type": "baseline"}]
    for group in ["visible_nir", "red_edge", "swir"]:
        conditions.append({"name": f"mask_{group}", "type": "mask", "group": group})
    for group in ["visible_nir", "red_edge", "swir"]:
        conditions.append({
            "name": f"noise_{group}_s3",
            "type": "noise",
            "group": group,
            "sigma_scale": 3.0,
        })
    return conditions


def build_dataset(condition, csv_path, input_size, seed):
    mean = SentinelIndividualImageDataset.mean
    std = SentinelIndividualImageDataset.std
    transform = SentinelIndividualImageDataset.build_transform(False, input_size, mean, std)

    ctype = condition["type"]
    if ctype == "baseline":
        return SentinelIndividualImageDataset(
            csv_path, transform, masked_bands=None, dropped_bands=DROPPED_BANDS
        )
    if ctype == "mask":
        raw_bands = SPECTRAL_GROUPS[condition["group"]]["raw_indices"]
        return SentinelIndividualImageDataset(
            csv_path, transform, masked_bands=raw_bands, dropped_bands=DROPPED_BANDS
        )
    if ctype == "noise":
        raw_bands = SPECTRAL_GROUPS[condition["group"]]["raw_indices"]
        return PerturbedSentinelDataset(
            csv_path, transform, masked_bands=None, dropped_bands=DROPPED_BANDS,
            noise_bands=raw_bands, noise_sigma_scale=condition["sigma_scale"],
            noise_seed=seed,
        )
    raise ValueError(f"Unknown condition type: {ctype}")


def git_commit(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
    except Exception as exc:  # pragma: no cover
        return f"unavailable: {exc}"


def run_condition(model, condition, csv_path, data_root, input_size, batch_size,
                   num_workers, device, seed, limit, baseline_cache):
    dataset = build_dataset(condition, csv_path, input_size, seed)
    if limit is not None:
        dataset = Subset(dataset, list(range(min(limit, len(dataset)))))

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_images = 0
    top1_correct = 0.0
    top5_correct = 0.0
    all_preds, all_confs, all_targets = [], [], []

    start = time.time()
    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else None
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if autocast_ctx is not None:
                with autocast_ctx():
                    output = model(images)
            else:
                output = model(images)

            probs = torch.softmax(output.float(), dim=1)
            conf, preds = probs.max(dim=1)

            c1, c5 = base.topk_correct(output, targets, topk=(1, 5))
            top1_correct += c1
            top5_correct += c5
            n_images += images.size(0)

            all_preds.append(preds.cpu().numpy())
            all_confs.append(conf.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    runtime_seconds = time.time() - start

    all_preds = np.concatenate(all_preds)
    all_confs = np.concatenate(all_confs)
    all_targets = np.concatenate(all_targets)

    top1_acc = 100.0 * top1_correct / n_images
    top5_acc = 100.0 * top5_correct / n_images
    mean_conf = float(all_confs.mean())

    metrics = {
        "condition": condition["name"],
        "condition_spec": condition,
        "n_images": n_images,
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "mean_confidence": mean_conf,
        "runtime_seconds": runtime_seconds,
    }

    if condition["type"] == "baseline":
        baseline_cache["preds"] = all_preds
        baseline_cache["confs"] = all_confs
        metrics["agreement_with_baseline"] = 1.0
        metrics["mean_confidence_change_vs_baseline"] = 0.0
    else:
        base_preds = baseline_cache["preds"]
        base_confs = baseline_cache["confs"]
        assert len(base_preds) == len(all_preds), (
            "Condition produced a different number of images than baseline; "
            "dataset ordering must be identical (shuffle=False, same csv)."
        )
        agreement = float((all_preds == base_preds).mean())
        conf_change = float(all_confs.mean() - base_confs.mean())
        metrics["agreement_with_baseline"] = agreement
        metrics["mean_confidence_change_vs_baseline"] = conf_change

    if device.type == "cuda":
        metrics["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    else:
        metrics["peak_gpu_memory_gb"] = None

    return metrics, all_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Prepared val CSV (image_path already rebuilt)")
    parser.add_argument("--data-root", default="data",
                         help="Root dir that the CSV's image_path values are relative to")
    parser.add_argument("--checkpoint", required=True, help="Path to finetune-vit-base-e7.pth")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None,
                         help="Only evaluate the first N rows per condition (debug/smoke)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    csv_path = str(Path(args.csv).resolve())
    data_root = Path(args.data_root).resolve()
    ckpt_path = str(Path(args.checkpoint).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    model = base.build_model()
    load_msg = base.load_checkpoint(model, ckpt_path)
    model.to(device)
    model.eval()

    # SentinelIndividualImageDataset reads image_path directly with
    # rasterio.open(image_path), relative to the current working directory
    # (same convention as scripts/satmae_evaluate.py).
    os.chdir(data_root)

    conditions = default_conditions()
    baseline_cache = {}
    results = []
    confusion_targets = None

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None

    for condition in conditions:
        print(f"== running condition: {condition['name']} ==")
        metrics, targets = run_condition(
            model, condition, csv_path, data_root, base.INPUT_SIZE,
            args.batch_size, args.num_workers, device, args.seed, args.limit,
            baseline_cache,
        )
        metrics["gpu_name"] = gpu_name
        metrics["device"] = str(device)
        print(
            f"  n_images={metrics['n_images']} top1={metrics['top1_accuracy']:.2f}% "
            f"top5={metrics['top5_accuracy']:.2f}% agreement={metrics['agreement_with_baseline']:.4f} "
            f"mean_conf={metrics['mean_confidence']:.4f} runtime={metrics['runtime_seconds']:.1f}s"
        )
        results.append(metrics)
        if confusion_targets is None:
            confusion_targets = targets

    provenance = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "foundry_repo_git_commit": git_commit(REPO_ROOT),
        "satmae_upstream_git_commit": git_commit(SATMAE_ROOT) if SATMAE_ROOT.exists() else None,
        "checkpoint_path": ckpt_path,
        "csv_path": csv_path,
        "data_root": str(data_root),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "checkpoint_missing_keys": sorted(load_msg.missing_keys),
        "checkpoint_unexpected_keys": sorted(load_msg.unexpected_keys),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "hostname": platform.node(),
        "gpu_name": gpu_name,
        "cuda_version": torch.version.cuda if device.type == "cuda" else None,
    }

    output = {"provenance": provenance, "conditions": conditions, "results": results}

    results_path = out_dir / "robustness_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Wrote {results_path}")

    import csv as csv_module
    summary_path = out_dir / "robustness_summary.csv"
    fieldnames = [
        "condition", "n_images", "top1_accuracy", "top5_accuracy",
        "agreement_with_baseline", "mean_confidence",
        "mean_confidence_change_vs_baseline", "runtime_seconds",
        "peak_gpu_memory_gb",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv_module.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in fieldnames})
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
