import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Use the adapted model shipped with this example; no manual upstream
# checkout or file replacement is needed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))

from scOT.model import ScOT, ScOTConfig


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "poseidon_ert"
DATA = Path.home() / "scratch" / "FNO_ERT" / "data"

SEED = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Norm:
    def __init__(self, x, eps=1e-5):
        self.eps = eps
        self.mean = x.mean(dim=0)
        self.std = x.std(dim=0)

    def encode(self, x):
        return (x - self.mean.to(x.device)) / (
            self.std.to(x.device) + self.eps
        )

    def decode(self, x):
        return x * (self.std.to(x.device) + self.eps) + self.mean.to(x.device)

    def state(self):
        return {
            "mean": self.mean.cpu(),
            "std": self.std.cpu(),
            "eps": self.eps,
        }


def read_field(path, key):
    with h5py.File(path, "r") as f:
        array = np.asarray(f[key])
    array = np.transpose(array, tuple(range(array.ndim - 1, -1, -1)))
    return torch.from_numpy(array.astype(np.float32))


def load_data(split="random"):
    eval_path = DATA / "evalV.mat"
    test_path = DATA / "testV.mat"

    for path in (eval_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {path}")

    coeff = 1.0 / read_field(eval_path, "coeff")
    injection = read_field(eval_path, "II")
    solution = read_field(eval_path, "sol")

    test_coeff = 1.0 / read_field(test_path, "coeff")
    test_injection = read_field(test_path, "II")
    test_solution = read_field(test_path, "sol")

    assert coeff.shape == injection.shape == solution.shape
    assert test_coeff.shape == test_injection.shape == test_solution.shape
    assert tuple(coeff.shape[1:]) == (40, 100)

    generator = torch.Generator().manual_seed(SEED)

    if split == "random":
        # Sample-level split matching the original FNO experiment.
        permutation = torch.randperm(len(coeff), generator=generator)
        n_val = int(round(0.1 * len(coeff)))
        val_idx = permutation[:n_val]
        train_idx = permutation[n_val:]

    elif split == "grouped":
        # Keep all samples with an identical coefficient field together.
        import hashlib

        coefficient_hashes = [
            hashlib.sha256(
                c.detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest()
            for c in coeff
        ]
        unique_groups = sorted(set(coefficient_hashes))
        group_order = torch.randperm(
            len(unique_groups), generator=generator
        )
        n_val_groups = max(1, round(0.1 * len(unique_groups)))
        val_groups = {
            unique_groups[i]
            for i in group_order[:n_val_groups].tolist()
        }

        val_mask = torch.tensor(
            [h in val_groups for h in coefficient_hashes],
            dtype=torch.bool,
        )
        val_idx = torch.where(val_mask)[0]
        train_idx = torch.where(~val_mask)[0]

        print(
            f"Grouped split: {len(unique_groups)} unique coefficient fields, "
            f"{n_val_groups} held out; "
            f"train={len(train_idx)}, val={len(val_idx)}",
            flush=True,
        )
    else:
        raise ValueError(f"Unknown split strategy: {split}")

    # Fit normalizers on training data only.
    n_coeff = Norm(coeff[train_idx])
    n_injection = Norm(injection[train_idx])
    n_solution = Norm(solution[train_idx])

    def make_x(c, ii):
        # Poseidon input layout: (N, channels, H, W)
        return torch.stack(
            [n_injection.encode(ii), n_coeff.encode(c)], dim=1
        )

    x_train = make_x(coeff[train_idx], injection[train_idx])
    y_train = n_solution.encode(solution[train_idx]).unsqueeze(1)

    x_val = make_x(coeff[val_idx], injection[val_idx])
    y_val = n_solution.encode(solution[val_idx]).unsqueeze(1)

    x_test = make_x(test_coeff, test_injection)
    y_test = n_solution.encode(test_solution).unsqueeze(1)

    torch.save(
        {
            "train_idx": train_idx,
            "val_idx": val_idx,
            "n_coeff": n_coeff.state(),
            "n_injection": n_injection.state(),
            "n_solution": n_solution.state(),
        },
        OUT / "preprocessing.pt",
    )

    print(
        f"Data loaded: train={len(x_train)}, val={len(x_val)}, "
        f"test={len(x_test)}, grid=40x100",
        flush=True,
    )
    print(
        f"Tensor shapes: X_train={tuple(x_train.shape)}, "
        f"Y_train={tuple(y_train.shape)}, "
        f"X_test={tuple(x_test.shape)}",
        flush=True,
    )

    return (
        x_train, y_train, x_val, y_val,
        x_test, y_test, n_solution,
    )


def build_model():
    checkpoint = "camlab-ethz/Poseidon-T"

    config = ScOTConfig.from_pretrained(
        checkpoint,
        image_size=(40, 100),
        patch_size=4,
        num_channels=2,
        num_out_channels=1,
        embed_dim=48,
        depths=[4, 4, 4, 4],
        num_heads=[3, 6, 12, 24],
        skip_connections=[2, 2, 2, 0],
        window_size=16,
        mlp_ratio=4.0,
        use_absolute_embeddings=False,
        use_conditioning=True,
        learn_residual=False,
        p=2,
        channel_slice_list_normalized_loss=None,
        residual_model="convnext",
    )

    model, loading_info = ScOT.from_pretrained(
        checkpoint,
        config=config,
        ignore_mismatched_sizes=True,
        output_loading_info=True,
    )

    print(
        "Checkpoint loading:",
        f"missing={len(loading_info.get('missing_keys', []))},",
        f"unexpected={len(loading_info.get('unexpected_keys', []))},",
        f"mismatched={len(loading_info.get('mismatched_keys', []))}",
        flush=True,
    )

    if loading_info.get("unexpected_keys"):
        raise RuntimeError(
            "Unexpected checkpoint tensors: "
            + str(loading_info["unexpected_keys"][:10])
        )
    if loading_info.get("missing_keys"):
        raise RuntimeError(
            "Missing checkpoint tensors: "
            + str(loading_info["missing_keys"][:10])
        )

    return model


def relative_l2(pred, target):
    batch = pred.shape[0]
    numerator = torch.linalg.vector_norm(
        (pred - target).reshape(batch, -1), dim=1
    )
    denominator = torch.linalg.vector_norm(
        target.reshape(batch, -1), dim=1
    ).clamp_min(1e-12)
    return numerator / denominator


@torch.no_grad()
def evaluate(model, loader, n_solution, save_predictions=False):
    model.eval()
    errors = []
    losses = []
    predictions = []
    targets = []

    for x, y, t in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        t = t.to(DEVICE)

        result = model(pixel_values=x, time=t, labels=y)
        prediction = n_solution.decode(result.output[:, 0]).cpu()
        target = n_solution.decode(y[:, 0]).cpu()

        errors.extend(relative_l2(prediction, target).tolist())
        losses.append(float(result.loss.detach().cpu()))

        if save_predictions:
            predictions.append(prediction.numpy())
            targets.append(target.numpy())

    errors = np.asarray(errors)
    metrics = {
        "normalized_mse": float(np.mean(losses)),
        "relative_l2_mean": float(errors.mean()),
        "relative_l2_std": float(errors.std()),
        "relative_l2_median": float(np.median(errors)),
        "relative_l2_p95": float(np.percentile(errors, 95)),
        "relative_l2_max": float(errors.max()),
        "num_samples": int(len(errors)),
    }

    if save_predictions:
        np.savez_compressed(
            OUT / "test_predictions.npz",
            predictions=np.concatenate(predictions),
            targets=np.concatenate(targets),
            relative_l2=errors,
        )

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--split",
        choices=("random", "grouped"),
        default="random",
        help="Validation split: sample-level random or coefficient-grouped",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to a split-specific directory)",
    )
    args = parser.parse_args()

    global OUT
    default_name = (
        "poseidon_ert" if args.split == "random"
        else "poseidon_ert_grouped"
    )
    OUT = args.output_dir or (ROOT / "outputs" / default_name)
    OUT.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(
        f"Device={DEVICE}; Torch={torch.__version__}; "
        f"CUDA={torch.cuda.is_available()}",
        flush=True,
    )
    if DEVICE.type == "cuda":
        print(f"GPU={torch.cuda.get_device_name(0)}", flush=True)

    (
        x_train, y_train, x_val, y_val,
        x_test, y_test, n_solution,
    ) = load_data(split=args.split)

    train_t = torch.ones(len(x_train), dtype=torch.float32)
    val_t = torch.ones(len(x_val), dtype=torch.float32)
    test_t = torch.ones(len(x_test), dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train, train_t),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val, val_t),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test, test_t),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = build_model().to(DEVICE)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters={parameter_count:,}", flush=True)

    # One real-data forward/backward pass before any long training run.
    if args.smoke:
        model.train()
        x, y, t = next(iter(train_loader))
        x, y, t = x.to(DEVICE), y.to(DEVICE), t.to(DEVICE)

        result = model(pixel_values=x, time=t, labels=y)
        if result.output.shape != y.shape:
            raise RuntimeError(
                f"Output shape {result.output.shape} != label shape {y.shape}"
            )
        if not torch.isfinite(result.loss):
            raise RuntimeError(f"Non-finite loss: {result.loss}")

        result.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm: {grad_norm}")

        print(
            "SMOKE TEST PASS:",
            f"input={tuple(x.shape)}",
            f"labels={tuple(y.shape)}",
            f"output={tuple(result.output.shape)}",
            f"loss={result.loss.item():.6f}",
            f"grad_norm={float(grad_norm):.6f}",
            flush=True,
        )
        return

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs * len(train_loader)),
    )

    best_val = float("inf")
    history = []
    start = time.time()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        epoch_start = time.time()

        for x, y, t in train_loader:
            x, y, t = x.to(DEVICE), y.to(DEVICE), t.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            result = model(pixel_values=x, time=t, labels=y)
            loss = result.loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(x)
            seen += len(x)

        train_loss = total_loss / seen
        val_metrics = evaluate(model, val_loader, n_solution)

        record = {
            "epoch": epoch + 1,
            "train_normalized_mse": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(record)

        print(json.dumps(record), flush=True)

        if val_metrics["normalized_mse"] < best_val:
            best_val = val_metrics["normalized_mse"]
            model.save_pretrained(OUT / "best_model")
            torch.save(
                optimizer.state_dict(), OUT / "best_optimizer.pt"
            )
            with open(OUT / "best_validation.json", "w") as f:
                json.dump(record, f, indent=2)

        with open(OUT / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    # Reload best validation checkpoint before final held-out evaluation.
    best_model = ScOT.from_pretrained(OUT / "best_model").to(DEVICE)
    test_metrics = evaluate(
        best_model, test_loader, n_solution, save_predictions=True
    )

    summary = {
        "model": "Poseidon-T",
        "dataset": "ERT",
        "grid": [40, 100],
        "train_samples": len(x_train),
        "validation_samples": len(x_val),
        "test_samples": len(x_test),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "training_seconds": time.time() - start,
        "test_metrics": test_metrics,
        "device": str(DEVICE),
        "torch_version": torch.__version__,
    }

    with open(OUT / "test_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("FINAL TEST RESULTS", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
