import collections
import collections.abc

for _abc_name in ["Iterable", "Mapping", "MutableMapping", "Sequence", "Callable", "Set"]:
    if not hasattr(collections, _abc_name):
        setattr(collections, _abc_name, getattr(collections.abc, _abc_name))

import moabb.datasets as _mbd
if not hasattr(_mbd, "BNCI2014001") and hasattr(_mbd, "BNCI2014_001"):
    _mbd.BNCI2014001 = _mbd.BNCI2014_001

import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def make_synthetic_ecg_beats(n_per_class: int = 64, samples: int = 512, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, samples, dtype=np.float32)
    windows, labels = [], []

    for _ in range(n_per_class):
        beat = (
            1.8 * np.exp(-((t - 0.35) / 0.025) ** 2)
            - 0.4 * np.exp(-((t - 0.38) / 0.015) ** 2)
            + 0.35 * np.exp(-((t - 0.65) / 0.08) ** 2)
            + 0.05 * rng.standard_normal(samples)
        )
        windows.append(beat)
        labels.append(0)

    for _ in range(n_per_class):
        shift = rng.uniform(-0.08, 0.12)
        beat = (
            1.2 * np.exp(-((t - (0.45 + shift)) / 0.06) ** 2)
            + 1.1 * np.exp(-((t - (0.72 + shift)) / 0.04) ** 2)
            + 0.15 * rng.standard_normal(samples)
        )
        windows.append(beat)
        labels.append(1)

    return np.stack(windows, axis=0)[:, None, :], np.array(labels, dtype=np.int64)


def load_ecg_dataset(data_path=None, samples: int = 512, seed: int = 42):
    if data_path and os.path.exists(data_path):
        data = np.load(data_path)
        x = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        if x.ndim == 2:
            x = x[:, None, :]
        if x.shape[-1] != samples:
            xt = torch.tensor(x, dtype=torch.float32)
            xt = F.interpolate(xt, size=samples, mode="linear", align_corners=False)
            x = xt.numpy()
        return x, y, f"real_npz:{data_path}"

    x, y = make_synthetic_ecg_beats(n_per_class=64, samples=samples, seed=seed)
    return x, y, "synthetic_fallback"


class ChannelAdapter(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mode: str = "repeat", min_samples: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mode = mode
        self.min_samples = min_samples
        self.proj = nn.Conv1d(in_channels, out_channels, kernel_size=1) if mode == "conv1x1" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std

        if self.mode == "conv1x1" and self.proj is not None:
            out = self.proj(x)
        else:
            c_curr = x.shape[1]
            if c_curr < self.out_channels:
                repeats = (self.out_channels + c_curr - 1) // c_curr
                out = x.repeat(1, repeats, 1)[:, : self.out_channels, :]
            else:
                out = x[:, : self.out_channels, :]

        if out.shape[-1] < self.min_samples:
            out = F.pad(out, (0, self.min_samples - out.shape[-1]))
        return out


class SimpleECG1DCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, num_classes)

    def forward(self, x):
        h = self.features(x)
        return self.head(h), h


def extract_intermediate_and_logits(bendr_model, adapted_x: torch.Tensor, device: torch.device):
    bendr_model.eval()
    adapted_x = adapted_x.to(device)
    with torch.no_grad():
        logits = bendr_model(adapted_x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        if hasattr(bendr_model, "encoder") and bendr_model.encoder is not None:
            enc_out = bendr_model.encoder(adapted_x)
            if isinstance(enc_out, (tuple, list)):
                enc_out = enc_out[0]
            if hasattr(bendr_model, "contextualizer") and bendr_model.contextualizer is not None:
                ctx_out = bendr_model.contextualizer(enc_out)
                if isinstance(ctx_out, (tuple, list)):
                    ctx_out = ctx_out[0]
                feat = ctx_out.mean(dim=-1) if ctx_out.ndim == 3 else ctx_out
            else:
                feat = enc_out.mean(dim=-1) if enc_out.ndim == 3 else enc_out
        else:
            feat = logits

    return feat.detach().cpu().numpy(), logits.detach().cpu().numpy()


def train_linear_probe(train_x, train_y, test_x, test_y, epochs: int = 40, lr: float = 1e-2):
    rng = torch.Generator().manual_seed(42)
    clf = nn.Linear(train_x.shape[1], 2)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    xt = torch.tensor(train_x, dtype=torch.float32)
    yt = torch.tensor(train_y, dtype=torch.long)
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=rng)
        opt.zero_grad()
        loss = loss_fn(clf(xt[perm]), yt[perm])
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = clf(torch.tensor(test_x, dtype=torch.float32)).argmax(dim=-1).numpy()
    acc = float((preds == test_y).mean())
    tp = int(((preds == 1) & (test_y == 1)).sum())
    fp = int(((preds == 1) & (test_y == 0)).sum())
    fn = int(((preds == 0) & (test_y == 1)).sum())
    f1 = float((2 * tp) / (2 * tp + fp + fn + 1e-8))
    return {"probe_acc": acc, "probe_f1": f1}


def eval_1d_cnn_baseline(raw_x, labels, epochs: int = 30):
    n = len(labels)
    split = int(0.8 * n)
    idx = np.random.default_rng(42).permutation(n)
    tr_idx, te_idx = idx[:split], idx[split:]

    mean = raw_x.mean(axis=-1, keepdims=True)
    std = np.maximum(raw_x.std(axis=-1, keepdims=True), 1e-6)
    x_norm = ((raw_x - mean) / std).astype(np.float32)

    ds_train = TensorDataset(torch.tensor(x_norm[tr_idx]), torch.tensor(labels[tr_idx], dtype=torch.long))
    loader = DataLoader(ds_train, batch_size=32, shuffle=True)

    torch.manual_seed(42)
    model = SimpleECG1DCNN(in_channels=x_norm.shape[1], num_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            logits, _ = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.tensor(x_norm[te_idx]))
        preds = logits.argmax(dim=-1).numpy()
    acc = float((preds == labels[te_idx]).mean())
    tp = int(((preds == 1) & (labels[te_idx] == 1)).sum())
    fp = int(((preds == 1) & (labels[te_idx] == 0)).sum())
    fn = int(((preds == 0) & (labels[te_idx] == 1)).sum())
    f1 = float((2 * tp) / (2 * tp + fp + fn + 1e-8))
    return {"cnn_acc": acc, "cnn_f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--adapter-mode", type=str, default="repeat", choices=["repeat", "conv1x1"])
    parser.add_argument("--encoder-ckpt", type=str, default="checkpoints/encoder.pt")
    parser.add_argument("--contextualizer-ckpt", type=str, default="checkpoints/contextualizer.pt")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    os.makedirs("assign6_results", exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    raw_x, labels, data_source = load_ecg_dataset(args.data_path, samples=512, seed=42)
    target_channels = 20

    adapter = ChannelAdapter(
        in_channels=raw_x.shape[1],
        out_channels=target_channels,
        mode=args.adapter_mode,
        min_samples=256,
    ).to(device)

    raw_t = torch.tensor(raw_x, dtype=torch.float32).to(device)
    adapted_x = adapter(raw_t)

    from dn3_ext import BENDRClassification
    model = BENDRClassification(targets=2, samples=adapted_x.shape[-1], channels=target_channels)

    enc_loaded = os.path.exists(args.encoder_ckpt)
    ctx_loaded = os.path.exists(args.contextualizer_ckpt)
    if enc_loaded and ctx_loaded:
        model.load_pretrained_modules(args.encoder_ckpt, args.contextualizer_ckpt, strict=False)
        weight_mode = "pretrained_loaded"
    else:
        weight_mode = "random_init_no_checkpoints"

    model.to(device)
    feats, logits = extract_intermediate_and_logits(model, adapted_x, device)

    split = int(0.8 * len(labels))
    probe_metrics = train_linear_probe(feats[:split], labels[:split], feats[split:], labels[split:])
    cnn_metrics = eval_1d_cnn_baseline(raw_x, labels)

    report = {
        "data_source": data_source,
        "adapter_mode": args.adapter_mode,
        "weight_mode": weight_mode,
        "encoder_ckpt_found": enc_loaded,
        "contextualizer_ckpt_found": ctx_loaded,
        "device": str(device),
        "adapted_shape": list(adapted_x.shape),
        "intermediate_feature_shape": list(feats.shape),
        "logits_shape": list(logits.shape),
        "all_finite_features": bool(np.isfinite(feats).all()),
        "all_finite_logits": bool(np.isfinite(logits).all()),
        "linear_probe": probe_metrics,
        "baseline_1d_cnn": cnn_metrics,
    }

    out_file = f"assign6_results/results_{args.adapter_mode}_{weight_mode}.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    np.savez(
        f"assign6_results/artifacts_{args.adapter_mode}_{weight_mode}.npz",
        features=feats,
        logits=logits,
        labels=labels,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
