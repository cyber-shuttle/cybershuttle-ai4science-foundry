import collections
import collections.abc

for _abc_name in ["Iterable", "Mapping", "MutableMapping", "Sequence", "Callable", "Set"]:
    if not hasattr(collections, _abc_name):
        setattr(collections, _abc_name, getattr(collections.abc, _abc_name))

import moabb.datasets as _mbd
if not hasattr(_mbd, "BNCI2014001") and hasattr(_mbd, "BNCI2014_001"):
    _mbd.BNCI2014001 = _mbd.BNCI2014_001

import os
import json
import numpy as np
import torch
import torch.nn.functional as F


def adapt_ecg_to_bendr_input(ecg_windows: np.ndarray, target_channels: int, min_samples: int = 256) -> torch.Tensor:
    if ecg_windows.ndim == 2:
        ecg_windows = ecg_windows[:, None, :]

    x = torch.tensor(ecg_windows, dtype=torch.float32)

    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    x = (x - mean) / std

    c_curr = x.shape[1]
    if c_curr < target_channels:
        repeats = (target_channels + c_curr - 1) // c_curr
        x = x.repeat(1, repeats, 1)[:, :target_channels, :]
    elif c_curr > target_channels:
        x = x[:, :target_channels, :]

    if x.shape[-1] < min_samples:
        x = F.pad(x, (0, min_samples - x.shape[-1]))

    return x


def make_synthetic_ecg_beats(n_per_class: int = 32, samples: int = 512, seed: int = 42):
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


def extract_embeddings(model, x_tensor: torch.Tensor, device: torch.device):
    model.eval()
    x_tensor = x_tensor.to(device)
    with torch.no_grad():
        out = model(x_tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.ndim == 3:
            emb = out.mean(dim=-1)
        else:
            emb = out
    return emb.detach().cpu().numpy()


def summarize_embeddings(emb: np.ndarray, labels: np.ndarray) -> dict:
    finite_mask = np.isfinite(emb)
    norms = np.linalg.norm(emb, axis=-1)

    m0 = emb[labels == 0]
    m1 = emb[labels == 1]
    c0 = m0.mean(axis=0, keepdims=True)
    c1 = m1.mean(axis=0, keepdims=True)

    denom = (np.linalg.norm(c0) * np.linalg.norm(c1)) + 1e-8
    centroid_cos_sim = float(np.dot(c0.ravel(), c1.ravel()) / denom)

    def mean_cos(arr):
        normed = arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-8)
        sim = normed @ normed.T
        idx = np.triu_indices(len(arr), k=1)
        return float(sim[idx].mean()) if len(idx[0]) > 0 else 0.0

    return {
        "embedding_shape": list(emb.shape),
        "dtype": str(emb.dtype),
        "all_finite": bool(finite_mask.all()),
        "nan_count": int(np.isnan(emb).sum()),
        "inf_count": int(np.isinf(emb).sum()),
        "l2_norm_mean": float(norms.mean()),
        "l2_norm_std": float(norms.std()),
        "centroid_cosine_similarity": centroid_cos_sim,
        "within_normal_cosine_sim": mean_cos(m0),
        "within_abnormal_cosine_sim": mean_cos(m1),
    }


def main():
    os.makedirs("poc_results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ecg_windows, labels = make_synthetic_ecg_beats(n_per_class=32, samples=512, seed=42)

    target_channels = 20
    x_adapted = adapt_ecg_to_bendr_input(ecg_windows, target_channels=target_channels, min_samples=256)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(script_dir, "checkpoints")
    enc_ckpt = os.path.join(ckpt_dir, "encoder.pt")
    ctx_ckpt = os.path.join(ckpt_dir, "contextualizer.pt")

    print(f"Device: {device} | Adapted input shape: {tuple(x_adapted.shape)}")
    print(f"Checkpoints present -> encoder: {os.path.exists(enc_ckpt)}, contextualizer: {os.path.exists(ctx_ckpt)}")

    try:
        from dn3_ext import BENDRClassification
        model = BENDRClassification(targets=2, samples=x_adapted.shape[-1], channels=target_channels)
        if os.path.exists(enc_ckpt) and os.path.exists(ctx_ckpt):
            model.load_pretrained_modules(enc_ckpt, ctx_ckpt, strict=False)
            print("Loaded pretrained BENDR checkpoints.")
        else:
            print("Running with randomly initialized BENDR weights (checkpoints not found).")
        model.to(device)
        emb = extract_embeddings(model, x_adapted, device)
    except Exception as e:
        print(f"Model instantiation/forward note: {type(e).__name__}: {e}")
        with open("poc_results/ecg_bendr_summary.json", "w") as f:
            json.dump({"status": "error", "error": f"{type(e).__name__}: {e}"}, f, indent=2)
        return

    summary = summarize_embeddings(emb, labels)
    summary["status"] = "success"
    summary["device"] = str(device)

    np.savez("poc_results/ecg_embeddings.npz", embeddings=emb, labels=labels)
    with open("poc_results/ecg_bendr_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Summary metrics:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
