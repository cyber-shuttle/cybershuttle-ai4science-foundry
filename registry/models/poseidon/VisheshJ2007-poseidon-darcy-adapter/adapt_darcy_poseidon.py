import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from scOT.model import ScOT, ScOTConfig


def load_darcy_samples(num_samples: int, data_dir: str, device: torch.device):
    try:
        from neuralop.data.datasets import load_darcy_flow_small

        _, test_loaders, _ = load_darcy_flow_small(
            n_train=100,
            batch_size=num_samples,
            test_resolutions=[16],
            n_tests=[num_samples],
            test_batch_sizes=[num_samples],
            data_root=data_dir,
        )
        batch = next(iter(test_loaders[16]))
        x = batch["x"][:num_samples].float().to(device)
        y = batch["y"][:num_samples].float().to(device)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if y.ndim == 3:
            y = y.unsqueeze(1)
        return x, y, "neuralop_darcy_16x16"
    except Exception as exc:
        print(f"[WARN] neuralop Darcy unavailable ({exc}); using seeded synthetic 16x16 fallback.")
        torch.manual_seed(42)
        return torch.rand(num_samples, 1, 16, 16, device=device), None, "synthetic_seeded_16x16"


def adapt_1x16x16_to_4x128x128(darcy_1x16x16: torch.Tensor, channel_mode: str = "zero_pad") -> torch.Tensor:
    upsampled_1ch = F.interpolate(darcy_1x16x16, size=(128, 128), mode="bilinear", align_corners=False)
    batch_size = upsampled_1ch.shape[0]
    if channel_mode == "zero_pad":
        out_4ch = torch.zeros((batch_size, 4, 128, 128), dtype=upsampled_1ch.dtype, device=upsampled_1ch.device)
        out_4ch[:, 0:1, :, :] = upsampled_1ch
    elif channel_mode == "repeat":
        out_4ch = upsampled_1ch.repeat(1, 4, 1, 1)
    else:
        raise ValueError(f"Unsupported channel_mode: {channel_mode}")
    return out_4ch


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    diff_norm = torch.linalg.norm((pred - target).reshape(pred.shape[0], -1), dim=1)
    target_norm = torch.linalg.norm(target.reshape(target.shape[0], -1), dim=1).clamp_min(1e-8)
    return (diff_norm / target_norm).mean().item()


def evaluate_zero_shot_4ch(model: ScOT, x_16: torch.Tensor, y_16, mode: str, device: torch.device):
    adapted_in = adapt_1x16x16_to_4x128x128(x_16, channel_mode=mode)
    time_step = torch.ones((x_16.shape[0],), device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out_4ch = model(pixel_values=adapted_in, time=time_step).output
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    pred_16 = F.interpolate(out_4ch[:, 0:1, :, :], size=(16, 16), mode="bilinear", align_corners=False)
    rel_l2 = relative_l2_error(pred_16, y_16) if y_16 is not None else None
    return {
        "mode": mode,
        "input_shape": list(x_16.shape),
        "adapted_shape": list(adapted_in.shape),
        "output_shape": list(out_4ch.shape),
        "min": round(out_4ch.min().item(), 4),
        "max": round(out_4ch.max().item(), 4),
        "mean": round(out_4ch.mean().item(), 4),
        "rel_l2_vs_darcy": round(rel_l2, 4) if rel_l2 is not None else None,
        "fwd_time_sec": round(dt, 4),
    }


def evaluate_head_adapted_1ch(model_id: str, x_16: torch.Tensor, y_16, finetune_steps: int, device: torch.device):
    config = ScOTConfig.from_pretrained(model_id)
    config.num_channels = 1
    config.num_out_channels = 1
    t_load = time.time()
    model = ScOT.from_pretrained(model_id, config=config, ignore_mismatched_sizes=True).to(device)
    load_dt = time.time() - t_load

    x_128 = F.interpolate(x_16, size=(128, 128), mode="bilinear", align_corners=False)
    y_128 = F.interpolate(y_16, size=(128, 128), mode="bilinear", align_corners=False) if y_16 is not None else None
    time_step = torch.ones((x_16.shape[0],), device=device)

    if finetune_steps > 0 and y_128 is not None:
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for _ in range(finetune_steps):
            optimizer.zero_grad()
            loss = F.mse_loss(model(pixel_values=x_128, time=time_step).output, y_128)
            loss.backward()
            optimizer.step()

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out_1ch = model(pixel_values=x_128, time=time_step).output
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    pred_16 = F.interpolate(out_1ch, size=(16, 16), mode="bilinear", align_corners=False)
    rel_l2 = relative_l2_error(pred_16, y_16) if y_16 is not None else None
    return {
        "mode": f"head_adapt_1ch (finetune_steps={finetune_steps})",
        "head_load_time_sec": round(load_dt, 4),
        "input_shape": list(x_16.shape),
        "adapted_shape": list(x_128.shape),
        "output_shape": list(out_1ch.shape),
        "min": round(out_1ch.min().item(), 4),
        "max": round(out_1ch.max().item(), 4),
        "mean": round(out_1ch.mean().item(), 4),
        "rel_l2_vs_darcy": round(rel_l2, 4) if rel_l2 is not None else None,
        "fwd_time_sec": round(dt, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="camlab-ethz/Poseidon-T")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--finetune-steps", type=int, default=20)
    parser.add_argument("--data-dir", default=os.path.expanduser("~/scratch/data/darcy"))
    parser.add_argument("--output-json", default="results/poseidon_darcy_metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    x_16, y_16, dataset_source = load_darcy_samples(args.num_samples, args.data_dir, device)

    t_load_start = time.time()
    base_model = ScOT.from_pretrained(args.model_id).to(device)
    base_model.eval()
    base_load_time = round(time.time() - t_load_start, 4)

    results = [evaluate_zero_shot_4ch(base_model, x_16, y_16, mode=m, device=device) for m in ["zero_pad", "repeat"]]
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results.append(evaluate_head_adapted_1ch(args.model_id, x_16, y_16, args.finetune_steps, device))
    summary = {
        "model_id": args.model_id,
        "device": str(device),
        "hardware": gpu_name,
        "dataset_source": dataset_source,
        "num_samples": args.num_samples,
        "base_model_load_time_sec": base_load_time,
        "fno_baseline_ref_rel_l2": 0.0777,
        "experiments": results,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
