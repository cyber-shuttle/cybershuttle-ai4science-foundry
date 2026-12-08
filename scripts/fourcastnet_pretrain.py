"""Train FourCastNet from scratch on 1.5° ERA5, using the NVlabs AFNONet unchanged. Usage: python fourcastnet_pretrain.py --years N --out DIR"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.environ["FCN_REPO_DIR"])
from networks.afnonet import AFNONet  # noqa: E402

IMG = (120, 240)
AMP = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # V100 emulates bf16 slowly; use fp16


def build_model(patch_size):
    params = SimpleNamespace(patch_size=patch_size, N_in_channels=20, N_out_channels=20, num_blocks=8)
    return AFNONet(params, img_size=IMG)  # default embed 768, depth 12, as in the paper


def load_stats(pretrain_dir):
    stats = os.path.join(pretrain_dir, "stats")
    return [np.load(os.path.join(stats, f)) for f in ("global_means.npy", "global_stds.npy", "time_means.npy")]


def load_normalized(path, means, stds):
    a = np.load(path)
    a -= means
    a /= stds
    return torch.from_numpy(a)


def rel_l2(pred, tar):
    """NVlabs LpLoss (relative L2 per sample), the paper's training loss."""
    diff = (pred - tar).flatten(1).norm(dim=1)
    return (diff / tar.flatten(1).norm(dim=1)).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years", type=int, required=True, help="number of training years ending at PRETRAIN_LAST_YEAR")
    p.add_argument("--steps", type=int, default=int(os.environ["PRETRAIN_STEPS"]))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)

    pretrain_dir = os.environ["PRETRAIN_DIR"]
    data_dir = os.path.join(pretrain_dir, "data")
    last = int(os.environ["PRETRAIN_LAST_YEAR"])
    years = list(range(last - args.years + 1, last + 1))
    means, stds, _ = load_stats(pretrain_dir)

    t0 = time.time()
    train = [load_normalized(os.path.join(data_dir, f"{y}.npy"), means, stds) for y in years]
    valid = load_normalized(os.path.join(data_dir, f"{os.environ['PRETRAIN_VALID_YEAR']}.npy"), means, stds)
    pairs = np.concatenate([np.stack([np.full(len(a) - 1, i), np.arange(len(a) - 1)], 1) for i, a in enumerate(train)])  # (year, t) -> t+1
    valid_idx = rng.choice(len(valid) - 1, 64, replace=False)
    print(f"years {years[0]}-{years[-1]}: {len(pairs)} training pairs, loaded in {time.time() - t0:.0f}s")

    config = vars(args) | {"train_years": years, "img": IMG, "n_pairs": len(pairs), "epochs": args.steps * args.batch / len(pairs)}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    print(json.dumps(config))

    dev = "cuda"
    model = build_model(args.patch).to(dev)
    print(f"parameters: {sum(x.numel() for x in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)
    print("GPU:", torch.cuda.get_device_name(), "| autocast dtype:", AMP)

    def batch(idx):
        inp = torch.stack([train[y][t] for y, t in pairs[idx]])
        tar = torch.stack([train[y][t + 1] for y, t in pairs[idx]])
        return inp.to(dev, non_blocking=True), tar.to(dev, non_blocking=True)

    @torch.no_grad()
    def valid_loss():
        model.eval()
        losses = []
        for i in range(0, len(valid_idx), args.batch):
            idx = valid_idx[i:i + args.batch]
            with torch.autocast("cuda", dtype=AMP):
                pred = model(valid[idx].to(dev))
            losses.append(rel_l2(pred.float(), valid[idx + 1].to(dev)).item())
        model.train()
        return float(np.mean(losses))

    log = open(os.path.join(args.out, "log.csv"), "w")
    log.write("step,epoch,train_loss,valid_loss,lr,seconds\n")
    best, running, t0 = float("inf"), [], time.time()
    for step in range(1, args.steps + 1):
        inp, tar = batch(rng.integers(len(pairs), size=args.batch))
        with torch.autocast("cuda", dtype=AMP):
            pred = model(inp)
        loss = rel_l2(pred.float(), tar)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running.append(loss.item())

        if step % args.eval_every == 0 or step == args.steps:
            v = valid_loss()
            epoch = step * args.batch / len(pairs)
            row = f"{step},{epoch:.2f},{np.mean(running):.5f},{v:.5f},{sched.get_last_lr()[0]:.2e},{time.time() - t0:.0f}"
            print(row, flush=True)
            log.write(row + "\n")
            log.flush()
            running = []
            if v < best:
                best = v
                torch.save({"model_state": model.state_dict(), "step": step, "valid_loss": v, "config": config}, os.path.join(args.out, "best_ckpt.pt"))
    torch.save({"model_state": model.state_dict(), "step": args.steps, "config": config}, os.path.join(args.out, "last_ckpt.pt"))
    print(f"done: best valid loss {best:.5f}, {time.time() - t0:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
