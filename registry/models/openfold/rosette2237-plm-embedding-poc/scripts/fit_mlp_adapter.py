#!/usr/bin/env python
"""Follow-up to the ridge adapters: a nonlinear (MLP) adapter ESM-2 650M -> ESM-1b.

- Same 2,000 training chains and the same 80/20 chain split as fit_adapter.py (shared code in poc_adapters.py);
  the test chains are never seen.
- y = ridge(x) + MLP(x): the linear branch starts from a ridge fit on the training split only (penalty chosen by
  fit_adapter.py), so the MLP learns the residual (2 hidden layers of 2048, GELU) and the validation chains stay
  unseen. Inputs and targets are standardized on the training split.
- Writes $POC_DATA/emb/esm2_650m_mlp_adapter/<tag>/<tag>.pt, $POC_DATA/adapter/esm2_650m_mlp.pt and
  adapter_metrics_mlp.json

Usage (GPU, after fit_adapter.py; after 'source scripts/config.sh && activate_env'): python scripts/fit_mlp_adapter.py
"""
import json
import time

import torch
import torch.nn.functional as F

from poc_adapters import (embedding_path, fidelity, load, load_train, normal_equations, ridge_solve,
                          save_soloseq_embedding, validation_mask)
from poc_common import env_path, load_manifest, results_dir, write_json

SOURCE, TARGET, SHORT = "esm2_t33_650M_UR50D", "esm1b_t33_650M_UR50S", "esm2_650m"
SEED, DEV, EPOCHS, BATCH, LR, HIDDEN = 0, "cuda", 30, 4096, 1e-3, 2048


class Adapter(torch.nn.Module):
    def __init__(self, W, mx, sx, my, sy):
        super().__init__()
        self.linear = torch.nn.Linear(W.shape[0] - 1, W.shape[1])
        with torch.no_grad():  # ridge solution, written in standardized coordinates
            self.linear.weight.copy_((sx[:, None] * W[:-1] / sy[None, :]).T.float())
            self.linear.bias.copy_(((mx @ W[:-1] + W[-1] - my) / sy).float())
        self.mlp = torch.nn.Sequential(torch.nn.Linear(W.shape[0] - 1, HIDDEN), torch.nn.GELU(),
                                       torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, W.shape[1]))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)
        for name, t in (("mx", mx), ("sx", sx), ("my", my), ("sy", sy)):
            self.register_buffer(name, t.float())

    def forward(self, x):  # raw ESM-2 in, raw ESM-1b space out
        z = (x - self.mx) / self.sx
        return (self.linear(z) + self.mlp(z)) * self.sy + self.my


def main():
    if not torch.cuda.is_available():
        raise SystemExit("fit_mlp_adapter.py needs a CUDA GPU (submit scripts/fit_mlp_adapter.sh)")
    data, results = env_path("POC_DATA"), results_dir()
    ridge = data / "adapter" / f"{SHORT}_ridge.pt"
    if not ridge.exists():
        raise SystemExit(f"{ridge} not found: run fit_adapter.py (scripts/embed_and_fit.sh) first")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    labels, offsets, Y = load_train(data, TARGET)
    l2, o2, X = load_train(data, SOURCE)
    if l2 != labels or not torch.equal(o2, offsets):
        raise SystemExit(f"{SOURCE}: training chains differ from {TARGET}'s; rerun embed.py")
    val = validation_mask(offsets)  # same split as fit_adapter.py
    Xtr, Ytr = X[~val].to(DEV).float(), Y[~val].to(DEV).float()
    Xva, Yva = X[val].to(DEV).float(), Y[val].to(DEV).float()
    mx, sx, my, sy = Xtr.mean(0), Xtr.std(0) + 1e-6, Ytr.mean(0), Ytr.std(0) + 1e-6

    alpha = load(ridge)["alpha"]  # penalty chosen by fit_adapter.py
    W = ridge_solve(*normal_equations(Xtr, Ytr, DEV), alpha)  # ridge on the training split only
    model = Adapter(W, mx.double(), sx.double(), my.double(), sy.double()).to(DEV)
    with torch.no_grad():
        start = fidelity(model(Xva), Yva)
    steps = EPOCHS * (len(Xtr) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    history, t0 = [], time.time()
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(Xtr), device=DEV)
        model.train()
        for i in range(0, len(Xtr) - BATCH + 1, BATCH):
            idx = perm[i : i + BATCH]
            loss = F.mse_loss((model(Xtr[idx]) - model.my) / model.sy, (Ytr[idx] - model.my) / model.sy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            history.append({"epoch": epoch + 1, "train_loss": float(loss), **fidelity(model(Xva), Yva)})
        print(json.dumps(history[-1]), flush=True)

    tags = sorted(r["tag"] for r in load_manifest(results))
    x_test = {t: load(data / "emb_raw" / SOURCE / f"{t}.pt") for t in tags}
    y_test = torch.cat([load(data / "emb_raw" / TARGET / f"{t}.pt") for t in tags]).to(DEV)
    with torch.no_grad():
        adapted = {t: model(x_test[t].to(DEV)).cpu() for t in tags}
        test = fidelity(torch.cat([adapted[t] for t in tags]).to(DEV), y_test)
    for t in tags:
        save_soloseq_embedding(embedding_path(data, f"{SHORT}_mlp_adapter", t), t, adapted[t])
    out = {"source": SOURCE, "hidden": HIDDEN, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "steps": steps,
           "ridge_alpha": alpha, "train_s": time.time() - t0, "gpu": torch.cuda.get_device_name(),
           "val_at_init_equals_train_split_ridge": start,
           "history": history, "val": history[-1], "test_181": test}
    write_json(results / "adapter_metrics_mlp.json", out)
    print("test_181", json.dumps(test))
    torch.save(model.state_dict(), data / "adapter" / f"{SHORT}_mlp.pt")


if __name__ == "__main__":
    main()
