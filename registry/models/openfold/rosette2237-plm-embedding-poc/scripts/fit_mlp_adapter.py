#!/usr/bin/env python
"""Follow-up to the ridge adapters: a nonlinear (MLP) adapter ESM-2 650M -> ESM-1b.

- Same 2,000 training chains and the same 80/20 chain split as fit_adapter.py; the test chains are never seen.
- y = ridge(x) + MLP(x): the linear branch starts from a ridge fit on the training split only (penalty chosen by
  fit_adapter.py), so the MLP learns the residual (2 hidden layers of 2048, GELU) and the validation chains stay
  unseen. Inputs and targets are standardized on the training split.
- Writes $POC_DATA/emb/esm2_650m_mlp_adapter/<tag>/<tag>.pt and results/adapter_metrics_mlp.json
"""
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

POC_DATA = Path(os.environ["POC_DATA"])
RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCE, TARGET, SHORT = "esm2_t33_650M_UR50D", "esm1b_t33_650M_UR50S", "esm2_650m"
SEED, DEV, EPOCHS, BATCH, LR, HIDDEN = 0, "cuda", 30, 4096, 1e-3, 2048


def load_train(name):
    d = torch.load(POC_DATA / "adapter" / f"{name}_train.pt")
    return d["labels"], d["offsets"], d["emb"]


def fidelity(Yhat, Y):
    sse, sst = ((Yhat - Y) ** 2).sum(), ((Y - Y.mean(0)) ** 2).sum()
    return {"r2": float(1 - sse / sst), "mean_cosine": float(F.cosine_similarity(Yhat, Y, dim=1).mean())}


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
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    labels, offsets, Y = load_train(TARGET)
    l2, o2, X = load_train(SOURCE)
    assert l2 == labels and torch.equal(o2, offsets)
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(SEED))  # same split as fit_adapter.py
    val = torch.zeros(len(Y), dtype=torch.bool)
    for i in order[: len(labels) // 5].tolist():
        val[offsets[i] : offsets[i + 1]] = True
    Xtr, Ytr = X[~val].to(DEV).float(), Y[~val].to(DEV).float()
    Xva, Yva = X[val].to(DEV).float(), Y[val].to(DEV).float()
    mx, sx, my, sy = Xtr.mean(0), Xtr.std(0) + 1e-6, Ytr.mean(0), Ytr.std(0) + 1e-6

    alpha = torch.load(POC_DATA / "adapter" / f"{SHORT}_ridge.pt")["alpha"]  # penalty chosen by fit_adapter.py
    G = torch.zeros(Xtr.shape[1] + 1, Xtr.shape[1] + 1, dtype=torch.float64, device=DEV)
    C = torch.zeros(Xtr.shape[1] + 1, Ytr.shape[1], dtype=torch.float64, device=DEV)
    for i in range(0, len(Xtr), 65536):  # chunked, as in fit_adapter.py (fits a 16 GB GPU)
        xb = torch.cat([Xtr[i : i + 65536].double(), torch.ones(len(Xtr[i : i + 65536]), 1, dtype=torch.float64, device=DEV)], 1)
        G += xb.T @ xb
        C += xb.T @ Ytr[i : i + 65536].double()
    reg = torch.zeros_like(G)
    reg.diagonal()[:-1] = alpha * torch.diagonal(G)[:-1].mean()
    W = torch.linalg.solve(G + reg, C)  # ridge on the training split only
    model = Adapter(W, mx.double(), sx.double(), my.double(), sy.double()).to(DEV)
    with torch.no_grad():
        start = fidelity(model(Xva), Yva)
    steps = EPOCHS * (len(Xtr) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    history, t0, step = [], time.time(), 0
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
            step += 1
        model.eval()
        with torch.no_grad():
            history.append({"epoch": epoch + 1, "train_loss": float(loss), **fidelity(model(Xva), Yva)})
        print(json.dumps(history[-1]), flush=True)

    tags = sorted(r["tag"] for r in csv.DictReader(open(RESULTS / "poc_manifest.tsv"), delimiter="\t"))
    x_test = {t: torch.load(POC_DATA / "emb_raw" / SOURCE / f"{t}.pt") for t in tags}
    y_test = torch.cat([torch.load(POC_DATA / "emb_raw" / TARGET / f"{t}.pt") for t in tags]).to(DEV)
    with torch.no_grad():
        adapted = {t: model(x_test[t].to(DEV)).cpu() for t in tags}
        test = fidelity(torch.cat([adapted[t] for t in tags]).to(DEV), y_test)
    for t in tags:
        path = POC_DATA / "emb" / f"{SHORT}_mlp_adapter" / t / f"{t}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"label": t, "representations": {33: adapted[t].float().clone()}}, path)
    out = {"source": SOURCE, "hidden": HIDDEN, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "steps": steps,
           "ridge_alpha": alpha, "train_s": time.time() - t0, "gpu": torch.cuda.get_device_name(),
           "val_at_init_equals_train_split_ridge": start,
           "history": history, "val": history[-1], "test_181": test}
    (RESULTS / "adapter_metrics_mlp.json").write_text(json.dumps(out, indent=2) + "\n")
    print("test_181", json.dumps(test))
    torch.save(model.state_dict(), POC_DATA / "adapter" / f"{SHORT}_mlp.pt")


if __name__ == "__main__":
    main()
