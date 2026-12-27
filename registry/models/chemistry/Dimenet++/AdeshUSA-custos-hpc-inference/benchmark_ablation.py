import json
import time
import torch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import DimeNetPlusPlus

DATA_ROOT = "../data"

def evaluate_config(label, permute_before_load, target=7, device=None):
    dataset = QM9(root=DATA_ROOT)
    if permute_before_load:
        idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 11])
        dataset.data.y = dataset.data.y[:, idx]

    t_load = time.perf_counter()
    model, (_, _, test_dataset) = DimeNetPlusPlus.from_qm9_pretrained(
        root=DATA_ROOT, dataset=dataset, target=target
    )
    model = model.to(device).eval()
    load_s = time.perf_counter() - t_load

    latencies_ms, errs_10 = [], []
    with torch.no_grad():
        for i in range(10):
            mol = test_dataset[i].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(mol.z, mol.pos, batch=None).item()
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            errs_10.append(abs(pred - mol.y[0, target].item()) * 1000.0)

    loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    total_err, total_mols = 0.0, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_batch = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds = model(batch.z, batch.pos, batch.batch).view(-1)
            total_err += torch.abs(preds - batch.y[:, target].view(-1)).sum().item()
            total_mols += batch.num_graphs
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_s = time.perf_counter() - t_batch

    mae_ev = total_err / total_mols
    summary = {
        "config": label,
        "load_time_s": round(load_s, 2),
        "n10_mae_mev": round(sum(errs_10) / 10.0, 4),
        "n10_cold_first_ms": round(latencies_ms[0], 2),
        "n10_warm_avg_ms": round(sum(latencies_ms[1:]) / 9.0, 2),
        "full_test_n": total_mols,
        "full_test_mae_ev": round(mae_ev, 6),
        "full_test_mae_mev": round(mae_ev * 1000.0, 4),
        "full_test_time_s": round(batch_s, 2),
        "throughput_mol_per_s": round(total_mols / batch_s, 1),
    }
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    evaluate_config("Config A: Pre-Permuted Target Index (Assignment 5)", permute_before_load=True, device=device)
    evaluate_config("Config B: Canonical Unpermuted QM9 Input (Aligned with Custos Gateway)", permute_before_load=False, device=device)
