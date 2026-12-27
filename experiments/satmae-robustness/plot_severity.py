import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
results = root / "results" / "assignment6"

with open(results / "robustness_summary.csv") as f:
    rows = list(csv.DictReader(f))

accuracy = {
    row["condition"]: float(row["top1_accuracy"])
    for row in rows
}

groups = {
    "visible_nir": "Visible/NIR",
    "red_edge": "Red-edge",
    "swir": "SWIR"
}

plt.figure(figsize=(8, 5))

for group, label in groups.items():
    values = [accuracy["baseline"]]

    for scale in [1, 2, 3]:
        values.append(accuracy[f"noise_{group}_s{scale}"])

    plt.plot([0, 1, 2, 3], values, marker="o", label=label)

plt.xlabel("Gaussian Noise Scale")
plt.ylabel("Top-1 Accuracy (%)")
plt.title("SatMAE Spectral Noise Robustness")
plt.xticks([0, 1, 2, 3])
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(results / "noise_severity.png", dpi=300)

print("Graph generated successfully")
