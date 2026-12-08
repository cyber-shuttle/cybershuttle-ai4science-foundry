"""Normalization stats from all training years, same layout as NVlabs stats_v0: global_means/stds (1, 20, 1, 1), time_means (1, 20, 120, 240)."""
import os

import numpy as np

data_dir = os.path.join(os.environ["PRETRAIN_DIR"], "data")
out_dir = os.path.join(os.environ["PRETRAIN_DIR"], "stats")
os.makedirs(out_dir, exist_ok=True)

last = int(os.environ["PRETRAIN_LAST_YEAR"])
years = range(last - max(map(int, os.environ["PRETRAIN_SIZES"].split())) + 1, last + 1)

total, sq, count = np.zeros((20, 120, 240)), np.zeros((20, 120, 240)), 0
for y in years:
    a = np.load(os.path.join(data_dir, f"{y}.npy"), mmap_mode="r")[::4].astype(np.float64)  # one sample per day
    total += a.sum(0)
    sq += (a ** 2).sum(0)
    count += len(a)
    print("read", y)

time_means = total / count
global_means = time_means.mean((1, 2))
global_stds = np.sqrt((sq / count).mean((1, 2)) - global_means ** 2)

np.save(os.path.join(out_dir, "global_means.npy"), global_means.reshape(1, 20, 1, 1).astype(np.float32))
np.save(os.path.join(out_dir, "global_stds.npy"), global_stds.reshape(1, 20, 1, 1).astype(np.float32))
np.save(os.path.join(out_dir, "time_means.npy"), time_means[None].astype(np.float32))
print(f"years {years.start}-{years.stop - 1}, {count} samples")
for c, (m, s) in enumerate(zip(global_means, global_stds)):
    print(f"  channel {c:2d}  mean {m:12.2f}  std {s:10.2f}")
