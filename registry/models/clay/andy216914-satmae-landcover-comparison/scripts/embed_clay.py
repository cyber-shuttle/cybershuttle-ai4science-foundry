#!/usr/bin/env python3
"""Frozen Clay v1.5 features for every EuroSAT image.

Settings follow Clay's own EuroSAT code at commit f14e698
(claymodel/finetune/classify/eurosat_datamodule.py and eurosat_model.py):
10 Sentinel-2 bands, normalized with the sentinel-2-l2a mean and std from
Clay's configs/metadata.yaml, those bands' wavelengths, 10 m ground sample
distance, and zeros for time and location (Clay's code fills them with
zeros for EuroSAT). Images stay at 64 x 64, i.e. 8 x 8 patches.

Location input (--latlon); time stays zero in every mode, because EuroSAT
has no acquisition dates:
  zeros     zeros, as in Clay's EuroSAT code (job 3). Clay's training also
            zeroed time and location together for 20% of its chips
            (claymodel/datamodule.py), so this is a mode Clay knows.
  real      each image's own location (locations.npz from locate_eurosat.py),
            encoded by encode_latlon() of the inference recipe:
            [sin lon, cos lon, sin lat, cos lat] of the image center, the
            encoding that reproduced Clay's published embeddings.
  shuffled  the same real locations, randomly reassigned among the images
            (fixed seed). A control: the input looks the same as "real",
            but the location is wrong for the image.

The model is loaded with load_encoder() from the Clay inference recipe next
to this folder, the loader whose output matched Clay's published embeddings.

Writes <out> (.npz): cls [N, 1024] (class token, the feature Clay's own
classifier uses) and mean [N, 1024] (average of the 64 patch tokens), and
<out>.json with the run details.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import shapely
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "andy216914-embedding-inference" / "scripts"))
from clay_embed import encode_latlon, load_encoder  # noqa: E402

CLAY_EUROSAT_WAVES = [0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19]   # eurosat_model.py
CLAY_BAND_NAMES = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"]
EMBED_DIM, TOKENS = 1024, 1 + 8 * 8
EARTH_RADIUS_KM = 6371.0


def great_circle_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(v) for v in (lon1, lat1, lon2, lat2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def location_inputs(mode, locations, n, seed):
    """latlon input [N, 4] for every image, and a description for the run record."""
    if mode == "zeros":
        return np.zeros((n, 4), np.float32), {"latlon": "zeros, as in Clay's EuroSAT code"}
    loc = np.load(locations)
    if len(loc["lon"]) != n:
        raise SystemExit(f"ERROR: {locations} has {len(loc['lon'])} locations for {n} images")
    latlon = np.array([encode_latlon(shapely.box(*b)) for b in loc["lonlat_bounds"]], np.float32)
    info = {"latlon": "[sin lon, cos lon, sin lat, cos lat] of the image center (encode_latlon, inference recipe)",
            "locations_file": str(locations)}
    if mode == "shuffled":
        order = np.random.default_rng(seed).permutation(n)       # image i gets the location of image order[i]
        latlon = latlon[order]
        shift = great_circle_km(loc["lon"], loc["lat"], loc["lon"][order], loc["lat"][order])
        info.update({"shuffle_seed": seed, "images_with_own_location": int((order == np.arange(n)).sum()),
                     "shift_km_median": round(float(np.median(shift)), 1),
                     "shift_km_under_10": int((shift < 10).sum())})
    return latlon, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="folder written by prepare_eurosat.py")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path, help="Clay's configs/metadata.yaml")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--latlon", choices=["zeros", "real", "shuffled"], default="zeros",
                   help="location input (see above); default zeros, as in job 3")
    p.add_argument("--locations", type=Path, help="locations.npz from locate_eurosat.py (real and shuffled)")
    p.add_argument("--seed", type=int, default=0, help="permutation seed for --latlon shuffled")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.latlon != "zeros" and a.locations is None:
        p.error("--locations is required with --latlon real or shuffled")

    meta = json.loads((a.data / "meta.json").read_text())
    idx = meta["model_band_file_indices"]                      # B02 ... B12 in Clay's band order
    s2 = yaml.safe_load(a.metadata.read_text())["sentinel-2-l2a"]
    if s2["band_order"] != CLAY_BAND_NAMES:
        raise SystemExit(f"ERROR: unexpected Clay band order {s2['band_order']}")
    mean = np.array([s2["bands"]["mean"][b] for b in CLAY_BAND_NAMES], np.float32)[None, :, None, None]
    std = np.array([s2["bands"]["std"][b] for b in CLAY_BAND_NAMES], np.float32)[None, :, None, None]
    waves = [float(s2["bands"]["wavelength"][b]) for b in CLAY_BAND_NAMES]
    if waves != CLAY_EUROSAT_WAVES:
        raise SystemExit(f"ERROR: wavelengths {waves} differ from Clay's EuroSAT code {CLAY_EUROSAT_WAVES}")

    pixels = np.load(a.data / "pixels.npy", mmap_mode="r")
    n = pixels.shape[0]
    latlon, latlon_info = location_inputs(a.latlon, a.locations, n, a.seed)
    print(f"== location input: {a.latlon}  {json.dumps(latlon_info)}", flush=True)
    encoder, info = load_encoder(a.checkpoint, a.metadata, a.device)
    cls = np.empty((n, EMBED_DIM), np.float32)
    avg = np.empty((n, EMBED_DIM), np.float32)
    gsd = torch.tensor(10.0, device=a.device)
    wv = torch.tensor(waves, device=a.device)
    cuda = a.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        for s in range(0, n, a.batch_size):
            x = (pixels[s:s + a.batch_size][:, idx].astype(np.float32) - mean) / std
            b = x.shape[0]
            cube = {"pixels": torch.from_numpy(x).to(a.device),
                    "time": torch.zeros(b, 4, device=a.device),
                    "latlon": torch.from_numpy(latlon[s:s + b]).to(a.device),
                    "gsd": gsd, "waves": wv}
            enc, *_ = encoder(cube)
            if tuple(enc.shape) != (b, TOKENS, EMBED_DIM):
                raise SystemExit(f"ERROR: encoder output {tuple(enc.shape)}, expected {(b, TOKENS, EMBED_DIM)}")
            cls[s:s + b] = enc[:, 0].float().cpu().numpy()
            avg[s:s + b] = enc[:, 1:].mean(dim=1).float().cpu().numpy()
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not (np.isfinite(cls).all() and np.isfinite(avg).all()):
        raise SystemExit("ERROR: non-finite features")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, cls=cls, mean=avg)
    run = {"model": "Clay v1.5", "images": n, "seconds": round(seconds, 1),
           "gpu": torch.cuda.get_device_name(0) if cuda else a.device,
           "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
           "bands_file_indices": idx, "band_layout": meta["layout"], "gsd": 10.0, "waves": waves,
           "time_latlon": "zeros, as in Clay's EuroSAT code" if a.latlon == "zeros" else
                          f"time zeros (EuroSAT has no dates); location {a.latlon}",
           "latlon_mode": a.latlon, "location_input": latlon_info,
           "latlon_first_image": [round(float(v), 6) for v in latlon[0]], "loader": info}
    a.out.with_suffix(".json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))
    print("CLAY FEATURES COMPLETED")


if __name__ == "__main__":
    main()
