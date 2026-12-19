#!/usr/bin/env python3
"""Where each EuroSAT image was taken, read from its GeoTIFF.

EuroSAT has no acquisition dates, but every file is georeferenced: a UTM
coordinate system (zones 30N to 35N) and the position of its 64 x 64 pixels.
For each image, in the order of the packed arrays (names.txt), the outline
of the image is converted to longitude/latitude the same way the Clay
inference recipe builds chip outlines (chip_polygon in clay_embed.py: the
corners of the pixel grid, projected with pyproj).

Writes:
  <data>/locations.npz                      lonlat_bounds [N, 4] (min lon, min lat, max lon, max lat),
                                            lon, lat [N] (center), crs [N]
  <results>/locations.json                  coordinate systems, extent, pixel sizes
  <results>/figures/eurosat_locations.png   the images on a longitude/latitude grid, one panel per class
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
import shapely
from pyproj import Transformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZE = 64                       # EuroSAT images are 64 x 64 pixels
INK, INK_2, GRID, CONTEXT, MARK = "#191919", "#666666", "#e7e7e7", "#d4d4d4", "#257de0"


def outline_lonlat(src, to_lonlat):
    """Image outline in lon/lat: the four corners of the pixel grid, projected."""
    x0, y0 = src.transform * (0, 0)
    x1, y1 = src.transform * (src.width, src.height)
    lon, lat = to_lonlat.transform(*np.asarray(shapely.box(x0, y0, x1, y1).exterior.coords).T)
    return shapely.Polygon(np.column_stack([lon, lat]))


def plot_map(lon, lat, labels, classes, path):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4), sharex=True, sharey=True)
    aspect = 1 / np.cos(np.radians(lat.mean()))
    for k, (ax, name) in enumerate(zip(axes.flat, classes)):
        ax.scatter(lon, lat, s=0.4, color=CONTEXT, linewidths=0, rasterized=True)
        ax.scatter(lon[labels == k], lat[labels == k], s=1.2, color=MARK, linewidths=0, rasterized=True)
        ax.set_title(f"{name}  ({(labels == k).sum():,})", fontsize=9, color=INK)
        ax.set_aspect(aspect)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=7, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("longitude (°)", fontsize=8, color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("latitude (°)", fontsize=8, color=INK_2)
    fig.suptitle(f"Where the {len(lon):,} EuroSAT images were taken (blue: the class; gray: all images)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tif-dir", required=True, type=Path, help="folder with one sub-folder of .tif files per class")
    p.add_argument("--data", required=True, type=Path, help="folder written by prepare_eurosat.py")
    p.add_argument("--results", required=True, type=Path)
    a = p.parse_args()

    meta = json.loads((a.data / "meta.json").read_text())
    names = (a.data / meta["names_file"]).read_text().split()
    labels = np.load(a.data / "labels.npy")
    if len(names) != meta["n"] or len(labels) != meta["n"]:
        raise SystemExit(f"ERROR: {len(names)} names and {len(labels)} labels for {meta['n']} packed images")

    n = len(names)
    bounds = np.empty((n, 4), np.float64)
    pixel_size = np.empty((n, 2), np.float64)
    crs = []
    to_lonlat = {}
    for i, name in enumerate(names):
        with rasterio.open(a.tif_dir / name.rsplit("_", 1)[0] / name) as src:
            if src.crs is None:
                raise SystemExit(f"ERROR: {name} has no coordinate system")
            if (src.width, src.height) != (SIZE, SIZE):
                raise SystemExit(f"ERROR: {name} is {src.width} x {src.height} px, expected {SIZE} x {SIZE}")
            key = src.crs.to_string()
            if key not in to_lonlat:
                to_lonlat[key] = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            bounds[i] = outline_lonlat(src, to_lonlat[key]).bounds
            pixel_size[i] = src.res
            crs.append(key)
        if (i + 1) % 5000 == 0:
            print(f"   located {i + 1} / {n}", flush=True)

    lon = (bounds[:, 0] + bounds[:, 2]) / 2
    lat = (bounds[:, 1] + bounds[:, 3]) / 2
    if not (np.isfinite(bounds).all() and (np.abs(lon) <= 180).all() and (np.abs(lat) <= 90).all()):
        raise SystemExit("ERROR: some locations are not valid longitude/latitude")
    np.savez(a.data / "locations.npz", lonlat_bounds=bounds, lon=lon, lat=lat, crs=np.array(crs))

    summary = {
        "n_images": n,
        "coordinate_systems": dict(sorted(Counter(crs).items())),
        "lon_range": [round(float(lon.min()), 4), round(float(lon.max()), 4)],
        "lat_range": [round(float(lat.min()), 4), round(float(lat.max()), 4)],
        "pixel_size_m_range": [round(float(pixel_size.min()), 3), round(float(pixel_size.max()), 3)],
        "location_of_an_image": "center of its outline in lon/lat, as in the Clay inference recipe",
        "first_image": {"name": names[0], "lon": round(float(lon[0]), 5), "lat": round(float(lat[0]), 5)},
    }
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "locations.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.results / "figures").mkdir(exist_ok=True)
    plot_map(lon, lat, labels, meta["classes"], a.results / "figures" / "eurosat_locations.png")
    print(json.dumps(summary, indent=2))
    print("LOCATE COMPLETED")


if __name__ == "__main__":
    main()
