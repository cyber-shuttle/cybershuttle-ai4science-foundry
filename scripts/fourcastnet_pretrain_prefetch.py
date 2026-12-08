"""Download one year of 1.5° ERA5 as $PRETRAIN_DIR/data/<year>.npy, shape (time, 20, 120, 240). Usage: python fourcastnet_pretrain_prefetch.py YEAR"""
import os
import sys

import numpy as np
import xarray as xr

from fourcastnet_prefetch import CHANNELS


def main():
    year = int(sys.argv[1])
    out_dir = os.path.join(os.environ["PRETRAIN_DIR"], "data")
    out_path = os.path.join(out_dir, f"{year}.npy")
    if os.path.exists(out_path):
        print("exists", out_path)
        return
    os.makedirs(out_dir, exist_ok=True)

    ds = xr.open_zarr(os.environ["PRETRAIN_ERA5_URL"], storage_options={"token": "anon"}, chunks=None)
    ds = ds.sel(time=str(year)).sortby("latitude", ascending=False).isel(latitude=slice(0, 120))  # 90N to 88.5S, like the 0.25° model drops 90S
    n = ds.sizes["time"]
    print(f"{year}: {n} times, lat {float(ds.latitude[0])} to {float(ds.latitude[-1])}")

    tmp = out_path + ".part.npy"  # renamed at the end, so a killed job leaves no half-written file
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype="f4", shape=(n, 20, 120, 240))
    for var in dict.fromkeys(v for _, v, _ in CHANNELS):
        chans = [(c, lvl) for c, (_, v, lvl) in enumerate(CHANNELS) if v == var]
        levels = [lvl for _, lvl in chans if lvl is not None]
        da = ds[var].sel(level=levels) if levels else ds[var]
        arr = da.transpose("time", *(["level"] if levels else []), "latitude", "longitude").values
        if var == "relative_humidity" and np.nanmax(arr) <= 2:  # model expects percent
            arr = arr * 100
        for i, (c, _) in enumerate(chans):
            out[:, c] = arr[:, i] if levels else arr
            print(f"  {CHANNELS[c][0]:6s} mean {out[:, c].mean():12.2f}  nan {int(np.isnan(out[:, c]).sum())}")
    out.flush()
    del out
    os.rename(tmp, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
