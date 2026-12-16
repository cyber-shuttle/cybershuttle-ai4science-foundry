"""Login node: IBTrACS best tracks, the ERA5 land-sea mask (for maps) and 0.25° ERA5 for the hurricane start dates. Usage: python fourcastnet_hurricane_prefetch.py"""
import os

import numpy as np
import xarray as xr

import fourcastnet_prefetch
from fourcastnet_prefetch import ERA5_URL, download, sha256


def main():
    out_dir = os.environ["HURRICANE_DIR"]
    os.makedirs(out_dir, exist_ok=True)

    ibtracs = os.path.join(out_dir, os.path.basename(os.environ["IBTRACS_URL"]))
    download(os.environ["IBTRACS_URL"], ibtracs)
    print(f"sha256: {sha256(ibtracs)}  {os.path.basename(ibtracs)}")

    lsm = os.path.join(out_dir, "land_sea_mask.npy")
    if not os.path.exists(lsm):
        ds = xr.open_zarr(ERA5_URL, storage_options={"token": "anon"}, chunks=None)
        np.save(lsm, ds["land_sea_mask"].sortby("latitude", ascending=False).values.astype("f4"))  # 90N first, like the model
    print("wrote", lsm)

    # Reuse the inference prefetch with our start dates and a separate data folder
    os.environ["INIT_TIMES"] = os.environ["HURRICANE_INITS"]
    os.environ["DATA_DIR"] = os.path.join(out_dir, "data")
    fourcastnet_prefetch.main()


if __name__ == "__main__":
    main()
