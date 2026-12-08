"""Cache the 24h precipitation series for a SECOND target region (R1.5: more than one region).

Region 1 (submitted): eastern North Pacific / NW North America, 40-58N, 200-245E.
Region 2 (this file) : Central Europe, 45-58N, 0-20E -- a different storm-track regime driven by the
North Atlantic rather than the Pacific, so the correlation reference and the learned mask should point
to a different part of the global Z500 field.

Writes results/wb_precip_box_eu.npz (same time axis as results/wb_z500.npz).

Usage:  .venv/bin/python revision/wb_pull_region2.py
"""

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "wb_precip_box_eu.npz"
PATH = "gs://weatherbench2/datasets/era5/1959-2022-6h-64x32_equiangular_conservative.zarr"
TGT_LAT, TGT_LON = (45, 58), (0, 20)


def main():
    if OUT.exists():
        print(f"{OUT} exists"); return
    import xarray as xr
    ds = xr.open_zarr(PATH, storage_options={"token": "anon"}, chunks={"time": 4096})
    p = (ds["total_precipitation_24hr"].sel(time=slice("2010-01-01", "2021-12-31"))
         .sel(latitude=slice(TGT_LAT[0], TGT_LAT[1]), longitude=slice(TGT_LON[0], TGT_LON[1])))
    print(f"pulling region-2 precip {p.shape} ...", flush=True)
    t = time.time(); arr = p.mean(["latitude", "longitude"]).values.astype("float32")
    print(f"  pulled {arr.shape} in {time.time()-t:.0f}s")
    np.savez(OUT, precip=arr, lat=np.array(TGT_LAT), lon=np.array(TGT_LON))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
