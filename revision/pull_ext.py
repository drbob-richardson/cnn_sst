"""Pull ERA5 1979-2009 (Study EXT, PRECOMMIT_ENS_EXT.md) with processing IDENTICAL to
masking/wb_pull.py (Z500) and masking/wb_precip.py (24-h precipitation, box mean over
40-58N, 200-245E). Same WeatherBench2 archive and grid as the existing 2010-2021 caches.

Verification first: January 2010 is pulled through THIS code and compared with the existing caches
(results/wb_z500.npz, results/wb_precip_box.npz). Any mismatch -> stop; nothing is written.

Writes results/wb_z500_1979_2009.npz and results/wb_precip_box_1979_2009.npz.
Run with the CUDA venv (it has xarray/zarr/gcsfs; the npz output is environment-independent and
~/nnexp_venv, which produced every result, is left untouched).
"""

import time
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
PATH = "gs://weatherbench2/datasets/era5/1959-2022-6h-64x32_equiangular_conservative.zarr"
TGT_LAT, TGT_LON = (40, 58), (200, 245)
OUT_Z = REPO / "results" / "wb_z500_1979_2009.npz"
OUT_P = REPO / "results" / "wb_precip_box_1979_2009.npz"


def z500(ds, t0, t1):
    return (ds["geopotential"].sel(level=500).sel(time=slice(t0, t1))
            .transpose("time", "latitude", "longitude"))


def precip(ds, t0, t1):
    p = ds["total_precipitation_24hr"].sel(time=slice(t0, t1))
    p = p.sel(latitude=slice(TGT_LAT[0], TGT_LAT[1]), longitude=slice(TGT_LON[0], TGT_LON[1]))
    return p.mean(["latitude", "longitude"])


def main():
    ds = xr.open_zarr(PATH, storage_options={"token": "anon"}, chunks={"time": 4096})

    # ---------------------------------------------------------------- verification against the cache
    old_z = np.load(REPO / "results" / "wb_z500.npz"); old_p = np.load(REPO / "results" / "wb_precip_box.npz")
    zv = z500(ds, "2010-01-01", "2010-01-31"); n = zv.sizes["time"]
    new_z = zv.values.astype("float32"); new_p = precip(ds, "2010-01-01", "2010-01-31").values.astype("float32")
    t_new = zv["time"].values.astype("datetime64[h]").astype("int64")
    dz = float(np.abs(new_z - old_z["z"][:n]).max()); dp = float(np.abs(new_p - old_p["precip"][:n]).max())
    dt = int(np.abs(t_new - old_z["time"][:n]).max())
    print(f"VERIFY Jan 2010 ({n} steps): max|dZ500| = {dz}, max|dprecip| = {dp}, max|dtime| = {dt} h", flush=True)
    if dz != 0.0 or dp != 0.0 or dt != 0:
        raise SystemExit("VERIFICATION FAILED -- new pull does not reproduce the existing cache; nothing written")
    print("VERIFY PASS: identical to the existing cache", flush=True)

    # ---------------------------------------------------------------- the extension
    t = time.time()
    z = z500(ds, "1979-01-01", "2009-12-31")
    arr = z.values.astype("float32")
    print(f"pulled Z500 {arr.shape} in {time.time()-t:.0f}s ({arr.nbytes/1e6:.0f} MB)", flush=True)
    np.savez(OUT_Z, z=arr, time=z["time"].values.astype("datetime64[h]").astype("int64"),
             month=z["time"].dt.month.values.astype("int16"),
             lat=ds["latitude"].values.astype("float32"), lon=ds["longitude"].values.astype("float32"))
    t = time.time()
    p = precip(ds, "1979-01-01", "2009-12-31").values.astype("float32")
    print(f"pulled precip {p.shape} in {time.time()-t:.0f}s", flush=True)
    np.savez(OUT_P, precip=p)
    print(f"saved -> {OUT_Z}, {OUT_P}", flush=True)
    print("PULL DONE", flush=True)


if __name__ == "__main__":
    main()
