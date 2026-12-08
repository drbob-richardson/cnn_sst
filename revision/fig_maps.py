"""Attribution-map figure for the revision (R2.5a): coastlines, lon/lat axes and a colour bar.

The submitted Figure 3 had unlabelled axes, no coastlines and no colour scale, so a reader could not tell
where the highlighted region was or how strong it was. This redraws it on a PlateCarree map with
coastlines, gridlines, a shared colour bar per row and the target box marked.

Maps are the fold-averaged importance maps written by revision/analyze_wb.py (rule: 1se by default), each
normalized to [0, 1] before averaging, since only the relative pattern is identifiable (Section on scale
invariance). Tile size is annotated in km at the target latitude, which answers R2.5c in the figure itself.

Usage:  .venv/bin/python revision/fig_maps.py --rule 1se
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import OUT, REPO, TGT_LAT, TGT_LON, load_raw, make_folds, prepare  # noqa: E402
from revision.analyze_wb import POSTHOC, load_jobs, select  # noqa: E402

PANELS = [("Correlation reference", "ref"), ("TV-Mask (4x4)", "TV-Mask"), ("TV-Mask (pixel)", "TV-Mask pixel"),
          ("Mask, no TV", "Mask 4x4 (no TV)"), ("Saliency", "saliency"), ("Grad-CAM", "grad_cam")]


def norm(m):
    m = np.abs(m); rng = m.max() - m.min()
    return (m - m.min()) / rng if rng > 1e-12 else np.zeros_like(m)


def collect(rule):
    import json
    ses = json.loads((OUT / "rule_1se_ses.json").read_text()) if rule == "1se" else {}
    sel, base = load_jobs("select"), load_jobs("baselines")
    raw = load_raw(); folds = make_folds(raw["time"])
    acc = {}
    for fid in range(len(folds)):
        D = prepare(raw, folds[fid])
        tv = [r for r in sel if r["fold"] == fid]
        bs = [r for r in base if r["fold"] == fid]
        sef = lambda g: ses[f"{fid}|{g}"]["se"] if ses else None
        picks = {"TV-Mask": select(tv, sef("TV-Mask")),
                 "TV-Mask pixel": select([r for r in tv if r["method"] == "tvmask_pixel"], sef("TV-Mask pixel")),
                 "Mask 4x4 (no TV)": select([r for r in tv if r["method"] == "tvmask_4x4" and r["lam_tv"] == 0],
                                            sef("Mask 4x4 (no TV)"))}
        for nm, r in picks.items():
            acc.setdefault(nm, []).append(norm(np.load(r["path"] + ".npy")))
        ung = [r for r in bs if r["method"] == "ungated"][0]
        ph = np.load(ung["path"] + "_posthoc.npz")
        for p in ("saliency", "grad_cam"):
            acc.setdefault(p, []).append(norm(ph[p]))
        acc.setdefault("ref", []).append(norm(D["ref_cont"]))
    return {k: np.mean(v, 0) for k, v in acc.items()}, raw["lat"], raw["lon"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rule", default="1se", choices=["argmax", "1se"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    maps, lat, lon = collect(args.rule)
    # cell size in km at the target latitude, for the R2.5c annotation
    midlat = np.mean(TGT_LAT)
    dlon, dlat = float(lon[1] - lon[0]), float(abs(lat[1] - lat[0]))
    km_ew = dlon * 111.32 * np.cos(np.radians(midlat)); km_ns = dlat * 111.0

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), subplot_kw={"projection": ccrs.PlateCarree(central_longitude=180)})
    ims = []
    for ax, (title, key) in zip(axes.flat, PANELS):
        M = maps[key]
        im = ax.pcolormesh(lon, lat, M, transform=ccrs.PlateCarree(), cmap="viridis", vmin=0, vmax=1, shading="auto")
        ims.append(im)
        ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.45, edgecolor="white")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="white", alpha=0.35, linestyle=":")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        ax.add_patch(plt.Rectangle((TGT_LON[0], TGT_LAT[0]), TGT_LON[1] - TGT_LON[0], TGT_LAT[1] - TGT_LAT[0],
                                   transform=ccrs.PlateCarree(), fill=False, edgecolor="red", lw=1.4, zorder=5))
        ax.set_global()
        ax.set_title(title, fontsize=10)
    cb = fig.colorbar(ims[0], ax=axes, orientation="vertical", fraction=0.018, pad=0.02)
    cb.set_label("normalized importance (0–1)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle(f"Attribution maps, mean over six held-out 2-year blocks (red box: target region; "
                 f"grid cell ≈ {km_ew:.0f} × {km_ns:.0f} km at {midlat:.0f}°N, 4×4 tile ≈ "
                 f"{4*km_ew:.0f} × {4*km_ns:.0f} km)", fontsize=10)
    out = Path(args.out) if args.out else REPO / "revision" / "figures" / f"wb_maps_{args.rule}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
