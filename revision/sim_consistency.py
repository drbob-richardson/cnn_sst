"""Across-seed map consistency in the simulations (R1.2c). Definition fixed in RESPONSE_TRACKER.md (2026-11-30)
before computing: mean pairwise Pearson of the saved selected maps over 15 seeds, per scenario x method; no
latitude removal; reported next to mean signal IoU from sim_all.csv. No new fits."""

import csv
import itertools
import statistics as st
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
SC, SEEDS = ["contiguous", "fragmented", "redundant"], range(15)


def pear(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def main():
    maps = {(sc, s): np.load(R / "sim" / f"{sc}_s{s}_maps.npz") for sc in SC for s in SEEDS}
    methods = list(maps[(SC[0], 0)].files)
    rows = list(csv.DictReader(open(R / "sim_all.csv")))
    iou = lambda sc, m: st.mean(float(r["iou_signal"]) for r in rows if r["scenario"] == sc and r["method"] == m)
    out = ["SIMULATION MAP CONSISTENCY ACROSS SEEDS (mean pairwise Pearson, 105 pairs; IoU = mean signal IoU)", ""]
    out.append(f"{'method':<22}" + "".join(f"{sc[:10] + ' cons':>16}{'IoU':>7}{'min':>7}" for sc in SC))
    for m in methods:
        line = f"{m:<22}"
        for sc in SC:
            ps = [pear(maps[(sc, a)][m], maps[(sc, b)][m]) for a, b in itertools.combinations(SEEDS, 2)]
            line += f"{np.nanmean(ps):>16.3f}{iou(sc, m):>7.3f}{np.nanmin(ps):>7.2f}"
        out.append(line)
    (R / "sim_consistency.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
