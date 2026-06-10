"""Figure for the modular-TV result: adding TV improves L0 / STG / ours faithfulness.

Reads results/sim_lambda_sweep.csv (no retraining) and plots signal-IoU vs sparsity weight
with TV off vs on, per gating mechanism --- showing TV lifts faithfulness (most when the base
gate is off its IoU ceiling). Writes write_up/sim1_modular_tv.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking.make_sim1_figures import LAM4, _size, _size_legend  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(REPO_ROOT / "results" / "sim_lambda_sweep.csv")

styles = {"l0": ("#1b9e77", "o", "L0 gate"), "stg": ("#7570b3", "s", "STG gate"),
          "ours": ("#d95f02", "^", "Mask (our sigmoid gate)")}
fig, ax = plt.subplots(figsize=(6.8, 4.8))
for m, (c, mk, lab) in styles.items():
    base = df[(df.method == m) & (df.tv == 0.0)].groupby("lam")["iou_true"].mean()
    tvon = df[(df.method == m) & (df.tv == 0.05)].groupby("lam")["iou_true"].mean()
    j = [l for l in LAM4[m] if l in base.index and l in tvon.index]   # the four size-coded settings
    ax.scatter([base[l] for l in j], [tvon[l] - base[l] for l in j], color=c, marker=mk,
               s=[_size(m, l) for l in j], label=lab, zorder=3, edgecolor="white", linewidth=0.6)
ax.axhline(0, color="gray", lw=1, ls=":")
ax.set_xlabel(r"Signal IoU of the base gate, no TV")
ax.set_ylabel(r"$\Delta$ Signal IoU from adding TV")
ax.set_title("Total variation improves faithfulness across learned gates\n"
             "(marker size = sparsity level; gains largest where the base gate localizes worst)")
method_leg = ax.legend(fontsize=9, loc="upper right"); ax.add_artist(method_leg)
_size_legend(ax, loc="center right")
fig.tight_layout()
out = REPO_ROOT / "write_up" / "sim1_modular_tv.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"wrote {out}")
