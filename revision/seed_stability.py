"""Reproduce primary map stability across initializations from saved fits, without training.

Run analyze_wb.py --rule 1se, then jobs.py seeds before this script. The selected seed-0
configuration is compared with its seed-1 refit within each fold. Correlations use the original
absolute importance maps, as in the primary stability table.

Usage: python revision/seed_stability.py --rule 1se
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
GROUPS = ("TV-Mask", "L0 gate", "STG gate")
POSTHOC = ("saliency", "integrated_grad", "gradient_shap", "grad_cam")


def key(record):
    return (record["method"], int(record["fold"]), int(record["seed"]),
            float(record["lam_sp"]), float(record["lam_tv"]))


def correlation(a, b):
    a, b = np.abs(a).ravel(), np.abs(b).ravel()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def calculate(results, rule):
    tag = "_1se" if rule == "1se" else ""
    with (results / f"wb_final{tag}_picks.csv").open() as fh:
        picks = list(csv.DictReader(fh))
    records = {}
    for stage in ("select", "baselines", "seeds"):
        for path in sorted((results / "jobs" / stage).glob("*.json")):
            record = json.loads(path.read_text())
            records[key(record)] = path.with_suffix("")

    def path_for(method, fold, seed, sp, tv):
        wanted = (method, fold, seed, sp, tv)
        if wanted not in records:
            raise FileNotFoundError(f"Missing saved fit {wanted}. Run the README fitting steps first.")
        return records[wanted]

    folds = sorted({int(r["fold"]) for r in picks})
    rows = []
    for fold in folds:
        for group in GROUPS:
            matches = [r for r in picks if int(r["fold"]) == fold and r["method"] == group]
            if len(matches) != 1:
                raise ValueError(f"Expected one selected {group} configuration in fold {fold}.")
            method, sp_text, tv_text = matches[0]["config"].split()
            sp, tv = float(sp_text.split("=")[1]), float(tv_text.split("=")[1])
            a = np.load(str(path_for(method, fold, 0, sp, tv)) + ".npy")
            b = np.load(str(path_for(method, fold, 1, sp, tv)) + ".npy")
            rows.append({"method": method, "fold": fold, "corr": correlation(a, b)})
    for fold in folds:
        a_path = str(path_for("ungated", fold, 0, 0.0, 0.0)) + "_posthoc.npz"
        b_path = str(path_for("ungated", fold, 1, 0.0, 0.0)) + "_posthoc.npz"
        with np.load(a_path) as a, np.load(b_path) as b:
            for method in POSTHOC:
                rows.append({"method": "posthoc_" + method, "fold": fold,
                             "corr": correlation(a[method], b[method])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=("argmax", "1se"), default="1se")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = calculate(args.results_dir, args.rule)
    tag = "_1se" if args.rule == "1se" else ""
    output = args.out or args.results_dir / f"wb_seed_stability{tag}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=("method", "fold", "corr"))
        writer.writeheader()
        writer.writerows(rows)
    for method in dict.fromkeys(r["method"] for r in rows):
        values = np.array([r["corr"] for r in rows if r["method"] == method])
        print(f"{method}: mean {np.nanmean(values):.3f}, minimum {np.nanmin(values):.3f}")
    print(f"-> {output}")


if __name__ == "__main__":
    main()
