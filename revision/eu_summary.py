"""Score the Europe study against PRECOMMIT_EU.md. Writes results/eu_report.txt."""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.eu_jobs import SEEDS, _fold_data_region  # noqa: E402
from revision.reg_jobs import TV_SET  # noqa: E402

FOLDS, FIX = range(6), 0.2
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def main():
    from revision.common import OUT, tau_at
    C = OUT / "jobs" / "eu"
    ref = {f: _fold_data_region(f)[0]["ref_cont"] for f in FOLDS}
    R, M = {}, {}
    for s, f, tv in itertools.product(SEEDS, FOLDS, TV_SET):
        stem = f"tvmask_4x4_c16_32_s{s}_f{f}_tv{tv:g}"
        r = json.loads((C / f"{stem}.json").read_text()); assert r["region"] == "eu"; R[(s, f, tv)] = r
        e0 = r["best_epoch"]; tg = np.load(C / f"{stem}_traj.npz")
        M[(s, f, tv)] = {"R0": np.load(C / f"{stem}.npy"), "R2e": sig(tg["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40))}
    SEL = {}
    for s, f in itertools.product(SEEDS, FOLDS):
        c = [R[(s, f, tv)] for tv in TV_SET]
        best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
        top = max(ok, key=sval)
        SEL[(s, f)] = max([r for r in ok if sval(r) >= sval(top) - top["val_S_se"]], key=lambda r: r["lam_tv"])["lam_tv"]
    SAL = {}
    for s, f in itertools.product(SEEDS, FOLDS):
        stem = f"ungated_c16_32_s{s}_f{f}_tv0"; u = json.loads((C / f"{stem}.json").read_text())
        tu = np.load(C / f"{stem}_traj.npz")
        SAL[(s, f)] = {"R0": np.load(C / f"{stem}_posthoc.npz")["saliency"],
                       "R2e": np.mean([std(x) for x in tu["sal"][:u["best_epoch"] + 1]], 0), "rec": u}

    rules = {"FIX": lambda s, f, rd: M[(s, f, FIX)][rd], "SEL": lambda s, f, rd: M[(s, f, SEL[(s, f)])][rd],
             "SAL": lambda s, f, rd: SAL[(s, f)][rd]}
    rec = {"FIX": lambda s, f: R[(s, f, FIX)], "SEL": lambda s, f: R[(s, f, SEL[(s, f)])], "SAL": lambda s, f: SAL[(s, f)]["rec"]}

    def stats(get, rd):
        per_c = {s: cons([get(s, f, rd) for f in FOLDS], za) for s in SEEDS}
        per_a = {s: st.mean(pear(get(s, f, rd), ref[f]) for f in FOLDS) for s in SEEDS}
        return dict(c=per_c, a=per_a, raw=st.mean(cons([get(s, f, rd) for f in FOLDS]) for s in SEEDS),
                    cs=st.mean(cons([get(s, f, rd) for s in SEEDS]) for f in FOLDS))

    S = {(k, rd): stats(g, rd) for k, g in rules.items() for rd in ("R0", "R2e")}
    p("EUROPE TEST OF FIXED lambda_tv = 0.2   pre-committed in PRECOMMIT_EU.md   (seeds 0-5, 6 folds, lead 2)")
    p("")
    p(f"{'rule':<6}{'rd':<5}{'consF-lr':>9}{'min':>7}{'agree':>7}{'consF':>7}{'consS':>7}{'AUROC':>7}{'ep':>6}   per-seed consF-lr")
    for k in rules:
        for rd in ("R0", "R2e"):
            x = S[(k, rd)]
            auc = st.mean(rec[k](s, f)["test_auroc"] for s in SEEDS for f in FOLDS)
            ep = st.mean(rec[k](s, f)["best_epoch"] for s in SEEDS for f in FOLDS)
            p(f"{k:<6}{rd:<5}{st.mean(x['c'].values()):>9.3f}{min(x['c'].values()):>7.3f}{st.mean(x['a'].values()):>7.3f}"
              f"{x['raw']:>7.3f}{x['cs']:>7.3f}{auc:>7.3f}{ep:>6.1f}   {[round(v, 2) for v in x['c'].values()]}")
    p("")
    p("full fixed-lambda rows (cliff check):")
    for tv in TV_SET:
        g = lambda s, f, rd, tv=tv: M[(s, f, tv)][rd]
        for rd in ("R0", "R2e"):
            x = stats(g, rd)
            p(f"  fixed {tv:<5g}{rd:<5}consF-lr {st.mean(x['c'].values()):.3f}  agree {st.mean(x['a'].values()):.3f}  "
              f"AUROC {st.mean(R[(s, f, tv)]['test_auroc'] for s in SEEDS for f in FOLDS):.3f}  "
              f"|z| {st.mean(R[(s, f, tv)]['z_absmean'] for s in SEEDS for f in FOLDS):.3f}  "
              f"range {st.mean(R[(s, f, tv)]['mask_max'] - R[(s, f, tv)]['mask_min'] for s in SEEDS for f in FOLDS):.3f}")
    p("")
    p("selected lambda counts: " + str({tv: sum(SEL[k] == tv for k in SEL) for tv in TV_SET}))
    for rd in ("R0", "R2e"):
        same, diff = [], []
        for s in SEEDS:
            for f, g in itertools.combinations(FOLDS, 2):
                c = pear(za(rules["SEL"](s, f, rd)), za(rules["SEL"](s, g, rd)))
                (same if SEL[(s, f)] == SEL[(s, g)] else diff).append(c)
        p(f"  SEL {rd}: same-lambda pairs {st.mean(same) if same else float('nan'):.3f} (n={len(same)})   "
          f"different-lambda pairs {st.mean(diff) if diff else float('nan'):.3f} (n={len(diff)})")
    p("")

    def tests(rd):
        F, Sl, Sa = S[("FIX", rd)], S[("SEL", rd)], S[("SAL", rd)]
        d = [F["c"][s] - Sl["c"][s] for s in SEEDS]
        dauc = (st.mean(R[(s, f, FIX)]["test_auroc"] for s in SEEDS for f in FOLDS)
                - st.mean(rec["SEL"](s, f)["test_auroc"] for s in SEEDS for f in FOLDS))
        h1 = st.mean(d) > 0.03 and sum(v > 0 for v in d) >= 4 and dauc >= -0.01
        e = [F["c"][s] - Sa["c"][s] for s in SEEDS]; a = [F["a"][s] - Sa["a"][s] for s in SEEDS]
        h2 = st.mean(e) > -0.02 and st.mean(a) > 0 and sum(v > 0 for v in a) >= 4
        p(f"  H1 FIX vs SEL consistency: d_s {[round(v, 3) for v in d]}  mean {st.mean(d):+.3f} (need > 0.03), "
          f"positive {sum(v > 0 for v in d)}/6 (need >= 4), AUROC {dauc:+.3f} (not < -0.01)  => {'PASS' if h1 else 'FAIL'}")
        p(f"  H2 FIX vs SAL: consistency e_s {[round(v, 3) for v in e]} mean {st.mean(e):+.3f} (need > -0.02); "
          f"agreement a_s {[round(v, 3) for v in a]} mean {st.mean(a):+.3f} (need > 0), positive "
          f"{sum(v > 0 for v in a)}/6 (need >= 4)  => {'PASS' if h2 else 'FAIL'}")
        return h1, h2

    p("PRIMARY TESTS (R0)"); h1, h2 = tests("R0")
    p(f"  => {'H1 and H2 pass: fixed 0.2 may be stated as the operating point' if h1 and h2 else 'H1 passes, H2 fails: fixed beats selection; stability limitation vs saliency stays' if h1 else 'H1 fails: 1-SE stays primary; FIXLAM exploratory and unreplicated'}")
    p(""); p("SECONDARY (R2e, same tests)"); tests("R2e")
    p(""); p("predictions: 1 H1 passes with mean d in +0.05..+0.15; 2 H2 agreement passes, consistency coin flip; 3 cliff above 0.2")
    (OUT / "eu_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'eu_report.txt'}")


if __name__ == "__main__":
    main()
