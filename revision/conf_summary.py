"""Score the fresh-seed confirmation against PRECOMMIT_CONF.md. Writes results/conf_report.txt."""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.cap_summary import GUARD, sval  # noqa: E402
from revision.ens_summary import cons, pear, std, za  # noqa: E402
from revision.conf_jobs import SEEDS  # noqa: E402

FOLDS = range(6)
out = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def sig(z, tau):
    return np.kron(1 / (1 + np.exp(-z / tau)), np.ones((4, 4)))


def main():
    from revision.common import OUT, load_raw, make_folds, prepare, tau_at
    C = OUT / "jobs" / "conf"
    raw = load_raw(); folds = make_folds(raw["time"])
    ref = {f: prepare(raw, folds[f])["ref_cont"] for f in FOLDS}
    U = {(s, f): json.loads((C / "ung" / f"ungated_c16_32_s{s}_f{f}_tv0.json").read_text())
         for s, f in itertools.product(SEEDS, FOLDS)}
    M, G = {}, {}
    for arm in ("warm0", "warm3"):
        for s, f in itertools.product(SEEDS, FOLDS):
            c = [json.loads(q.read_text()) for q in (C / arm).glob(f"tvmask_4x4_c16_32_s{s}_f{f}_tv*.json")]
            assert len(c) == 6, (arm, s, f, len(c))
            best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
            top = max(ok, key=sval)
            g = max([r for r in ok if sval(r) >= sval(top) - top["val_S_se"]], key=lambda r: r["lam_tv"])
            G[(arm, s, f)] = g
            e0 = g["best_epoch"]; stem = f"tvmask_4x4_c16_32_s{s}_f{f}_tv{g['lam_tv']:g}"
            tg = np.load(C / arm / f"{stem}_traj.npz")
            M[(arm, s, f)] = {"R0": np.load(C / arm / f"{stem}.npy"),
                              "R2e": sig(tg["z"][:e0 + 1].mean(0), tau_at("fixed40", e0, 40))}
    for s, f in itertools.product(SEEDS, FOLDS):
        u0 = U[(s, f)]["best_epoch"]; tu = np.load(C / "ung" / f"ungated_c16_32_s{s}_f{f}_tv0_traj.npz")
        M[("sal", s, f)] = {"R0": np.load(C / "ung" / f"ungated_c16_32_s{s}_f{f}_tv0_posthoc.npz")["saliency"],
                            "R2e": np.mean([std(x) for x in tu["sal"][:u0 + 1]], 0)}

    def stats(arm, rd):
        czs = {s: cons([M[(arm, s, f)][rd] for f in FOLDS], za) for s in SEEDS}
        return dict(agree=st.mean(pear(M[(arm, s, f)][rd], ref[f]) for s in SEEDS for f in FOLDS),
                    cons_raw=st.mean(cons([M[(arm, s, f)][rd] for f in FOLDS]) for s in SEEDS),
                    cons_lr=st.mean(czs.values()), per_seed=czs,
                    across_seed=st.mean(cons([M[(arm, s, f)][rd] for s in SEEDS]) for f in FOLDS))

    p("FRESH-SEED CONFIRMATION (seeds 2-5)   pre-committed in PRECOMMIT_CONF.md")
    p("")
    p(f"{'arm':<8}{'readout':<8}{'agree':>7}{'consF':>7}{'consF-lr':>9}{'consS':>7}{'AUROC':>7}{'ep':>6}{'|z|':>7}{'range':>7}"
      f"   per-seed consF-lr")
    S = {}
    for arm in ("warm0", "warm3", "sal"):
        for rd in ("R0", "R2e"):
            x = stats(arm, rd); S[(arm, rd)] = x
            extra = ""
            if rd == "R0":
                rs = [G[(arm, s, f)] if arm != "sal" else U[(s, f)] for s in SEEDS for f in FOLDS]
                extra = f"{st.mean(r['test_auroc'] for r in rs):>7.3f}{st.mean(r['best_epoch'] for r in rs):>6.1f}"
                if arm != "sal":
                    extra += (f"{st.mean(r['z_absmean'] for r in rs):>7.3f}"
                              f"{st.mean(r['mask_max'] - r['mask_min'] for r in rs):>7.3f}")
                    S[(arm, "auc")] = st.mean(r["test_auroc"] for r in rs)
                else:
                    extra += " " * 14
            p(f"{arm if rd == 'R0' else '':<8}{rd:<8}{x['agree']:>7.3f}{x['cons_raw']:>7.3f}{x['cons_lr']:>9.3f}"
              f"{x['across_seed']:>7.3f}{extra}   {[round(v, 3) for v in x['per_seed'].values()]}")
    p("")
    for arm in ("warm0", "warm3"):
        p(f"selected lam_tv {arm}: " + " | ".join(f"s{s} {[G[(arm, s, f)]['lam_tv'] for f in FOLDS]}" for s in SEEDS))
    p("")
    a, b = S[("warm3", "R0")], S[("warm0", "R0")]
    d = {s: a["per_seed"][s] - b["per_seed"][s] for s in SEEDS}
    md = st.mean(d.values()); npos = sum(v > 0 for v in d.values())
    dag = a["agree"] - b["agree"]; dau = S[("warm3", "auc")] - S[("warm0", "auc")]
    ok = md > 0.03 and npos >= 3 and dag >= -0.03 and dau >= -0.01
    p("PRIMARY TEST")
    p(f"  per-seed d (W=3 minus W=0, lat-rm across-fold consistency, R0): {[round(v, 3) for v in d.values()]}")
    p(f"  mean d = {md:+.3f} (need > 0.03); positive in {npos}/4 (need >= 3); agreement {dag:+.3f} (not < -0.03);"
      f" AUROC {dau:+.3f} (not < -0.01)")
    p(f"  => {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    p("")
    p("SECONDARY")
    p(f"  effect vs original seeds 0-1 (+0.146): {md:+.3f}")
    p(f"  W=3 R0 vs saliency R0: consistency {a['cons_lr']:.3f} vs {S[('sal','R0')]['cons_lr']:.3f}; "
      f"agreement {a['agree']:.3f} vs {S[('sal','R0')]['agree']:.3f}")
    p(f"  W=3 R2e vs saliency R2e: consistency {S[('warm3','R2e')]['cons_lr']:.3f} vs {S[('sal','R2e')]['cons_lr']:.3f}; "
      f"agreement {S[('warm3','R2e')]['agree']:.3f} vs {S[('sal','R2e')]['agree']:.3f}")
    p(f"  predictions: 1 confirmed with mean d in +0.05..+0.12; 2 W=3 R0 consistency within 0.05 of saliency, agreement above")
    (OUT / "conf_report.txt").write_text("\n".join(out) + "\n")
    print(f"-> {OUT / 'conf_report.txt'}")


if __name__ == "__main__":
    main()
