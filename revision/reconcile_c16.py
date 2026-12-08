import json, glob, statistics as st, sys
sys.path.insert(0, "revision")
from cap_summary import sval, GUARD
R = "revision/results/jobs/"
def load(pat):
    return [json.load(open(p)) for p in glob.glob(R + pat)]
cap = [r for r in load("cap/*.json") if r["arch"] == "c16_32"]
arch = [r for r in load("arch/*.json") if "c16_32_64" not in json.dumps(r.get("arch", ""))]
arch = [r for r in arch if r.get("arch", "c16_32") == "c16_32"]
print("arch-study c16_32 records:", len(arch), "methods", sorted({r["method"] for r in arch}),
      "lam_tv", sorted({r["lam_tv"] for r in arch}), "seeds", sorted({r.get("seed", 0) for r in arch}))
def rules(c):
    best = max(r["val_auroc"] for r in c); ok = [r for r in c if r["val_auroc"] >= best - GUARD]
    top = max(ok, key=sval)
    tied = [r for r in ok if sval(r) >= sval(top) - top["val_S_se"]] if "val_S_se" in top else None
    return {"argmaxS_guard": top, "argmaxS_noguard": max(c, key=sval),
            "1SE": max(tied, key=lambda r: r["lam_tv"]) if tied else None}
def table(recs, seeds, label):
    for s in seeds:
        out = {}; picks = {}
        for f in range(6):
            c = [r for r in recs if r["method"] != "ungated" and r.get("seed", 0) == s and r["fold"] == f]
            u = [r for r in recs if r["method"] == "ungated" and r.get("seed", 0) == s and r["fold"] == f]
            if not c: continue
            for k, r in rules(c).items():
                if r is None: continue
                out.setdefault(k, []).append(r["agree_cont"]["pearson"]); picks.setdefault(k, []).append(r["lam_tv"])
            if u: out.setdefault("saliency", []).append(u[0]["posthoc"]["saliency"]["agree_cont"]["pearson"])
        print(f"{label} seed {s}:")
        for k, v in out.items():
            print(f"   {k:<16} mean {st.mean(v):.3f}  n={len(v)}  picks {picks.get(k, '')}")
table(arch, [0], "ARCH study")
table(cap, [0, 1], "CAP sweep ")
# are the c16_32 seed-0 cells identical across studies?
idx = {(r["method"], r["fold"], r["lam_tv"]): r for r in arch}
d = [abs(r["agree_cont"]["pearson"] - idx[(r["method"], r["fold"], r["lam_tv"])]["agree_cont"]["pearson"])
     for r in cap if r["seed"] == 0 and r["method"] != "ungated" and (r["method"], r["fold"], r["lam_tv"]) in idx]
print("matching gated cells seed 0:", len(d), "max |d agreement|", max(d) if d else None)
