"""Two-stage TV-Mask, EXPLORATORY (Pacific, saved checkpoints). See RESPONSE_TRACKER.md "TS".

Stage 1 = the saved ungated c16_32 checkpoint (best validation epoch) -- the very model saliency is read from.
Stage 2 (S2) = freeze the CNN in eval mode (BatchNorm running statistics, no dropout), fit only the 4x4 gate z
              (z0 = 0, tau = 1, Adam lr 0.05, 20 epochs) with the usual L1 + TV penalty, to convergence.
Stage 3 (J)  = joint fine-tune from S2: CNN weights + z trained together for 10 epochs (CNN lr 1e-4, z lr 0.05),
              dropout on, BatchNorm statistics kept frozen so the mask's scale stays identifiable; restore
              the best validation epoch, where epoch 0 is the S2 state.
Grid: lam_sp in {0.01, 0.1} x lam_tv in TV_SET. Seeds 0-5 x folds 0-5. No faithfulness curves (agreement,
consistency and AUROC only). Files: results/jobs/ts/.

Usage (server, from cnn_sst root):
  ~/nnexp_venv/bin/python3 revision/ts_jobs.py --smoke          # 1 job, 1+1 epochs, to results/jobs/ts_smoke
  ~/nnexp_venv/bin/python3 revision/ts_jobs.py --workers 24 --threads 3
"""

import argparse
import copy
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.jobs import _fold_data, _init, N_FOLDS  # noqa: E402
from revision.reg_jobs import TV_SET  # noqa: E402

SEEDS = [0, 1, 2, 3, 4, 5]
SP_SET = [0.01, 0.1]
E2, E3, LR_Z, LR_NET, TAU, BS = 20, 10, 0.05, 1e-4, 1.0, 64


def ckpt(s, f):
    from revision.common import OUT
    J = OUT / "jobs"
    stem = (J / "reg" / f"ungated_reg_anchor_s{s}_f{f}_tv0") if s < 2 else (J / "conf" / "ung" / f"ungated_c16_32_s{s}_f{f}_tv0")
    return Path(f"{stem}.pt"), json.loads(Path(f"{stem}.json").read_text())


def name(j):
    return f"ts_s{j['seed']}_f{j['fold']}_sp{j['lam_sp']:g}_tv{j['lam_tv']:g}"


def run_job(j, outdir, e2=E2, e3=E3):
    out = outdir / f"{name(j)}.json"
    if out.exists():
        return name(j), json.loads(out.read_text())
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from revision.common import ARCHES, MaskGateR, agreement, auroc, gate_map, penalty
    t0 = time.time()
    D, _ = _fold_data(j["fold"]); X, y, f = D["X"], D["y"], D["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    path, urec = ckpt(j["seed"], j["fold"])
    sd = torch.load(path, map_location="cpu")
    base = ARCHES["c16_32"](D["H"], D["W"], None); base.load_state_dict(sd)
    anchor_val = float(roc_auc_score(y[va], auroc(base, X[va])))
    gate = MaskGateR(D["H"], D["W"], 4, "l1"); gate.tau = TAU
    model = ARCHES["c16_32"](D["H"], D["W"], gate)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert list(miss) == ["gate.z"] and not unexp, (miss, unexp)
    net = [p for n, p in model.named_parameters() if not n.startswith("gate.")]
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    bce = nn.BCEWithLogitsLoss()
    torch.manual_seed(1000 + j["seed"])
    vauc = lambda: float(roc_auc_score(y[va], auroc(model, X[va])))
    tauc = lambda: float(roc_auc_score(y[te], auroc(model, X[te])))

    def bn_eval():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    # ---- stage 2: frozen CNN, eval mode, fit z only
    for p in net:
        p.requires_grad_(False)
    opt = torch.optim.Adam([gate.z], lr=LR_Z)
    zt, v2 = [], []
    for ep in range(e2):
        model.eval()
        for i in torch.randperm(len(tr)).split(BS):
            loss = bce(model(Xtr[i]), ytr[i]) + penalty(gate, j["lam_sp"], j["lam_tv"])
            opt.zero_grad(); loss.backward(); opt.step()
        zt.append(gate.z.detach().numpy().copy()); v2.append(vauc())
    s2 = dict(val_auroc=v2[-1], test_auroc=tauc(), z_absmean=float(np.abs(zt[-1]).mean()),
              z_step_last=float(np.abs(zt[-1] - zt[-2]).mean()) if len(zt) > 1 else None)
    m2 = gate_map(gate, None); s2.update(mask_min=float(m2.min()), mask_max=float(m2.max()),
                                         agree_cont=agreement(m2, D["ref_cont"]))
    # ---- stage 3: joint fine-tune, BN statistics frozen, restore best val epoch (epoch 0 = S2)
    for p in net:
        p.requires_grad_(True)
    opt = torch.optim.Adam([{"params": net, "lr": LR_NET}, {"params": [gate.z], "lr": LR_Z}])
    best = (v2[-1], 0, copy.deepcopy(model.state_dict())); v3, z3 = [v2[-1]], [zt[-1]]
    for ep in range(1, e3 + 1):
        model.train(); bn_eval()
        for i in torch.randperm(len(tr)).split(BS):
            loss = bce(model(Xtr[i]), ytr[i]) + penalty(gate, j["lam_sp"], j["lam_tv"])
            opt.zero_grad(); loss.backward(); opt.step()
        v = vauc(); v3.append(v); z3.append(gate.z.detach().numpy().copy())
        if v > best[0]:
            best = (v, ep, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2]); model.eval()
    m3 = gate_map(gate, None)
    jr = dict(val_auroc=best[0], best_epoch=best[1], test_auroc=tauc(), z_absmean=float(gate.z.detach().abs().mean()),
              mask_min=float(m3.min()), mask_max=float(m3.max()), agree_cont=agreement(m3, D["ref_cont"]))
    np.savez(outdir / f"{name(j)}.npz", S2=m2, J=m3, z2=np.array(zt), z3=np.array(z3), v2=np.array(v2), v3=np.array(v3))
    rec = dict(j, seconds=time.time() - t0, stage1_val_json=urec["val_auroc"], stage1_val_now=anchor_val,
               stage1_test=urec["test_auroc"], anchor_ok=anchor_val == urec["val_auroc"], S2=s2, J=jr)
    out.write_text(json.dumps(rec, indent=1))
    return name(j), rec


def make_jobs():
    return [{"seed": s, "fold": f, "lam_sp": sp, "lam_tv": tv}
            for s, f, sp, tv in itertools.product(SEEDS, range(N_FOLDS), SP_SET, TV_SET)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from revision.common import OUT
    if args.smoke:
        import torch
        torch.set_num_threads(args.threads)
        d = OUT / "jobs" / "ts_smoke"; d.mkdir(parents=True, exist_ok=True)
        for p in d.glob("*"):
            p.unlink()
        n, r = run_job({"seed": 2, "fold": 0, "lam_sp": 0.1, "lam_tv": 0.2}, d, e2=2, e3=2)
        print(json.dumps(r, indent=1)); return
    outdir = OUT / "jobs" / "ts"; outdir.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(); pending = [j for j in jobs if not (outdir / f"{name(j)}.json").exists()]
    print(f"ts: {len(jobs)} jobs, {len(pending)} pending, {args.workers}x{args.threads}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in pending}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                n, r = fu.result()
                print(f"[{i}/{len(pending)} {time.time()-t0:.0f}s] {n}: S2 val {r['S2']['val_auroc']:.3f} "
                      f"J val {r['J']['val_auroc']:.3f} ep {r['J']['best_epoch']} anchor {r['anchor_ok']}", flush=True)
            except Exception as e:
                print(f"FAILED {name(futs[fu])}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
