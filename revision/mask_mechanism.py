"""What is the WeatherBench mask, mechanically? (follow-up to the 2026-11-23 finding that the gate
logits barely move: |z| ~ 0.02-0.10, mask range ~0.495-0.505, so the mask gates nothing.)

Inference being tested: logits that drift a few hundredths from zero are the accumulated loss gradient
with respect to the mask, i.e. a training-averaged, TV-smoothed gradient x input attribution -- which
would explain why the TV-Mask ties saliency on WeatherBench.

For each fold, REPLAY the `epoch` study's `baseline` fit exactly (same seed, same code path as
revision/common.fit) up to its selected epoch, recording per step:
  g_data = d BCE / d z          (the data's push on each tile's logit)
  g_pen  = d penalty / d z      (sparsity + TV)
Checks and comparisons, all at the 8x16 tile resolution of the mask:
  0. EXACTNESS: replayed z must equal the saved model's gate.z, else nothing below counts.
  1. decomposition: corr(z, -sum g_data) vs corr(z, -sum g_pen); and corr(z, -g_data at step 0)
  2. gradient coherence per tile, |sum g| / sum |g|, against the random-walk value for that many steps
  3. corr(z, attribution) for attributions of the SAME gated model at the selected checkpoint:
     |gradient x input|, signed loss-weighted gradient x input (= d BCE / d mask), |saliency|;
     plus the UNGATED model's saliency (the comparison in the paper) and the reference.
Writes revision/results/mask_mechanism.json and .txt.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from revision.common import (ARCHES, OUT, auroc, load_raw, make_folds, make_gate, penalty,  # noqa: E402
                             prepare, tau_at)

PICKS = {0: 0.5, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.5, 5: 0.2}
LAM_SP, SEED, BS = 0.1, 0, 64
E = OUT / "jobs" / "epoch"
lines = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def tile(m):                                   # 32x64 -> 8x16, the mask's own resolution
    return m.reshape(8, 4, 16, 4).mean((1, 3))


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def replay(D, fold, lam_tv, stop_epoch):
    """Identical to revision.common.fit's loop (argmax rule, fixed40 tau, no weight decay), plus
    gradient bookkeeping that does not consume randomness."""
    X, y, f = D["X"], D["y"], D["fold"]
    tr = f["train"]
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    torch.manual_seed(SEED); np.random.seed(SEED)
    gate = make_gate("tvmask_4x4", D["H"], D["W"], "l1")
    model = ARCHES["c16_32"](D["H"], D["W"], gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    sum_gd = torch.zeros_like(gate.z); sum_abs_gd = torch.zeros_like(gate.z)
    sum_gp = torch.zeros_like(gate.z); g0 = None; steps = 0
    for ep in range(stop_epoch + 1):
        gate.tau = tau_at("fixed40", ep, 40)
        model.train()
        for i in torch.randperm(len(tr)).split(BS):
            ld = bce(model(Xtr[i]), ytr[i]); lp = penalty(gate, LAM_SP, lam_tv)
            gd, = torch.autograd.grad(ld, gate.z, retain_graph=True)
            gp, = torch.autograd.grad(lp, gate.z, retain_graph=True)
            if g0 is None:
                g0 = gd.detach().clone()
            sum_gd += gd.detach(); sum_abs_gd += gd.detach().abs(); sum_gp += gp.detach()
            loss = ld + lp
            opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        auroc(model, X[f["val"]])                # mirrors fit(): eval pass each epoch (no RNG use)
    model.eval()
    return model, gate, dict(sum_gd=sum_gd.numpy(), sum_abs_gd=sum_abs_gd.numpy(),
                             sum_gp=sum_gp.numpy(), g0=g0.numpy(), steps=steps)


def attributions(model, D, n=1000):
    """Attributions of the SAME gated model at the selected checkpoint, on validation inputs."""
    va = D["fold"]["val"]
    idx = va[:: max(1, len(va) // n)][:n]
    x = torch.tensor(D["X"][idx]).requires_grad_(True)
    yy = torch.tensor(D["y"][idx]).view(-1, 1)
    logit = model(x)
    gx, = torch.autograd.grad(logit.sum(), x)                       # d f / d x
    x2 = x.detach().clone().requires_grad_(True)
    lossv = nn.functional.binary_cross_entropy_with_logits(model(x2), yy, reduction="sum")
    gl, = torch.autograd.grad(lossv, x2)                            # d loss / d x
    xn = x.detach()
    return {"|grad x input|": (gx * xn).abs().mean((0, 1)).numpy(),
            "signed loss-grad x input (= dBCE/dmask)": -(gl * xn).sum((0, 1)).numpy(),
            "|saliency| (gated model)": gx.abs().mean((0, 1)).numpy()}


def main():
    torch.set_num_threads(3)        # the epoch study ran 3 threads/worker; CPU reduction order depends on it
    raw = load_raw(); folds = make_folds(raw["time"])
    res = {}
    for fold in range(6):
        tv = PICKS[fold]
        rec = json.loads((E / f"tvmask_4x4_baseline_f{fold}_tv{tv:g}.json").read_text())
        saved = torch.load(E / f"tvmask_4x4_baseline_f{fold}_tv{tv:g}.pt", map_location="cpu")
        D = prepare(raw, folds[fold])
        model, gate, g = replay(D, fold, tv, rec["best_epoch"])
        z = gate.z.detach().numpy(); zs = saved["gate.z"].numpy()
        exact = float(np.abs(z - zs).max())
        A = attributions(model, D)
        ung = np.load(E / f"ungated_baseline_f{fold}_tv0_posthoc.npz")
        T = int(g["steps"])
        coh = np.abs(g["sum_gd"]) / np.maximum(g["sum_abs_gd"], 1e-30)
        r = {"epoch": rec["best_epoch"], "steps": T, "replay_max_abs_diff": exact,
             "z_absmean": float(np.abs(z).mean()),
             "corr_z_data": corr(z, -g["sum_gd"]), "corr_z_pen": corr(z, -g["sum_gp"]),
             "corr_z_step0": corr(z, -g["g0"]),
             "coherence_mean": float(coh.mean()), "coherence_randomwalk": float(np.sqrt(2 / (np.pi * T))),
             "net_data_vs_pen": float(np.abs(g["sum_gd"]).mean() / max(np.abs(g["sum_gp"]).mean(), 1e-30))}
        for k, v in A.items():
            r[f"corr_z_{k}"] = corr(z, tile(v))
        r["corr_z_ungated_saliency"] = corr(z, tile(ung["saliency"]))
        r["corr_z_reference"] = corr(z, tile(D["ref_cont"]))
        r["corr_gatedgradxinput_reference"] = corr(tile(A["|grad x input|"]), tile(D["ref_cont"]))
        r["corr_ungatedsal_reference"] = corr(tile(ung["saliency"]), tile(D["ref_cont"]))
        res[fold] = r
        p(f"fold {fold}: epoch {r['epoch']} ({T} steps)  replay exact? max|dz| = {exact:.2e}")

    p("")
    p("0. EXACTNESS: " + ("PASS -- replay reproduces every saved mask" if all(r["replay_max_abs_diff"] < 1e-6 for r in res.values())
                         else "FAIL -- results below are not about the saved models"))
    keys = [("corr_z_data", "z vs accumulated DATA gradient (-sum dBCE/dz)"),
            ("corr_z_pen", "z vs accumulated PENALTY gradient"),
            ("corr_z_step0", "z vs data gradient at the FIRST step"),
            ("coherence_mean", "gradient sign coherence |sum g|/sum|g|"),
            ("coherence_randomwalk", "  ... random-walk value for that many steps"),
            ("net_data_vs_pen", "net data push / net penalty push"),
            ("corr_z_|grad x input|", "z vs |gradient x input|, same gated model"),
            ("corr_z_signed loss-grad x input (= dBCE/dmask)", "z vs signed loss-grad x input, same model"),
            ("corr_z_|saliency| (gated model)", "z vs |saliency|, same gated model"),
            ("corr_z_ungated_saliency", "z vs UNGATED saliency (the paper's comparison)"),
            ("corr_z_reference", "z vs reference (tile level)"),
            ("corr_gatedgradxinput_reference", "|grad x input| of gated model vs reference"),
            ("corr_ungatedsal_reference", "ungated saliency vs reference (tile level)")]
    p("")
    p(f"{'quantity':<52}" + "".join(f"  f{f}" + " " * 2 for f in range(6)) + "   mean")
    for k, lab in keys:
        v = [res[f][k] for f in range(6)]
        p(f"{lab:<52}" + "".join(f"{x:>+6.2f}" for x in v) + f"  {np.mean(v):+.3f}")
    (OUT / "mask_mechanism.json").write_text(json.dumps(res, indent=1))
    (OUT / "mask_mechanism.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
