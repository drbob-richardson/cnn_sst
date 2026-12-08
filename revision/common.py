"""Shared pipeline for the Environmetrics revision (WeatherBench precipitation task).

Changes relative to the submitted scripts in masking/ (see revision/RESPONSE_TRACKER.md):
  - D1  leave-2-year-block-out cross-validation over 2010-2021 (test block f, validation block f+1)
  - D2  buffers: samples within GAP_DAYS + lead of a higher-priority block are dropped (test > val > train)
  - B3  climatology and tercile threshold fitted on the TRAINING block only
  - B1  fit() restores the best-validation checkpoint (the old fit() returned the final-epoch model)
  - B4  post-hoc / attention maps computed on VALIDATION inputs, never test inputs
  - D3  sparsity term selectable: "l1" = mean(m) (revision default) or "l2" = mean(m^2) (submitted)

Usage: imported by revision/*.py scripts (run from the cnn_sst repo root).
"""

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from captum.attr import Saliency, IntegratedGradients, GradientShap, LayerGradCam, LayerAttribution
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from masking.sst_masking import MaskGate  # noqa: E402
from masking.sim_attribution_benchmark import L0Gate, STGGate, SpatialAttnGate  # noqa: E402
from masking.wb_mask import GatedFlatCNN  # noqa: E402

ZCACHE = REPO / "results" / "wb_z500.npz"
PCACHE = REPO / "results" / "wb_precip_box.npz"
OUT = REPO / "revision" / "results"
TGT_LAT, TGT_LON = (40, 58), (200, 245)
YEARS = (2010, 2021)
BLOCK_YEARS = 2
GAP_DAYS = 14
STEPS_PER_DAY = 4
LAM_SP, LAM_TV = 1e-2, 5e-2          # submitted operating point; re-selected on validation in the revision


# --------------------------------------------------------------------------- data
def load_raw(precip_cache=None):
    """precip_cache: alternative target-region series (e.g. results/wb_precip_box_eu.npz for region 2)."""
    d = np.load(ZCACHE)
    precip = np.load(precip_cache or PCACHE)["precip"]
    T = min(len(d["z"]), len(precip))
    return {"z": d["z"][:T], "month": d["month"][:T], "time": d["time"][:T].astype("datetime64[h]"),
            "lat": d["lat"], "lon": d["lon"], "precip": precip[:T]}


def make_folds(time, lead_days=2, block_years=BLOCK_YEARS, gap_days=GAP_DAYS):
    """Leave-block-out folds over calendar-year blocks, with buffers between roles.

    Sample t uses the input at time[t] and the 24h precipitation ending at time[t + lead]. A sample is
    dropped from a lower-priority role if its input time lies within gap_days + lead_days of any
    higher-priority sample (priority test > val > train), so no label window straddles a boundary.
    Returns a list of dicts of index arrays into the first N = T - lead*4 samples.
    """
    N = len(time) - lead_days * STEPS_PER_DAY
    t = time[:N]
    year = t.astype("datetime64[Y]").astype(int) + 1970
    block = (year - YEARS[0]) // block_years
    nb = int(block.max()) + 1
    buf = np.timedelta64((gap_days + lead_days) * 24, "h")
    hours = t.astype("int64")
    folds = []
    for f in range(nb):
        role = np.where(block == f, 2, np.where(block == (f + 1) % nb, 1, 0))     # 2 test, 1 val, 0 train
        keep = np.ones(N, bool)
        for hi in (2, 1):
            th = np.sort(hours[role == hi])
            pos = np.searchsorted(th, hours)
            left = np.abs(hours - th[np.clip(pos - 1, 0, len(th) - 1)])
            right = np.abs(th[np.clip(pos, 0, len(th) - 1)] - hours)
            near = np.minimum(left, right) <= buf.astype("int64")
            keep &= ~((role < hi) & near)
        folds.append({"fold": f, "train": np.where(keep & (role == 0))[0],
                      "val": np.where(keep & (role == 1))[0], "test": np.where(keep & (role == 2))[0],
                      "test_years": (YEARS[0] + f * block_years, YEARS[0] + f * block_years + block_years - 1),
                      "dropped": int((~keep).sum())})
    return folds


def prepare(raw, fold, lead_days=2):
    """Train-only climatology and threshold; returns arrays indexed like the fold indices."""
    k = lead_days * STEPS_PER_DAY
    z, month, precip = raw["z"], raw["month"], raw["precip"]
    N = len(z) - k
    tr = fold["train"]
    clim = np.stack([z[tr][month[tr] == m].mean(0) for m in range(1, 13)])
    X = (z[:N] - clim[month[:N] - 1]).astype(np.float32)[:, None]
    ptgt = precip[k:k + N]
    thr = np.quantile(ptgt[tr], 2 / 3)
    y = (ptgt > thr).astype(np.float32)
    H, W = X.shape[2], X.shape[3]
    Xc = X[tr, 0].reshape(len(tr), -1)
    ref_cont = np.abs(np.corrcoef(np.vstack([Xc.T, ptgt[tr]]))[-1, :-1]).reshape(H, W)
    ref_bin = np.abs(np.corrcoef(np.vstack([Xc.T, y[tr]]))[-1, :-1]).reshape(H, W)   # point-biserial (R1.4a)
    return {"X": X, "y": y, "ptgt": ptgt, "persist": precip[:N].astype(np.float32), "thr": float(thr),
            "ref_cont": ref_cont, "ref_bin": ref_bin, "fold": fold, "H": H, "W": W}


# --------------------------------------------------------------------------- methods
class MaskGateR(MaskGate):
    """MaskGate with a selectable sparsity norm. TV is normalized by the number of mask cells (as submitted)."""
    def __init__(self, H, W, tile=1, sp_norm="l1"):
        super().__init__(H, W, tile)
        self.sp_norm = sp_norm

    def penalty(self, lam_sp, lam_tv):
        m = self.small()
        tv = (m[:, 1:] - m[:, :-1]).abs().sum() + (m[1:, :] - m[:-1, :]).abs().sum()
        sp = m.mean() if self.sp_norm == "l1" else (m ** 2).mean()
        return lam_sp * sp + lam_tv * tv / m.numel()


# --------------------------------------------------------------------------- architectures (D8 / R2.4)
class GatedPoolCNN(nn.Module):
    """Same conv body as GatedFlatCNN, but the head average-pools to a coarse (4, 8) grid before the
    linear layer instead of flattening the full feature map. Pooling to (4, 8) rather than (1, 1)
    keeps position information, which a global average pool would destroy. Pre-committed as the one
    head variant of the architecture study (revision/PRECOMMIT_ARCH_TAU.md)."""

    def __init__(self, H, W, gate=None, channels=(16, 32), out=(4, 8)):
        super().__init__()
        self.gate = gate
        chs = [1] + list(channels); layers = []
        for i in range(len(chs) - 1):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, padding=1), nn.BatchNorm2d(chs[i + 1]),
                       nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(out)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(channels[-1] * out[0] * out[1], 1))

    def forward(self, x):
        if self.gate is not None:
            x, _ = self.gate(x)
        return self.head(self.pool(self.features(x)).flatten(1))


class GatedActCNN(nn.Module):
    """GatedFlatCNN with a configurable activation (capacity/activation sweep,
    PRECOMMIT_CAPACITY_ACT.md). Same layer order as GatedFlatCNN, so with nn.ReLU it is the same model."""

    def __init__(self, H, W, gate=None, channels=(16, 32), act=nn.ReLU):
        super().__init__()
        self.gate = gate
        chs = [1] + list(channels); layers = []
        for i in range(len(chs) - 1):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, padding=1), nn.BatchNorm2d(chs[i + 1]),
                       act(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            fd = self.features(torch.zeros(1, 1, H, W)).flatten(1).shape[1]
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(fd, 1))

    def forward(self, x):
        if self.gate is not None:
            x, _ = self.gate(x)
        return self.head(self.features(x).flatten(1))


class GatedLinear(nn.Module):
    """Capacity floor: gated input -> dropout -> linear. No convolution, so no Grad-CAM."""

    def __init__(self, H, W, gate=None):
        super().__init__()
        self.gate = gate
        self.features = nn.Sequential()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(H * W, 1))

    def forward(self, x):
        if self.gate is not None:
            x, _ = self.gate(x)
        return self.head(x.flatten(1))


# name -> builder(H, W, gate). "c16_32" MUST construct exactly GatedFlatCNN(H, W, gate) so that
# every result recorded before 2026-11-20 reproduces bit for bit.
class GatedRegCNN(nn.Module):
    """GatedFlatCNN with switchable regularisers (PRECOMMIT_REG.md). With the defaults (bn=True,
    head_drop=0.3, drop2d=0.0) it builds the same modules in the same order as GatedFlatCNN, so the
    same seed gives the same model (checked bit for bit before the study ran)."""

    def __init__(self, H, W, gate=None, channels=(16, 32), bn=True, head_drop=0.3, drop2d=0.0):
        super().__init__()
        self.gate = gate
        chs = [1] + list(channels); layers = []
        for i in range(len(chs) - 1):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, padding=1)]
            if bn:
                layers += [nn.BatchNorm2d(chs[i + 1])]
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            if drop2d > 0:
                layers += [nn.Dropout2d(drop2d)]
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            fd = self.features(torch.zeros(1, 1, H, W)).flatten(1).shape[1]
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(fd, 1))

    def forward(self, x):
        if self.gate is not None:
            x, _ = self.gate(x)
        return self.head(self.features(x).flatten(1))


ARCHES = {
    "c8":        lambda H, W, g: GatedFlatCNN(H, W, g, channels=(8,)),
    "c16_32":    lambda H, W, g: GatedFlatCNN(H, W, g),
    "c16_32_64": lambda H, W, g: GatedFlatCNN(H, W, g, channels=(16, 32, 64)),
    "pool48":    lambda H, W, g: GatedPoolCNN(H, W, g),
    # capacity / activation sweep (PRECOMMIT_CAPACITY_ACT.md)
    "linear":      lambda H, W, g: GatedLinear(H, W, g),
    "d1_w4":       lambda H, W, g: GatedFlatCNN(H, W, g, channels=(4,)),
    "d1_w8":       lambda H, W, g: GatedFlatCNN(H, W, g, channels=(8,)),
    "d1_w16":      lambda H, W, g: GatedFlatCNN(H, W, g, channels=(16,)),
    "d2_w8":       lambda H, W, g: GatedFlatCNN(H, W, g, channels=(8, 8)),
    "d2_w16":      lambda H, W, g: GatedFlatCNN(H, W, g, channels=(16, 16)),
    "d2_w32":      lambda H, W, g: GatedFlatCNN(H, W, g, channels=(32, 32)),
    "c16_32_gelu": lambda H, W, g: GatedActCNN(H, W, g, channels=(16, 32), act=nn.GELU),
    "c16_32_tanh": lambda H, W, g: GatedActCNN(H, W, g, channels=(16, 32), act=nn.Tanh),
    # regularisation study (PRECOMMIT_REG.md)
    "reg_anchor":  lambda H, W, g: GatedRegCNN(H, W, g),
    "reg_nobn":    lambda H, W, g: GatedRegCNN(H, W, g, bn=False),
    "reg_nodrop":  lambda H, W, g: GatedRegCNN(H, W, g, head_drop=0.0),
    "reg_hd05":    lambda H, W, g: GatedRegCNN(H, W, g, head_drop=0.5),
    "reg_sd01":    lambda H, W, g: GatedRegCNN(H, W, g, drop2d=0.1),
    "reg_sd03":    lambda H, W, g: GatedRegCNN(H, W, g, drop2d=0.3),
}
ARCH_DEFAULT = "c16_32"


def tau_at(sched, ep, epochs):
    """Gate temperature schedules (R2.S6, R2.S7). "fixed40" is the behaviour of every run recorded
    before 2026-11-20: linear 2.0 -> 0.01 across the whole budget."""
    if sched == "fixed40":
        return 2.0 - 1.99 * (ep / (epochs - 1))
    if sched == "fast20":                       # sharp by epoch 20, then held
        return max(0.01, 2.0 - 1.99 * (ep / 19))
    if sched == "const05":
        return 0.5
    if sched == "const10":
        return 1.0
    raise ValueError(f"unknown tau schedule {sched!r}")


def auroc_block_se(y, p, block=120, reps=200, seed=0):
    """Moving-block bootstrap SE of a validation AUROC. Blocks of 120 six-hourly steps = 30 days, 200
    resamples -- the same resampling scheme rule_1se.py uses for validation S, so the epoch rule and
    the penalty rule are calibrated the same way."""
    rng = np.random.default_rng(seed)
    n = len(y)
    nb = max(1, n // block)
    out = []
    for _ in range(reps):
        starts = rng.integers(0, max(1, n - block), size=nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        out.append(roc_auc_score(yy, p[idx]))
    return float(np.std(out)) if len(out) > 1 else 0.0


EPOCH_RULES = ("argmax", "1se", "final")


TAU_SCHEDS = ("fixed40", "fast20", "const05", "const10")
TAU_DEFAULT = "fixed40"


def make_gate(name, H, W, sp_norm="l1"):
    if name == "ungated":
        return None
    if name.startswith("tvmask_"):
        tile = {"pixel": 1, "2x2": 2, "4x4": 4}[name.split("_")[1]]
        return MaskGateR(H, W, tile, sp_norm)
    return {"L0_gate": L0Gate, "STG_gate": STGGate, "attention": SpatialAttnGate}[name](H, W)


def penalty(gate, lam_sp, lam_tv):
    if isinstance(gate, MaskGateR):
        return gate.penalty(lam_sp, lam_tv)
    if isinstance(gate, (L0Gate, STGGate)):
        return lam_sp * gate.reg_loss()                  # lam_sp doubles as the L0/STG sparsity weight (tuned)
    return torch.tensor(0.0)


def gate_map(gate, Xval_t):
    if isinstance(gate, MaskGateR):
        return gate.importance()
    if isinstance(gate, SpatialAttnGate):
        return gate.importance_map(Xval_t)
    return gate.importance_map()


def auroc(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy().ravel()


def fit(name, D, seed, lam_sp=LAM_SP, lam_tv=LAM_TV, sp_norm="l1", epochs=40, bs=64, n_map=400,
        arch=ARCH_DEFAULT, tau_sched=TAU_DEFAULT, epoch_rule="argmax", tau0=2.0,
        tau_epochs=None, weight_decay=0.0, traj=False, pen_warm=0.0):
    """Train one method on a fold; early-stop on validation AUROC and RESTORE that checkpoint (fixes B1)."""
    X, y, f = D["X"], D["y"], D["fold"]
    tr, va, te = f["train"], f["val"], f["test"]
    Xtr, ytr = torch.tensor(X[tr]), torch.tensor(y[tr]).view(-1, 1)
    torch.manual_seed(seed); np.random.seed(seed)
    gate = make_gate(name, D["H"], D["W"], sp_norm)
    model = ARCHES[arch](D["H"], D["W"], gate)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    best_va, best_state, best_ep, best_tau = -1.0, None, -1, None
    hist = []                      # (val_auroc, state, tau, val_preds) per epoch, for epoch_rule
    tau_n = epochs if tau_epochs is None else tau_epochs
    spe = int(np.ceil(len(tr) / bs)); gstep = 0   # pen_warm: penalty ramps 0 -> 1 linearly over pen_warm epochs (PRECOMMIT_WARM.md)
    T = None
    if traj:                       # per-epoch record for the trajectory readouts (PRECOMMIT_REG.md)
        T = {"val": [], "test": [], "z": [], "zmean": [], "sal": []}
        Xm_t = torch.tensor(X[va][:: max(1, len(va) // n_map)][:n_map])
        has_z = isinstance(gate, MaskGate)
        if has_z:
            zsum = torch.zeros_like(gate.z); nstep = 0
    for ep in range(epochs):
        if hasattr(gate, "tau"):
            gate.tau = tau_at(tau_sched, ep, tau_n) if tau0 == 2.0 else \
                max(0.01, tau0 - (tau0 - 0.01) * (ep / max(1, tau_n - 1)))
        model.train()
        for i in torch.randperm(len(tr)).split(bs):
            pen = penalty(gate, lam_sp, lam_tv) if gate is not None else 0.0
            if pen_warm > 0 and gate is not None:
                pen = pen * min(1.0, gstep / (pen_warm * spe))
            gstep += 1
            loss = bce(model(Xtr[i]), ytr[i]) + pen
            opt.zero_grad(); loss.backward(); opt.step()
            if traj and has_z:
                with torch.no_grad():
                    zsum += gate.z.detach(); nstep += 1
        pv = auroc(model, X[va])
        va_auc = roc_auc_score(y[va], pv)
        if traj:
            T["val"].append(va_auc); T["test"].append(roc_auc_score(y[te], auroc(model, X[te])))
            if has_z:
                T["z"].append(gate.z.detach().numpy().copy()); T["zmean"].append((zsum / nstep).numpy().copy())
            elif gate is None:
                inp = Xm_t.clone().requires_grad_(True)
                T["sal"].append(Saliency(model).attribute(inp, target=0).detach().abs().mean(dim=(0, 1)).numpy())
        if epoch_rule != "argmax":
            hist.append((va_auc, copy.deepcopy(model.state_dict()), getattr(gate, "tau", None), pv))
        if va_auc > best_va:
            best_va, best_ep = va_auc, ep
            best_state = copy.deepcopy(model.state_dict())
            best_tau = getattr(gate, "tau", None)
    last_te = roc_auc_score(y[te], auroc(model, X[te]))              # final-epoch model (what B1 returned)
    if epoch_rule == "1se":
        # latest epoch statistically tied with the best on validation AUROC (mirrors the penalty
        # 1-SE rule, which takes the most regularized tied configuration; here "latest" = the gate
        # that has had the most training). Pre-committed in PRECOMMIT_EPOCH_TAU2.md.
        bi = int(np.argmax([h[0] for h in hist]))
        se = auroc_block_se(y[va], hist[bi][3])
        tied = [i for i, h in enumerate(hist) if h[0] >= hist[bi][0] - se]
        pick = max(tied)
        best_va, best_state, best_tau, best_ep = hist[pick][0], hist[pick][1], hist[pick][2], pick
        epoch_se = se
    elif epoch_rule == "final":
        best_va, best_state, best_tau, best_ep = hist[-1][0], hist[-1][1], hist[-1][2], len(hist) - 1
        epoch_se = None
    else:
        epoch_se = None
    model.load_state_dict(best_state)
    if best_tau is not None:
        gate.tau = best_tau
    model.eval()
    Xmap = torch.tensor(X[va][:: max(1, len(va) // n_map)][:n_map])
    imap = None if gate is None else gate_map(gate, Xmap)
    return {"model": model, "val_auroc": best_va, "best_epoch": best_ep,
            "test_auroc": roc_auc_score(y[te], auroc(model, X[te])), "test_auroc_final_epoch": last_te,
            "imap": imap, "Xmap": Xmap, "arch": arch, "tau_sched": tau_sched,
            "epoch_rule": epoch_rule, "epoch_se": epoch_se, "tau0": tau0, "tau_epochs": tau_n,
            "weight_decay": weight_decay, "pen_warm": pen_warm,
            "tau_at_best": None if best_tau is None else float(best_tau),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "binariness": None if imap is None else float(np.mean(np.abs(imap - 0.5) > 0.10)),
            "traj": None if T is None else {k: np.array(v) for k, v in T.items() if len(v)}}


def posthoc(model, Xmap):
    """Post-hoc maps (mean |attribution|) on validation inputs."""
    model.eval(); inp = Xmap.clone().requires_grad_(True); base = torch.zeros_like(inp)
    out = {"saliency": Saliency(model).attribute(inp, target=0),
           "integrated_grad": IntegratedGradients(model).attribute(inp, baselines=base, target=0),
           "gradient_shap": GradientShap(model).attribute(inp, baselines=base, target=0, n_samples=8, stdevs=0.1)}
    out = {k: v.detach().abs().mean(dim=(0, 1)).numpy() for k, v in out.items()}
    convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
    if convs:                                   # the `linear` arm has no convolution, so no Grad-CAM
        gc = LayerGradCam(model, convs[-1]).attribute(inp, target=0)
        out["grad_cam"] = LayerAttribution.interpolate(gc, tuple(Xmap.shape[2:])).detach().relu().mean(dim=(0, 1)).numpy()
    return out


# --------------------------------------------------------------------------- scoring
def agreement(imp, ref):
    """Pearson, Spearman, top-10% IoU between |importance| and a reference map (all scale-invariant)."""
    a, b = np.abs(imp).ravel(), np.abs(ref).ravel()
    k = max(1, int(0.10 * a.size))
    ai, bi = set(np.argsort(a)[-k:]), set(np.argsort(b)[-k:])
    return {"pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b).correlation),
            "iou10": len(ai & bi) / len(ai | bi)}


def coarsen(m, tile=4):
    """Average a map over tile x tile blocks and expand back (spatial-averaging control, D9)."""
    H, W = m.shape
    h, w = -(-H // tile), -(-W // tile)
    pad = np.pad(m, ((0, h * tile - H), (0, w * tile - W)), mode="edge")
    c = pad.reshape(h, tile, w, tile).mean((1, 3))
    return np.repeat(np.repeat(c, tile, 0), tile, 1)[:H, :W]
