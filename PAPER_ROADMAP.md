# Paper Roadmap — Interpretable Spatial Masking for SST/ENSO Forecasting

**Target venue:** *Environmetrics* (statistical framing).
**Core thesis:** Spatial dependence makes attribution ill-posed (credit is ambiguous among
correlated neighbouring cells); a **total-variation + sparsity penalty on a learned,
in-model spatial mask** (= structured-sparsity attribution; TV ↔ fused-lasso ↔ MRF prior)
yields more **faithful** attributions. Demonstrated on **synthetic ground truth** (method
comparison) and validated on **ENSO** against a **fused-lasso + correlation statistical
reference** and known physics.
**Contributions (the claims we stand on):**
1. **Faithful interpretability** — the TV+sparsity in-model mask recovers true drivers more faithfully than post-hoc and non-TV learned baselines (synthetic ground truth).
2. **Tiling = efficiency knob** — tiled masks match pixel/no-gate **predictive accuracy and AUROC at ~250× less training cost**.
**Explicit NON-goal:** improving predictive accuracy. The mask is for interpretability + efficiency, *not* better forecasts — do not make or imply a prediction-improvement claim.

**Decided:** fused lasso, **no Bayes**. Bayesian/MCMC dropped (intractable at SST resolution;
fused lasso is the tractable, conceptually-matched sibling of the TV mask).

## Owner legend
- ✅ **Claude** — straight-through: I implement/run/draft autonomously; you spot-check after.
- ⏸ **Approval** — I stop for your expert sign-off (before and/or after).
- 🚦 **Gate** — go/no-go that depends on results; **your call** whether to proceed.

---

## Phase 0 — Lock framing & claims  *(DECIDED 2026-06-04)*
- [x] ⏸ Target = **Environmetrics** + structured-sparsity framing. *(AIES / Env. Data Science remain fallbacks.)*
- [x] ⏸ Thesis direction approved as the route to explore (the spatial-dependence + TV-faithfulness message above). Formal **claim list** still to be drafted/signed off (revisited in Phase 5 claims audit).
- [x] ⏸ Scope = **one paper** (sims + ENSO triangulation). No split.

### Future follow-ups — OUT OF SCOPE for this paper (do not pull in)
- **3D CNNs on environmental models** to uncover important *temporal nonlinear functionals* (separate paper, author already working on it).
- **Health longitudinal forecasting** (separate paper).
- *Implication:* keep this paper's masking strictly **spatial** (2D); resist scope-creep toward temporal-functional or longitudinal extensions.

## Phase 1 — Literature & positioning
- [ ] ✅ Run a **focused, verified** deep-research pass on geoscience XAI SOTA (confirm Toms & Barnes 2020 JAMES, Barnes 2020, **Mamalakis et al. 2022/23 fidelity benchmarks**, McGovern 2019; surface 2023–25 work; check whether TV/spatial-smoothness attribution already exists in geoscience).
- [ ] ✅ Assemble the **must-cite + distinguish** list: TVmax (Martins 2020), STG (Yamada 2020), L2X, INVASE, L0 (Louizos), Fong–Vedaldi, Mamalakis, Toms&Barnes.
- [ ] ⏸ Approve the **"how we differ" positioning** paragraph (esp. vs. TVmax and vs. Mamalakis).

## Phase 2 — Code consolidation & reproducibility
- [ ] ⏸ **Locate or authorize reconstruction of the missing El Niño driver** `learn_pixel_masks_loop_serial.py` (produced your Figs 5–7; not on disk). *Biggest risk in the plan* — see Risks below.
- [ ] ✅ Integrate the masking code into `masking/` (sim_1 done; reconstruct/clean the El Niño trainer; config-driven, seeded).
- [x] ✅ Aggregate existing ENSO results (`write_up/results/_aggregated/`). **Finding (2026-06-04):** results are *weak* — F1 collapses to **0.000 for all gates at leads ≥9** (degenerate all-negative classifiers), accuracy is base-rate (0.67–0.79), AUROC mostly 0.6–0.7. Only **lead 3** (F1 ~0.53–0.67, AUROC ~0.85) and partially **lead 6** discriminate. **The mask does not improve prediction** (mean F1: none 0.142, pixel 0.119, tile_2x2 0.133, tile_4x4 0.074); pixel gate costs ~250–300× more for no gain. Single run each (no seeds). *(Note: `collect_elnino_results.py` leaderboard has an F1 parse-key bug — reads `f1`/prints nan; patch later.)*
- [ ] ⏸ Review **text-vs-metrics discrepancies** — CONFIRMED: §6 numbers don't match files (e.g., pixel lead-6 text 0.709 vs file 0.718; tile_4x4 lead-6 text 0.728 vs file 0.786) and the "pixel improves accuracy" claim is unsupported. Decide handling.
- [x] 🚦 **EARLY GATE — RESOLVED (2026-06-04):** prediction-improvement is *not* a claim, so no heavy ENSO rehab. **Decision: option (B+light).** ENSO becomes (i) an interpretability illustration at the **working leads (3, partly 6)** where the model discriminates, and (ii) the **tiling efficiency demonstration** (accuracy + AUROC + train-time by gate, at working leads, with a few seeds for error bars). Simulations carry the primary evidence. Do NOT headline accuracy averaged over degenerate long leads.

## Phase 3 — Simulations: our method vs. existing methods  *(primary evidence)*
- [x] ⏸ **Baseline set APPROVED** (no fused-lasso in sims): post-hoc = saliency/IG/Grad-CAM/gradient-SHAP; learned = L0/STG + CBAM-style spatial attention; ablation = our mask ±TV.
- [x] ✅ **Spurious-correlation regime** (`masking/sim_spurious.py`, `results/sim_spurious.csv`, figs in `write_up/sim_spurious_*.png`). **NEGATIVE / IMPORTANT FINDING (2026-06-04):** our TV+sparsity mask is **captured by the cheap spurious shortcut** (IoU_causal **0.057**, IoU_spurious 0.409) while post-hoc **IG/SHAP correctly localize the causal region** (0.71). **This is the OPPOSITE of the paper's current §4 claim** ("integrated gates better for causal interpretability"). Mechanism: sparsity rewards concentrating on the *cheapest* predictive region = the spurious blob; the causal XOR (two blobs) is more expensive. ⇒ **The "robust to spurious correlation / causal interpretability" claim does NOT hold as tested and must be re-examined or dropped.** (Design-dependent on spurious strength — see fork below.)
- [x] 🚦 **FORK — RESOLVED → (b) (2026-06-04):** **drop the spurious-correlation / "causal interpretability" claim.** The paper does NOT claim robustness to spurious correlation. Keep `sim_spurious.py` + figures as documentation; mention the shortcut-capture as a **one-paragraph limitation** in §Discussion. Sim-1 (modular TV + frontier) carries the simulation evidence. *User may revisit option (a) — the flip_p characterization — later while thinking about WHY the capture happens.*
- **§4 ACTION:** the current paper's §4 (Strip-and-Noise / spurious-correlation study, Tables 2–3, Figs 2–4) asserts the now-refuted claim → **rewrite or remove §4** when we get to writing; do not carry its "integrated gates resist spurious correlation" takeaway.
- [ ] ⏸ Approve adding a **linear-signal simulation regime** — *deferred*; first run uses the existing nonlinear XOR regime.
- [x] ✅ Implemented in `masking/sim_attribution_benchmark.py` (IoU + saliency-mass vs ground truth; **insertion/deletion deferred** — ground-truth IoU/mass is the cleaner primary metric).
- [x] ✅ Ran seeded study (15 seeds × 60 epochs) → `results/sim_attribution_benchmark.csv`.
- [x] ✅ Significance: paired Wilcoxon (ours+TV vs each) built into the runner.
- [x] 🚦 **GATE — PASSED (core hypothesis), with a nuance (2026-06-04):**
  - **TV ablation is decisive:** signal-IoU 0.453 (no-TV) → **0.747 (TV), p=0.0001**, distractor-IoU stays 0. TV improves faithful localization. ✅
  - **BUT ours is *not* the top localizer:** L0 (0.836) and STG (0.840) beat ours on signal-IoU (p=0.002) — *however they tank prediction* (STG acc 0.579/F1 0.276). Ours has the **best distractor suppression + best predictive accuracy** (0.716/0.62).
  - **Honest claim = trade-off**, not a clean sweep: "TV improves faithfulness; among distractor-suppressing methods ours uniquely preserves predictive skill." Do **not** claim best-localization.
- [x] ✅ **Modular ±TV factorial run** (`results/sim_attribution_benchmark_tv.csv`). **Finding (2026-06-04):** TV is **NOT** a universal modular prior as tested — it decisively helps only our sigmoid mask (IoU_sig 0.435→0.753, p=1e-4); marginal/ns for L0 (+0.02) & STG (+0.005), slightly negative for attention. Caveats: L0/STG near a **ceiling** (~0.84), single **untuned** λ_tv=5e-2, attention-TV formulation. ⇒ **Do NOT claim "TV improves all attribution methods."** Surviving claims: (1) TV essential to our mask (decisive ablation); (2) ours = best **faithfulness×accuracy** frontier point (IoU_sig 0.75, IoU_dis 0, acc 0.72; L0/STG match IoU but lose predictive skill).
- [x] 🚦 **FORK — RESOLVED via λ sweep** (`results/sim_lambda_sweep.csv`, 10 seeds):
  - **(a) Modular CONFIRMED (measured):** the factorial null was a **ceiling artifact**. Off the ceiling (weak sparsity) TV significantly improves L0 (+0.07, p=0.012) and STG (+0.13, p=0.008); benefit saturates at high sparsity. ⇒ **"TV is a general faithfulness prior across in-model gates (ours, L0, STG)" is now a supportable, measured claim.**
  - **(b) Frontier:** at matched F1, L0/STG still out-localize ours (IoU 0.84 vs 0.68) — *no* "we localize best" claim. BUT ours reaches **F1≈0.61** (IoU 0.73–0.80, distractor 0) which **L0/STG never exceed (~0.46 ceiling)**. ⇒ honest **Pareto** story: ours owns the high-accuracy region; sparsity-only gates own high-IoU/low-F1.
  - Caveats for limitations: single untuned λ_tv=5e-2 on the +TV side; modest absolute effects; one synthetic regime.
- **Does "ours" have an advantage? YES — significant (best-config, paired, 10 seeds):** ours F1 **0.633** vs L0 0.483 / STG 0.457 (**p=0.002**), and ours F1 > ungated baseline 0.539 (soft mask = helpful denoising; L0/STG can't exceed baseline). Cost: ours peak IoU 0.797 vs 0.845 (**p=0.043**, real deficit, must report). ⇒ **ours = faithful attribution at NO predictive cost; L0/STG = marginally better localization but collapse the predictor below baseline.** Keep ours.
- **Two contributions to write:** (1) **TV as a modular faithfulness prior** (helps L0/STG/ours, significant off the ceiling); (2) **our TV+sparsity sigmoid gate is the frontier sweet spot** — faithful attribution while keeping the predictor intact. (+ ENSO application + tiling efficiency.)

### SST CNN architecture investigation (2026-06-05)
- **Finding:** the naive/inherited CNN lost to a *basic* L2 logistic (0.92/0.79) because of **global average pooling discarding location** (dominant) + **batch 128 = 3 updates/epoch** (moderate) + **input dropout** (minor) + over-sizing. NOT a fundamental DL limitation.
- **Ablation** (`masking/sst_cnn_ablation.py`, `sst_arch_explore.py`): a compact CNN with **flatten head, batch 16, 2 conv, no input-dropout, early-stopped** reaches **0.90/0.77** — competitive with logistic (within ~0.02; logistic still marginally best → task is largely linear). GAP→flatten is the big lever; depth/weight-decay/pooling-variants neutral.
- **DECISION: adopt backbone = flatten head, 2 conv [16,32]+maxpool, bs16, no input-dropout, Adam 1e-3, ~120ep early-stop.** Honest SST framing: naive CNN < linear; ablation explains+fixes it; well-specified CNN matches the linear ceiling and adds faithful attribution.
- **TODO:** re-run mask/attribution (`sst_model_select`/`sst_methods_compare`) on the flatten backbone; regenerate ENSO figures/tables; rewrite §ENSO to this story (and the predictor-specification point gets even stronger).
- [ ] ⏸ (then) revisit the **linear-signal regime** + insertion/deletion metric.

## Phase 4 — ENSO application: rehab + statistical reference
- [ ] ⏸ Approve the **evaluation protocol**: data choice (`sst.mon.mean.nc` vs `sst_data.nc`), class-imbalance handling (weighting/threshold/report AUPRC+F1), multiple seeds + error bars.
- [x] ✅ **Statistical reference** (`masking/sst_statistical_reference.py` → `write_up/sst_statistical_reference.png`, `results/sst_statistical_reference.npz`). **Lagged-correlation map is clean & physical** (equatorial band at lead 3 broadening off-equator by lead 6). **Fused-lasso logistic is limited by collinearity** (p≫n; even with strong L1+TV it can't cleanly localize — itself an illustration of the attribution-under-dependence problem). ⇒ **use correlation as the primary reference; footnote the fused-lasso.**
- [x] ✅ **Masking driver RECONSTRUCTED** (`masking/sst_masking.py`, replaces the lost script): DeepCNN (5-conv) + pixel/2×2/4×4 gates + TV/sparsity + τ-anneal, on the 30×90 field. **Running** leads {3,6} × 4 seeds → `results/sst_masking.csv`, `results/sst_masking_maps.npz`, `write_up/sst_masks_vs_reference.png` (acc/F1/AUROC + mask↔correlation agreement). *Note: downsampled reconstruction; not byte-identical to the lost original.*
- [~] ✅ Agreement metric = Pearson(mask, |correlation|) on the common 30×90 grid (in the run above).
- [x] ✅ **Fixed methodology** (temporal holdout + real per-seed variation). Honest numbers: **lead 3 AUROC ~0.87 / F1 ~0.69** (good), **lead 6 AUROC ~0.65** (marginal — out-of-time 6-mo ENSO is hard).
- [x] ✅ **TV-weight sweep** (`masking/sst_tv_sweep.py`, `results/sst_tv_sweep.csv`, `write_up/sst_tv_sweep.png`). TV smooths masks as intended; **λ_tv=0.2 selected** (best mask↔correlation agreement at flat AUROC; λ=0.5 starts hurting AUROC). Final masks re-run at 0.2.
- [x] 🚦 **ENSO interpretability — honest verdict:** masks agree with the correlation reference **moderately at lead 6 (~0.5)** but **~0 at lead 3, robustly across all λ_tv.** *Why:* at lead 3 the ENSO signal is so strong/persistent across the equatorial Pacific that attribution is genuinely ill-posed — the mask need not (and does not) pin to the "true" band. **This is on-thesis** (it *demonstrates* attribution ambiguity under spatial dependence). **Decision: interpretability claim rests on the SIMULATIONS; ENSO = predictive result + statistical-reference comparison + honest discussion of the lead-3 ambiguity.** Do NOT claim "masks cleanly recover ENSO physics."
- **§ENSO ACTION:** rewrite §5–6 to this honest framing (predictive AUROC w/ error bars + temporal holdout; correlation-reference agreement at lead 6; lead-3 ambiguity as illustration). Drop old prediction-improvement claims + 0.25° figures (or cite 0.25° only for the tiling-runtime point). Tiling-efficiency: cite the **0.25°** timings (pixel ~600s vs tiled ~3s); at 30×90 all gates ~23s.
- [x] ✅ **DEFENSIBLE MODEL (3-way temporal split + selection)** (`masking/sst_model_select.py`; `results/sst_model_select_*.csv`). Train 60% / val 20% (selection) / **untouched test 20%** (report). **Selected a ~5k-param compact CNN; the inherited 288k DeepCNN generalizes WORST** (val AUROC 0.890 vs 0.874) — over-parameterization confirmed.
- [x] 🚦 **ENSO verdict CORRECTED (supersedes the lead-3-ambiguity claim above):** with the properly-sized model the **masks RECOVER the equatorial signal** — agreement **0.57–0.63 at lead 3** (was ~0 with the deep model!), 0.26–0.50 at lead 6. The earlier lead-3 non-agreement was a **model artifact** (over-param net fitting noise), NOT intrinsic ambiguity. New point: *faithful attribution presupposes a well-specified predictor.* Honest test-block prediction: AUROC lead 3 ≈ 0.82, lead 6 ≈ 0.62 (threshold F1/acc degraded by temporal shift → report AUROC). **§ENSO + Discussion + Abstract rewritten accordingly; paper compiles.**
- [ ] ⏸ **Expert physics check:** do the masks recover credible ENSO precursors, and are agreements/divergences with the statistical reference defensible? *(I can't supply this judgment.)*
- [ ] 🚦 **GATE:** Are the ENSO masks scientifically credible and is predictive performance honestly reportable (mask "at no predictive cost" is fine; degenerate classifiers are not)? **Your call to proceed.**
- [ ] ⏸ Decide: add a **robustness-to-missing-inputs / occlusion** experiment, or **drop that claim** from the abstract (currently unsupported).

## Phase 4.5 — WeatherBench application (the nonlinear, data-rich showcase ENSO can't be)
*Motivation:* ENSO is **near-linear** (logistic ≥ tuned CNN across architectures, batch sizes, depth, 3D-temporal, 4× ERSST data, rigorous ONI labels). A mask is only identifiable when the predictor genuinely depends on masked spatial structure AND can't compensate — i.e., on a **nonlinear** task. So we pivoted to WeatherBench 2 ERA5 (64×32, 1959–2021, public GCS, anonymous) for a genuinely nonlinear regime with abundant data. Task: from the **global Z500 anomaly field** predict a mid-latitude target region (N-Pacific/NW-N-America storm track) outcome `lead` days ahead; train-only monthly climatology, strict 3-way temporal split. Scripts: `wb_pull.py` (cache Z500), `wb_compare.py`, `wb_temporal.py`, `wb_mask.py`, **`wb_precip.py` / `wb_precip_mask.py`**. Caches `results/wb_z500.npz`, `results/wb_precip_box.npz` (gitignored).
- [x] ✅ **Z500 tendency (2-day change) is nonlinear:** CNN beats logistic on the *same* global input by **+0.04** (robust). Temporal stacking (nt=1/4/8) raised absolute skill (CNN→0.76) but did **not** widen the margin (~+0.04 throughout).
- [x] ✅ **Masks identifiable here (unlike ENSO):** on Z500-tendency, agreement with the per-cell correlation reference goes **pixel +0.12 → 4×4 +0.32**; gating costs no accuracy.
- [x] 🚦 **PRECIPITATION = the headline (2026-06-06).** Most-nonlinear target (top-tercile 24h precip at lead, from global Z500). CNN beats logistic on the same input by **+0.126 (2d) / +0.160 (3d)** — **3–4× the Z500-tendency margin**, rock-solid (±0.001 at 2d). *Honest caveat:* precip **persistence** (target's own current precip) scores higher (0.83) — precip is autocorrelated; so this is a fair **within-input** nonlinearity demo, not a claim that Z500 is the best operational predictor.
- [x] 🚦 **Masking showcase on precip — best result in the project.** Accuracy preserved (ungated 0.803 → all masks 0.802–0.804). 2-seed point estimates (illustrative figure): ours 4×4 +0.481 > saliency +0.312 > ours 2×2 +0.290 > STG +0.280 > L0 +0.209 > ours pixel +0.170 > attention −0.147 > IG/grad-SHAP −0.046 > Grad-CAM −0.218. Two clean wins: (1) **monotone tiling/TV progression** pixel→2×2→4×4 *at no accuracy cost* (= the core thesis in one column); (2) **our 4×4 beats every baseline**. Narrative: *the more nonlinear the task, the wider the CNN margin and the more identifiable the mask.* Artifacts: `results/wb_precip_mask.csv`, `results/wb_precip_mask_maps.npz`, `write_up/wb_precip_mask_maps.png`.
- [x] 🚦 **CANONICAL 8-seed baseline (pub rigor, `wb_precip_baseline.py`; `results/wb_precip_baseline.csv` + `_perseed.csv`).** Three faithfulness metrics vs the correlation reference + paired Wilcoxon (ours_4×4 vs each). Honest robust numbers (the 2-seed +0.481 was a lucky point estimate):
  - **Pearson:** ours_4×4 **0.404±0.057** > saliency 0.266 > ours_2×2 0.241 > STG 0.190 > L0 0.174 > pixel 0.153 > IG −0.033 / grad-SHAP −0.035 > attention −0.086 > Grad-CAM −0.219.
  - **Spearman:** 4×4 **0.277** best; IG/grad-SHAP −0.311, Grad-CAM −0.385 (**post-hoc gradient methods ANTI-rank the important cells**). **IoU@10%:** 4×4 **0.268** best (next saliency 0.193).
  - **AUROC** all 0.79–0.80 (no accuracy cost). **ours_4×4 significantly beats EVERY baseline: Wilcoxon p=0.008 vs all (n=8 floor → won all 8 seeds), p=0.016 vs saliency.** Ranking consistent across all three metrics.
  - ⇒ Use these as the paper's canonical precip numbers; the map figure (2-seed averages) stays as illustration (qualitatively unchanged).
- [ ] ⏸ **Decision (author):** make precip the **headline application** (replacing/augmenting ENSO, which becomes the "near-linear boundary case where attribution is *not* identifiable" — a useful honest counterpoint). Then write the §WeatherBench application + integrate into abstract/intro/discussion.
- [ ] ⏸ Optional polish: sharpen mask via λ-tuning; multivariable input (Z500+T850+winds+moisture); push CNN above persistence by adding current-precip as an input channel.

## Phase 5 — Writing  *(main.tex in write_up/)*
- [x] ✅ **Revision round 1 (author notes, 2026-06-10).** (1) **Named the method:** family = *Learned Input Mask*; sparsity-only variant = **Mask**, sparsity+TV variant = **TV-Mask** (threaded through text, tables, all figure labels). (2) **Intro reworked:** added an early conceptual overview framing the mask as one object playing two roles (structured-dropout *regularizer* ↔ *attribution* map); fixed the abrupt dropout transition. (3) **Reframed the "nonlinear spatiotemporal" subsection** → "Finding important inputs, and the risk of assuming linearity" (importance across model classes; linear importance is unidentifiable/misleading; forward-ref to theory + precip). (4) **NEW §3 Theory** (`sec:theory`): Proposition (linear predictor ⇒ mask unidentifiable, credit absorbable $w_k m_k$); nonlinearity restores identifiability; TV+sparsity = MAP under fused-lasso/MRF prior matching contiguous geophysical signal (+ `Tibshirani1996Lasso`, `Rinaldo2009Fused`). (5) **Figure 1 replaced** with `sim1_tv_sidebyside.png` — per-gate ±TV maps (Mask/L0/STG), viridis + white/red contours, seed-averaged (cache `results/sim_tv_pairs.npz`); old all-methods panel dropped. (6) **Defined "sparsity weight"** ($\lambda_{\mathrm{sp}}$) at first use. (7) **Correlation reference:** added caveat (captures only *linear* covariation ⇒ conservative) + **literature grounding** that the highlighted N-Pacific region is an established precursor (PNA: `WallaceGutzler1981PNA`,`LeathersYarnalPalecki1991PNA`; atmospheric rivers: `ZhuNewell1998AtmosphericRivers`,`RalphNeimanWick2004CALJET`,`RalphEtal2006RussianRiver`,`DettingerEtal2011ARWaterResources`) → strengthens the IoU "known-region" argument. Compiles clean (35pp, all refs/cites resolved). **Author still to brainstorm further theory.**

- [x] ✅ Reframed **Abstract + Intro** drafted (structured-sparsity / spatial-dependence angle; positions vs TVmax/L0/STG/Fong-Vedaldi). `write_up/main.tex` compiles → `main.pdf`.
- [x] ⏸ **Methods**: added the structured-sparsity paragraph (TV ↔ fused-lasso ↔ MRF). *You should sanity-check the MAP/MRF claim wording.*
- [x] ✅ **New simulation section** written from real results (Table + 3 figures `sim1_attributions/faithfulness/frontier.png`) replacing old §3; **old §4 (spurious) removed**. Honest limitation paragraph included.
- [x] ✅ **§ENSO rewritten** (honest framing: temporal-holdout AUROC + error bars; correlation reference; lead-6 agreement / lead-3 ambiguity; tiling cost). Old §5–6 overclaims + 0.25° result-PNG figures removed; new figures `sst_statistical_reference.png`, `sst_masks_vs_reference.png` + Table.
- [x] ✅ **APPLICATION SWAPPED → WeatherBench precip (2026-06-06).** Author decision: precip *replaces* ENSO as the sole application. `main.tex` §6 is now "Attributing Precipitation Forecasts to Atmospheric Circulation" — motivation (mask identifiable only if predictor is nonlinear), data/set-up (WB2 Z500→regional precip, temporal split), predictive table (`tab:precip-pred`: CNN +0.126/+0.160 over logistic, persistence caveat), correlation reference, 8-seed faithfulness table (`tab:precip`: ours_4×4 best on all 3 metrics, Wilcoxon p≤0.016), figure `wb_precip_mask_maps.png`. **Title, abstract, keywords, discussion (2nd limitation → nonlinearity/identifiability boundary), conclusion all updated; ENSO section + `sst_*` figures + `tab:enso*` removed.** Added bib `Rasp2024WeatherBench2`, `Hersbach2020ERA5`. Compiles clean (31pp, all citations resolved, no overfull). ENSO scripts/results retained in repo for a possible follow-up but cut from the paper.
- [x] ✅ **§Discussion + §Conclusion written** (2 contributions + 2 honest limitations: spurious capture, attribution ambiguity under redundancy). Empty §Interpretability stub removed. Whole paper compiles → `main.pdf`.
- [ ] ⏸ Remaining writing polish: **claims audit**, **reformat to Environmetrics (Wiley) template/style**, verify new bib details, polish figures, tidy supplementary/title-page template artifacts.
- [x] ✅ Added must-cite refs (TVmax, STG, L2X, INVASE, Grad-CAM, fused lasso, Mamalakis, Toms&Barnes, Ham, Captum, Dabkowski). *Verify a few bib details (esp. TVmax venue/authors).*
- [ ] ⏸ **Claims audit**: every claim traces to a result; cut overclaims.
- [ ] ✅ Reformat to **Environmetrics (Wiley)** template + bibliography style; add the must-cite refs.

## Phase 6 — Pre-submission
- [ ] ✅ Repo reproduction pass (README "to reproduce"; the repo is already organized).
- [ ] ⏸ Final read-through + go/no-go to submit.
- [ ] ⏸ Cover letter + suggested reviewers (I draft, you finalize).

---

## Decision gates (the three that can change the project)
1. **Phase 3 GATE** — TV improves faithfulness on ground truth? (makes/breaks the thesis)
2. **Phase 4 GATE** — ENSO masks credible + honestly reportable? (makes/breaks the application)
3. **Phase 0/5** — final claim set you're willing to stand behind.

## Key risks / honest flags
- **Missing El Niño driver** (`learn_pixel_masks_loop_serial.py`): the Fig 5–7 results exist in `write_up/results/`, but the script that made them is gone. Reconstruction from the paper spec may not byte-reproduce the figures; if exact reproduction matters, we need the original or a re-run we both trust.
- **Linearity of the statistical reference**: fused-lasso/correlation capture *linear* predictable signal. Sims carry the nonlinear-faithfulness claim; the ENSO reference is **convergent validity**, not primary proof. Keep roles distinct.
- **TVmax (Martins 2020)** scoops the pure-ML "TV-on-learned-attention" claim — the statistical framing + application are why this still works at Environmetrics. Must cite & distinguish.
- **Compute**: everything runs locally on the M3 Max; only the pixel-gate ENSO sweep is overnight-scale.

## Suggested starting point
Phase 1 (verified SOTA search) + Phase 2 (aggregate existing ENSO results, surface discrepancies) are **cheap, high-value, and mostly straight-through** — they sharpen the framing and tell us whether the existing numbers even support the story before we build baselines. Recommend starting there.
