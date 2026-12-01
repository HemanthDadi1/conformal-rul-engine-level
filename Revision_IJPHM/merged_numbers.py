"""Every table and figure number of the merged IJPHM paper, at the exact conformal rank, from saved outputs only.
python merged_numbers.py ROOT OUT   (ROOT = FD004_Research, OUT = merged/)  -> OUT/numbers.md, OUT/fig*.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import pearsonr

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R = ROOT / "Revision_IJPHM"; md = []
C = ["IID", "DS-A", "DS-B"]
ms = lambda x, d=2: f"{x.mean():.{d}f} ± {x.std():.{d}f}"
def table(df, title):
    md.append(f"\n### {title}\n\n" + df.to_markdown(index=False) + "\n")

# ---- T2 clean encoding selection
e = pd.read_csv(ROOT / "FD004_Encoding_Selection_Clean/encoding_selection_clean.csv")
w = e.pivot(index="seed", columns="encoding", values="dev_val_RMSE")
table(pd.DataFrame({"Encoding": w.columns, "Dev-val RMSE": [ms(w[c]) for c in w.columns],
                    "Lowest in seeds": [int((w.idxmin(axis=1) == c).sum()) for c in w.columns]}), "T2 encoding selection (training engines only)")

# ---- T3 five-seed main table, FD004 30 cycles
r = pd.read_csv(R / "out_fd004/recalibrated_by_seed.csv"); r = r[r["rank"] == "exact"]
b = pd.read_csv(R / "out_fd004/baselines_exact_by_seed.csv")
frac = b.set_index(["condition", "seed", "method"]).frac_engines_ge80
rows = []
for c in C:
    for m in ["Raw Quantiles", "Window CQR", "Asymmetric CQR", "Regime-conditional Asym. CQR", "Balanced Engine CQR"]:
        g = r[(r.condition == c) & (r.method == m)]
        if g.empty: continue
        f = [frac.get((c, s, m), np.nan) for s in g.seed]
        rows.append({"Cond.": c, "Method": m, "PICP": ms(g.PICP), "MPIW": ms(g.MPIW, 1), "Winkler": f"{g.Winkler.mean():.1f}",
                     "Eng P10": f"{g.eng_p10.mean():.1f}", "Worst": f"{g.eng_worst.mean():.1f}", "<80%": ms(g.below80, 1),
                     "<70%": f"{g.below70.mean():.1f}", "Share >=80%": f"{np.nanmean(f):.2f}" if not np.all(np.isnan(f)) else "–",
                     "Mid PICP": f"{g.mid_PICP.mean():.1f}", "seeds": len(g)})
table(pd.DataFrame(rows), "T3 FD004 five-seed means (exact rank); test engines IID 24, shift 38")

# ---- T4 counts with engine bootstrap, seed 42
cb = pd.read_csv(R / "out_fd004/count_bootstrap_seed42.csv")
cb["count [95% CI]"] = cb.below80.astype(str) + " [" + cb.lo95.astype(int).astype(str) + ", " + cb.hi95.astype(int).astype(str) + "]"
table(cb[["condition", "method", "count [95% CI]", "n"]], "T4 seed-42 engines below 80% with engine-bootstrap CI")

# ---- T5 what the engine-level rule buys (five-seed means)
g = b.groupby(["method", "condition"])[["MPIW", "below80", "frac_engines_ge80", "implied_level"]].mean().unstack("condition")
order = ["Asymmetric CQR", "Window CQR 90%", "Window CQR 95%", "Engine-weighted pooled CQR", "Subsampled CQR (one window per engine)",
         "Balanced Engine CQR", "Asymmetric, width-matched", "Window CQR at Balanced's implied level"]
t5 = pd.DataFrame({"Method": order})
for c in C:
    t5[f"{c} width"] = [f"{g.loc[m, ('MPIW', c)]:.1f}" for m in order]
    t5[f"{c} <80%"] = [f"{g.loc[m, ('below80', c)]:.1f}" for m in order]
table(t5, "T5 width, two-level and level baselines (five-seed means)")
md.append("Implied pooled level of Balanced (five-seed mean): " + ", ".join(f"{c} {g.loc['Balanced Engine CQR', ('implied_level', c)]:.1f}%" for c in C)
          + "; per-seed range " + ", ".join(f"{c} {b[(b.condition==c)&(b.method=="Balanced Engine CQR")].implied_level.min():.1f}-{b[(b.condition==c)&(b.method=='Balanced Engine CQR')].implied_level.max():.1f}" for c in C) + "\n")
loo = pd.read_csv(R / "out_fd004/balanced_calibration_loo_seed42.csv")
md.append("LOO seed 42 (correction range, count range): " + "; ".join(f"{c} {x.correction.min():.1f}-{x.correction.max():.1f} cycles, {x.below80.min()}-{x.below80.max()} engines" for c, x in loo.groupby("condition")) + "\n")

# ---- F1 level sensitivity
lv = pd.read_csv(R / "out_fd004/level_sensitivity_by_seed.csv").groupby(["condition", "method", "level"]).frac_engines_at_target.mean().reset_index()
fig, ax = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
sty = {"Window CQR": ("#7f7f7f", "s"), "Asymmetric CQR": ("#1f77b4", "o"), "Balanced Engine CQR": ("#d62728", "^")}
for a, c in zip(ax, C):
    for m, (col, mk) in sty.items():
        x = lv[(lv.condition == c) & (lv.method == m)]; a.plot(100 * x.level, x.frac_engines_at_target, color=col, marker=mk, ms=4, label=m.replace(" Engine", ""))
    a.plot([70, 95], [0.7, 0.95], ":", color="k", lw=0.8); a.set_title(c, fontsize=9); a.set_xlabel("Nominal level (%)", fontsize=8); a.tick_params(labelsize=7)
ax[0].set_ylabel("Share of engines at or\nabove the level", fontsize=8); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig1_level_sensitivity.png", dpi=300); plt.close(fig)
p = lv.pivot_table(index=["condition", "level"], columns="method", values="frac_engines_at_target")
md.append("\nF1 data: share of engines at or above level\n\n" + p.round(2).reset_index().to_markdown(index=False) + "\n")

# ---- row-level FD004 30-cycle: life stage, RMSE correlation, persistent engines (exact rank)
SRC = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
kth = lambda s, q: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * q)), len(s)) - 1])
stage_rows, corr_rows, pers = [], [], {}
for c, d in SRC.items():
    t = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    below = {}
    for seed, ts in t.groupby("seed"):
        cal = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
        s2 = np.maximum(cal.q10 - cal.true_RUL, cal.true_RUL - cal.q90).values
        bq = np.array([np.quantile(s2[cal.engine.values == e_], 0.8) for e_ in np.unique(cal.engine)]); q = kth(bq, 0.8)
        lo, hi = np.maximum(0, ts.q10 - q), np.maximum(0, ts.q90 + q); y = ts.true_RUL; cov = (y >= lo) & (y <= hi); err = ts.q50 - y
        st = np.where(y > 80, "Early", np.where(y > 40, "Mid", "Late"))
        for s_ in ("Early", "Mid", "Late"):
            m = st == s_; stage_rows.append(dict(cond=c, seed=seed, stage=s_, N=int(m.sum()), RMSE=float(np.sqrt((err[m] ** 2).mean())), bias=float(err[m].mean()), cov=100 * cov[m].mean()))
        ec = cov.groupby(ts.engine).mean() * 100; er = (err ** 2).groupby(ts.engine).mean() ** 0.5
        corr_rows.append(dict(cond=c, seed=seed, r=pearsonr(er, ec)[0])); below[seed] = set(ec[ec < 80].index)
    pers[c] = sorted(set.intersection(*below.values()))
sr = pd.DataFrame(stage_rows).groupby(["cond", "stage"]).agg(N=("N", "mean"), RMSE=("RMSE", "mean"), bias=("bias", "mean"), cov=("cov", "mean"), cov_sd=("cov", "std")).round(2)
md.append("\n### T7 life stage, FD004 Balanced (exact), five-seed means\n\n" + sr.reset_index().to_markdown(index=False) + "\n")
cr = pd.DataFrame(corr_rows).groupby("cond").r.agg(["mean", "min", "max"]).round(3)
md.append("\nEngine RMSE vs Balanced coverage, Pearson r across test engines\n\n" + cr.reset_index().to_markdown(index=False) + "\n")
md.append("\nPersistent engines (Balanced < 80% in all five seeds, 30 cycles, full test set): " + "; ".join(f"{c}: {v}" for c, v in pers.items()) + "\n")
md.append("Both shifts: " + str(sorted(set(pers["DS-A"]) & set(pers["DS-B"]))) + "\n")

# ---- T6 shifted vs unshifted
u = pd.read_csv(R / "out_fd004/shifted_vs_unshifted_by_seed.csv")
t6 = u.groupby(["condition", "method", "test"]).agg(windows=("windows", "mean"), RMSE=("RMSE", "mean"), PICP=("PICP", "mean"),
     PICP_std=("PICP_stage_std", "mean"), Mid=("PICP_Mid", "mean"), MPIW=("MPIW", "mean"), below80=("below80", "mean")).round(2)
table(t6.reset_index(), "T6 shifted vs unshifted, 30 cycles (same models, engines, calibration)")

# ---- Part II: matched, ensembles, equal width, unshifted 60, factorial, sweep, FD002
P2 = R / "p2_exact"
m = pd.read_csv(P2 / "matched/matched_metrics_by_seed.csv")
cols = ["RMSE", "Mid_RMSE", "Mid_bias", "Asym_PICP", "Bal_PICP", "Bal_MPIW", "Bal_Mid_PICP", "Bal_below80", "Bal_eng_worst"]
t8 = m.groupby(["condition", "window"])[cols].agg(lambda x: f"{x.mean():.2f} ± {x.std():.2f}").T
table(t8.reset_index(), "T8 matched 30 vs 60, five-seed mean ± SD")
dd = pd.read_csv(P2 / "matched/matched_differences_by_seed.csv")
def paired(x, better):
    n = int((np.sign(x) == better).sum()); return f"{x.mean():+.2f} ± {x.std():.2f} ({n}/5)"
BET = {"RMSE": -1, "Mid_RMSE": -1, "Asym_PICP": 1, "Bal_PICP": 1, "Bal_Mid_PICP": 1, "Bal_below80": -1, "Bal_eng_worst": 1, "Bal_MPIW": -1}
t9 = pd.DataFrame({c: [paired(dd[dd.condition == c][k], v) for k, v in BET.items()] for c in C}, index=list(BET)).reset_index()
table(t9, "T9 paired 60 − 30 per seed (improving seeds)")
w60 = pd.read_csv(R / "out_fd004/w60_minus_w30_paired.csv"); w60 = w60[w60.method == "Balanced Engine CQR"]
t10 = w60.groupby(["condition", "test"])[["below80", "Mid_PICP", "Mid_RMSE", "RMSE"]].mean().round(2)
table(t10.reset_index(), "T10 60 − 30 on shifted vs unshifted endpoints (Balanced, five-seed mean)")
en = pd.read_csv(P2 / "ensembles/ensemble_metrics.csv"); en = en[en.set == "matched"]
table(en.drop(columns=["set"]).round(2), "T11 ensembles, matched endpoints")
table(pd.read_csv(P2 / "ensembles/ensemble_bootstrap_60_minus_30.csv").round(2), "T11b ensemble bootstrap 60 − 30")
ew = pd.read_csv(P2 / "equal_width/equal_width_30v60.csv")
table(ew[ew.model == "ensemble"].round(1), "T12 equal width, ensembles")
s = ew[ew.model != "ensemble"]; md.append(f"Single seeds at equal width: better {(s['diff'] < 0).sum()}, worse {(s['diff'] > 0).sum()}, tied {(s['diff'] == 0).sum()} of {len(s)}\n")
fs = P2 / "factorial_sweep"
for name in ("factorial_matched_summary", "sweep_matched_summary"):
    x = pd.read_csv(fs / f"{name}.csv"); x = x[x.subset == "collapsed excluded"]
    table(x[["cond", "arch", "W", "n_seeds", "RMSE_mean", "RMSE_std", "Mid_RMSE_mean", "Bal_MPIW_mean", "Bal_below80_mean", "Bal_Mid_PICP_mean"]].round(2), name + " (collapsed excluded)")
for name in ("factorial_matched_paired_vs30", "sweep_matched_paired_vs30"):
    x = pd.read_csv(fs / f"{name}.csv"); table(x, name)
f2 = pd.read_csv(R / "out_fd002/recalibrated_by_seed.csv"); f2 = f2[f2["rank"] == "exact"]
b2 = pd.read_csv(R / "out_fd002/baselines_exact_by_seed.csv")
rows = []
for c in C:
    for mth in ["Asymmetric CQR", "Balanced Engine CQR"]:
        g_ = f2[(f2.condition == c) & (f2.method == mth)]; bb = b2[(b2.condition == c) & (b2.method == mth)]
        rows.append({"Cond.": c, "Method": mth, "PICP": ms(g_.PICP), "MPIW": f"{g_.MPIW.mean():.1f}", "<80% (of 39)": f"{g_.below80.mean():.1f}",
                     "Worst": f"{g_.eng_worst.mean():.1f}", "Mid PICP": f"{g_.mid_PICP.mean():.1f}", "Share >=80%": f"{bb.frac_engines_ge80.mean():.2f}"})
    wm = b2[(b2.condition == c) & (b2.method == "Asymmetric, width-matched")]
    rows.append({"Cond.": c, "Method": "Asym. width-matched", "<80% (of 39)": f"{wm.below80.mean():.1f}", "MPIW": f"{wm.MPIW.mean():.1f}"})
table(pd.DataFrame(rows).fillna("–"), "T13 FD002 replication, 30 cycles, five-seed means (exact)")
fd = pd.read_csv(P2 / "fd002/matched_differences_by_seed.csv")
table(pd.DataFrame({c: [paired(fd[fd.condition == c][k], v) for k, v in BET.items()] for c in C}, index=list(BET)).reset_index(), "T14 FD002 paired 60 − 30")

# ---- F2: engines below 80% against width (Window CQR curve + Balanced + width-matched), five-seed means
fig, ax = plt.subplots(1, 3, figsize=(9, 2.8), sharey=False)
lvw = pd.read_csv(R / "out_fd004/level_sensitivity_by_seed.csv")
for a, c in zip(ax, C):
    n = 24 if c == "IID" else 38
    x = lvw[(lvw.condition == c) & (lvw.method == "Window CQR")].groupby("level")[["MPIW", "frac_engines_at_target"]].mean()
    gb = b[b.condition == c].groupby("method")[["MPIW", "below80"]].mean()
    for mth, (col, mk) in {"Asymmetric CQR": ("#1f77b4", "o"), "Balanced Engine CQR": ("#d62728", "^"), "Asymmetric, width-matched": ("#2ca02c", "s"),
                           "Engine-weighted pooled CQR": ("#9467bd", "D"), "Subsampled CQR (one window per engine)": ("#8c564b", "v")}.items():
        a.scatter(gb.loc[mth, "MPIW"], gb.loc[mth, "below80"], color=col, marker=mk, s=28, zorder=3, label=mth.replace(" (one window per engine)", "").replace(" Engine", ""))
    wc = b[(b.condition == c) & b.method.str.startswith("Window CQR ")].groupby("method")[["MPIW", "below80"]].mean().sort_values("MPIW")
    a.plot(wc.MPIW, wc.below80, "-", color="#7f7f7f", marker="x", ms=4, label="Window CQR 80/90/95%")
    a.set_title(f"{c} ({n} test engines)", fontsize=9); a.set_xlabel("Mean width (cycles)", fontsize=8); a.tick_params(labelsize=7)
ax[0].set_ylabel("Engines below 80%", fontsize=8); ax[2].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig2_width_vs_engines.png", dpi=300); plt.close(fig)

# ---- F3: life-stage coverage and bias (FD004 Balanced, five-seed means with SD)
srr = pd.DataFrame(stage_rows)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for i, c in enumerate(C):
    x = srr[srr.cond == c].groupby("stage")[["cov", "bias"]].agg(["mean", "std"]).reindex(["Early", "Mid", "Late"])
    xs = np.arange(3) + (i - 1) * 0.25
    ax[0].bar(xs, x[("cov", "mean")], 0.25, yerr=x[("cov", "std")], label=c, capsize=2)
    ax[1].bar(xs, x[("bias", "mean")], 0.25, yerr=x[("bias", "std")], label=c, capsize=2)
for a, yl in zip(ax, ["Balanced coverage (%)", "Bias, predicted − true (cycles)"]):
    a.set_xticks(range(3)); a.set_xticklabels(["Early", "Mid", "Late"], fontsize=8); a.set_ylabel(yl, fontsize=8); a.tick_params(labelsize=7)
ax[0].axhline(80, ls="--", color="k", lw=0.8); ax[0].set_ylim(50, 100); ax[1].axhline(0, color="k", lw=0.6); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig3_life_stage.png", dpi=300); plt.close(fig)

# ---- F4: per-seed engines below 80%, 30 vs 60, shifted and unshifted
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
ws = pd.read_csv(R / "out_fd004/w60_shifted_vs_unshifted_by_seed.csv"); ws = ws[ws.method == "Balanced Engine CQR"]
for a, c in zip(ax, ["DS-A", "DS-B"]):
    for test, col in (("shifted", "#d62728"), ("unshifted", "#1f77b4")):
        x = ws[(ws.condition == c) & (ws.test == test)].pivot(index="seed", columns="window", values="below80")
        for k, (sd, row) in enumerate(x.iterrows()):
            a.plot([30, 60], [row[30], row[60]], "-o", color=col, alpha=0.7, ms=3, label=test if k == 0 else None)
    a.set_xticks([30, 60]); a.set_xlabel("Input context (cycles)", fontsize=8); a.set_title(c + " test engines", fontsize=9); a.tick_params(labelsize=7)
ax[0].set_ylabel("Engines below 80% (Balanced)", fontsize=8); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig4_context_shift_control.png", dpi=300); plt.close(fig)

(OUT / "numbers.md").write_text("# Merged paper numbers (exact rank), generated by merged_numbers.py\n" + "".join(md))
print("wrote", OUT / "numbers.md")
