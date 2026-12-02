"""Cost-ratio analysis (Part O copy). Cost per engine, in cycles of lost life: wasted life + R * failure rate.
Acting when (q10 - delta) <= h is the same as acting when q10 <= theta = delta + h, so every lower-bound rule is one point on a
single-threshold family. Rules use no test tuning; "best threshold in hindsight" is the lower bound for the family.
python cost_ratio.py ROOT OUT"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SRC = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
base = pd.read_csv(ROOT / "Revision_IJPHM/out_maintenance/maintenance_by_seed.csv")
THETA = np.arange(-40, 121, 0.5)
R = np.unique(np.r_[np.round(np.logspace(1, np.log10(5000), 200)), 50, 250, 1000])


def outcome(engines, theta):
    fail, waste = 0, 0.0
    for cyc, q, T in engines:
        hit = np.flatnonzero(q <= theta)
        if len(hit) and cyc[hit[0]] < T:
            waste += T - cyc[hit[0]]
        else:
            fail += 1
    return fail / len(engines), waste / len(engines)


rules, fam = [], []
for proto, d in SRC.items():
    t = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    cols = ["seed", "engine", "cycle", "true_RUL", "q10"]
    if proto == "IID":
        t["cycle"] += 30
        t = t[cols]
    else:
        t = pd.concat([t[cols], pd.read_csv(ROOT / "FD004_Unshifted_Control" / f"{proto}_unshifted_rowlevel.csv")[cols]])
    for seed, ts in t.groupby("seed"):
        engines = []
        for _, g in ts.sort_values("cycle").groupby("engine"):
            T = (g.cycle + g.true_RUL)[g.true_RUL < 125].iloc[0]
            engines.append((g.cycle.values, g.q10.values, T))
        for th in THETA:
            f, w = outcome(engines, th)
            fam.append((proto, seed, th, f, w))
        for _, row in base[(base.protocol == proto) & (base.seed == seed)].iterrows():
            f, w = outcome(engines, row.correction + row.h)
            assert abs(f - row.failure_rate) < 1e-9 and abs(w - row.wasted_life) < 1e-6, (proto, seed, row.method, row.h)
            rules.append((proto, seed, f"{row.method}, h = {row.h}", row.correction + row.h, f, w))
rules = pd.DataFrame(rules, columns=["protocol", "seed", "rule", "theta", "failure_rate", "wasted_life"])
fam = pd.DataFrame(fam, columns=["protocol", "seed", "theta", "failure_rate", "wasted_life"])
m = rules.groupby(["protocol", "rule"])[["theta", "failure_rate", "wasted_life"]].mean()
curve, win = [], []
for proto in SRC:
    x = m.loc[proto]
    C = x.wasted_life.values[:, None] + x.failure_rate.values[:, None] * R
    fs = fam[fam.protocol == proto]  # hindsight: best threshold chosen separately for every seed, then averaged
    B = np.mean([(g.wasted_life.values[:, None] + g.failure_rate.values[:, None] * R).min(axis=0) for _, g in fs.groupby("seed")], axis=0)
    th = np.mean([g.theta.values[(g.wasted_life.values[:, None] + g.failure_rate.values[:, None] * R).argmin(axis=0)] for _, g in fs.groupby("seed")], axis=0)
    for j, r in enumerate(R):
        i = int(C[:, j].argmin())
        assert B[j] <= C[i, j] + 0.5, (proto, r, B[j], C[i, j])  # 0.5: threshold grid step
        win.append((proto, r, x.index[i], C[i, j], th[j], B[j]))
        curve += [(proto, r, n, C[a, j]) for a, n in enumerate(x.index)]
win = pd.DataFrame(win, columns=["protocol", "R", "best_rule", "best_rule_cost", "hindsight_theta", "hindsight_cost"])
curve = pd.DataFrame(curve, columns=["protocol", "R", "rule", "cost"])
rules.to_csv(OUT / "cost_rules_by_seed.csv", index=False); fam.to_csv(OUT / "cost_threshold_family_by_seed.csv", index=False)
win.to_csv(OUT / "cost_best_rule_by_ratio.csv", index=False)

SHOW = {"Asymmetric CQR (80%), h = 0": "Asymmetric CQR, h = 0", "Asymmetric CQR (80%), h = 10": "Asymmetric CQR, h = 10",
        "Asymmetric CQR (80%), h = 20": "Asymmetric CQR, h = 20", "Balanced Engine CQR, h = 0": "Balanced Engine CQR, h = 0",
        "Window CQR (95%), h = 0": "Window CQR 95%, h = 0", "Window CQR (80%), h = 0": "Window CQR 80%, h = 0",
        "Raw quantiles, h = 10": "Raw quantile, h = 10", "Window CQR (90%), h = 0": "Window CQR 90%, h = 0"}
fig, ax = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for a, proto in zip(ax, SRC):
    for n, lab in SHOW.items():
        c = curve[(curve.protocol == proto) & (curve.rule == n)]
        a.plot(c.R, c.cost, lw=1.2, label=lab, ls="-" if "Balanced" in n else "-." if "90%" in lab else "--")
    w = win[win.protocol == proto]; a.plot(w.R, w.hindsight_cost, color="k", lw=1, ls=":", label="Best threshold in hindsight")
    a.set_xscale("log"); a.set_title(proto, fontsize=9); a.set_ylim(0, 150); a.tick_params(labelsize=7)
    a.set_xlabel("Cost of a failure R (cycles of lost life)", fontsize=7.5)
ax[0].set_ylabel("Cost per engine (cycles)", fontsize=8); ax[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_cost_ratio.png", dpi=300)

print(m.round(3).to_string())
for proto in SRC:
    w = win[win.protocol == proto]; seg = w[w.best_rule != w.best_rule.shift()]
    ends = list(seg.R.iloc[1:]) + [R[-1]]
    print("\n", proto); [print(f"  R {a:.0f}-{b:.0f}: {n}") for a, b, n in zip(seg.R, ends, seg.best_rule)]
    print(w[w.R.isin([R[np.abs(R - v).argmin()] for v in (25, 50, 100, 250, 500, 1000, 2000)])].round(1).to_string(index=False))
    for n in ("Asymmetric CQR (80%), h = 10", "Balanced Engine CQR, h = 0"):
        c = curve[(curve.protocol == proto) & (curve.rule == n)]
        print(" ", n, [round(float(c.cost.iloc[(c.R - v).abs().argmin()]), 1) for v in (25, 50, 100, 250, 500, 1000, 2000)])
