"""Can a planner pick the threshold without hindsight? And does the cost result repeat on FD002?
Rule, written before the first run and not changed after it: for each condition, seed and failure cost R, take the threshold
theta on q10 that minimises mean wasted life + R * failure rate over the CALIBRATION engines (smallest theta on a tie), then
apply it to the test engines. No test engine is used to choose it.
Wasted life on calibration engines is the true RUL at the first trigger, i.e. the largest true RUL among triggered rows, so no
cycle column is needed. Under DS-A and DS-B the calibration engines lack the held-out endpoints. A trigger on a row with
clipped RUL (125) only shows that at least 125 cycles are wasted; such cases are counted and reported.
FD002 is run for IID only: its shifted runs have no predictions on the other cycles of the test engines.
python cost_selection.py ROOT OUT   (needs OUT/cost_threshold_family_by_seed.csv and cost_best_rule_by_ratio.csv from cost_ratio.py)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
THETA = np.arange(-40, 121, 0.5)
R = np.unique(np.r_[np.round(np.logspace(1, np.log10(5000), 200)), 50, 250, 1000])
CAL = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results",
       "FD002 IID": "FD004_FD002_IID_W30_Results"}
kth = lambda s, b: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * b)), len(s)) - 1])


def corrections(cal):  # same six lower-tail corrections as maintenance_and_faultmode.py
    lc, uc, y, e = cal.q10.values, cal.q90.values, cal.true_RUL.values, cal.engine.values
    s2 = np.maximum(lc - y, y - uc); b = np.array([np.quantile(s2[e == k], 0.8) for k in np.unique(e)])
    return {"Raw quantiles": 0.0, "Asymmetric CQR (80%)": kth(lc - y, 0.9), "Window CQR (80%)": kth(s2, 0.8),
            "Balanced Engine CQR": kth(b, 0.8), "Window CQR (90%)": kth(s2, 0.9), "Window CQR (95%)": kth(s2, 0.95)}


def cal_outcome(engines, theta):  # engines: list of (true_RUL, q10)
    fail, waste, clipped = 0, 0.0, 0
    for y, q in engines:
        w = y[q <= theta].max(initial=0)
        if w > 0:
            waste += w; clipped += w >= 125
        else:
            fail += 1
    return fail / len(engines), waste / len(engines), clipped


def test_outcome(engines, theta):  # engines: list of (cycle, q10, failure cycle), as in cost_ratio.py
    fail, waste = 0, 0.0
    for cyc, q, T in engines:
        hit = np.flatnonzero(q <= theta)
        if len(hit) and cyc[hit[0]] < T:
            waste += T - cyc[hit[0]]
        else:
            fail += 1
    return fail / len(engines), waste / len(engines)


assert cal_outcome([(np.array([125., 50, 10, 0]), np.array([90., 40, 8, 1]))], 40) == (0, 50, 0)
assert cal_outcome([(np.array([50., 10, 0]), np.array([40., 8, 1]))], 2)[0] == 1  # triggers only at the failure cycle
cost = lambda f, w, r: np.asarray(w)[:, None] + np.asarray(f)[:, None] * r

fam4 = pd.read_csv(OUT / "cost_threshold_family_by_seed.csv")
win4 = pd.read_csv(OUT / "cost_best_rule_by_ratio.csv")
sel, calfam, fam2, rules2 = [], [], [], []
for proto, d in CAL.items():
    if proto == "FD002 IID":
        t = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv")
    for seed in (42, 123, 456, 789, 1000):
        c = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
        ce = [(g.true_RUL.values, g.q10.values) for _, g in c.groupby("engine")]
        o = np.array([cal_outcome(ce, th) for th in THETA])
        calfam += [(proto, seed, th, f, w, int(k)) for th, (f, w, k) in zip(THETA, o)]
        if proto == "FD002 IID":
            engines = []
            for _, g in t[t.seed == seed].sort_values("cycle").groupby("engine"):
                assert (np.diff(g.cycle) == 1).all(), "FD002 IID must contain every cycle"
                T = (g.cycle + g.true_RUL)[g.true_RUL < 125].iloc[0]
                engines.append((g.cycle.values, g.q10.values, T))
            tf = np.array([test_outcome(engines, th) for th in THETA])
            fam2 += [(proto, seed, th, f, w) for th, (f, w) in zip(THETA, tf)]
            for name, dl in corrections(c).items():
                for h in (0, 10, 20):
                    f, w = test_outcome(engines, dl + h)
                    rules2.append((proto, seed, f"{name}, h = {h}", dl + h, f, w, len(engines)))
        else:
            x = fam4[(fam4.protocol == proto) & (fam4.seed == seed)]
            assert np.allclose(x.theta, THETA)
            tf = x[["failure_rate", "wasted_life"]].values
        i = cost(o[:, 0], o[:, 1], R).argmin(axis=0)
        te = tf[i, 1] + tf[i, 0] * R
        sel += [(proto, seed, r, THETA[a], te[j], tf[a, 0], tf[a, 1], int(o[a, 2])) for j, (r, a) in enumerate(zip(R, i))]
sel = pd.DataFrame(sel, columns=["protocol", "seed", "R", "theta", "test_cost", "test_failure_rate", "test_wasted_life", "cal_clipped_triggers"])
calfam = pd.DataFrame(calfam, columns=["protocol", "seed", "theta", "failure_rate", "wasted_life", "clipped_triggers"])
fam2 = pd.DataFrame(fam2, columns=["protocol", "seed", "theta", "failure_rate", "wasted_life"])
rules2 = pd.DataFrame(rules2, columns=["protocol", "seed", "rule", "theta", "failure_rate", "wasted_life", "engines"])

# FD002 IID: cheapest fixed rule and best threshold in hindsight, as cost_ratio.py does for FD004
rules4 = pd.read_csv(OUT / "cost_rules_by_seed.csv")
m = pd.concat([rules4, rules2]).groupby(["protocol", "rule"])[["failure_rate", "wasted_life"]].mean()
x = m.loc["FD002 IID"]; C = cost(x.failure_rate, x.wasted_life, R)
B = np.mean([cost(g.failure_rate, g.wasted_life, R).min(axis=0) for _, g in fam2.groupby("seed")], axis=0)
assert (B <= C.min(axis=0) + 0.5).all()
win2 = pd.DataFrame({"protocol": "FD002 IID", "R": R, "best_rule": x.index[C.argmin(axis=0)], "best_rule_cost": C.min(axis=0), "hindsight_cost": B})
win = pd.concat([win4[win2.columns], win2])
s = sel.groupby(["protocol", "R"])[["theta", "test_cost", "test_failure_rate", "test_wasted_life", "cal_clipped_triggers"]].mean().reset_index()
s = s.merge(win, on=["protocol", "R"])
assert len(s) == 4 * len(R) and (s.test_cost >= s.hindsight_cost - 1e-9).all()
sel.to_csv(OUT / "cost_selected_by_seed.csv", index=False); s.to_csv(OUT / "cost_selected_by_ratio.csv", index=False)
calfam.to_csv(OUT / "cost_calibration_family_by_seed.csv", index=False)
rules2.to_csv(OUT / "fd002_cost_rules_by_seed.csv", index=False); fam2.to_csv(OUT / "fd002_cost_threshold_family_by_seed.csv", index=False)

SHOW = {"Raw quantiles, h = 10": ("Raw quantile, h = 10", "--"), "Asymmetric CQR (80%), h = 0": ("Asymmetric CQR, h = 0", "--"),
        "Asymmetric CQR (80%), h = 10": ("Asymmetric CQR, h = 10", "--"), "Window CQR (80%), h = 0": ("Window CQR 80%, h = 0", "--"),
        "Window CQR (90%), h = 0": ("Window CQR 90%, h = 0", "-."), "Window CQR (95%), h = 0": ("Window CQR 95%, h = 0", "-."),
        "Balanced Engine CQR, h = 0": ("Balanced Engine CQR, h = 0", "-")}
fig, ax = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
for a, proto in zip(ax.flat, CAL):
    x = m.loc[proto]
    for n, (lab, ls) in SHOW.items():
        a.plot(R, x.failure_rate[n] * R + x.wasted_life[n], lw=1, ls=ls, label=lab)
    w = s[s.protocol == proto]
    a.plot(w.R, w.test_cost, color="k", lw=1.8, label="Threshold chosen on calibration engines")
    a.plot(w.R, w.hindsight_cost, color="k", lw=1, ls=":", label="Best threshold in hindsight")
    a.set_xscale("log"); a.set_ylim(0, 150); a.tick_params(labelsize=7)
    a.set_title(proto if proto.startswith("FD002") else "FD004 " + proto, fontsize=9)
for a in ax[1]: a.set_xlabel("Cost of a failure R (cycles of lost life)", fontsize=8)
for a in ax[:, 0]: a.set_ylabel("Cost per engine (cycles)", fontsize=8)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(OUT / "fig_cost_selection.png", dpi=300)

pd.set_option("display.width", 220)
pts = [R[np.abs(R - v).argmin()] for v in (25, 50, 100, 250, 500, 1000, 2000)]
default = {"asym10": "Asymmetric CQR (80%), h = 10", "bal0": "Balanced Engine CQR, h = 0"}
for proto in CAL:
    w = s[(s.protocol == proto) & s.R.isin(pts)].copy()
    for k, n in default.items():
        w[k] = m.loc[proto].wasted_life[n] + m.loc[proto].failure_rate[n] * w.R
    print("\n", proto); print(w.drop(columns="protocol").round(2).to_string(index=False))
    z = s[(s.protocol == proto) & (s.R >= 50) & (s.R <= 2000)]
    print(f"  R 50-2000 (grid points): selected beats Balanced h=0 in {(z.test_cost < z.R * m.loc[proto].failure_rate[default['bal0']] + m.loc[proto].wasted_life[default['bal0']]).mean():.0%}; "
          f"within 10% of best fixed rule in {(z.test_cost <= 1.1 * z.best_rule_cost).mean():.0%}; cheaper than best fixed in {(z.test_cost < z.best_rule_cost).mean():.0%}")
    seg = win[win.protocol == proto]; seg = seg[seg.best_rule != seg.best_rule.shift()]
    if proto == "FD002 IID":
        print("  cheapest fixed rule from R:", [(int(a), n) for a, n in zip(seg.R, seg.best_rule)])
        print(x if False else m.loc[proto].assign(failures=lambda d: d.failure_rate * 39).round(2).to_string())
