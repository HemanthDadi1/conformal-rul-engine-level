"""Why do engines 17, 156, 184, 240 (shift) and 36, 37, 49 (IID) fail? Descriptive analysis on the 249 FD004 training trajectories.

1. Regime-normalised sensors (same 14 sensors and 6 k-means regimes as Part I; normalised per regime over all engines, so this is a
   diagnostic and not part of any model).
2. Per-engine life T, a health index (first principal component), its onset, and the end-of-life sensor signature.
3. Fault-mode proxy: two clusters of the end-of-life signature (FD004 has two fault modes but no labels, so this is inferred).
4. Link to the Part I prediction errors (seed-averaged mid-life signed error, Balanced coverage).
5. Can the first 30 cycles tell an engine's life length?
6. Maintenance cost: wasted life at zero failures with and without the hard engines.
python engine_analysis.py ROOT OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SENS = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"]
HARD = {"IID": [36, 37, 49], "DS-A": [17, 156, 184, 240], "DS-B": [17, 156, 184, 240]}
EXTRA = {"DS-A": [194], "DS-B": [194]}      # fifth persistent engine of Part I, shown but not in the requested set
RUN = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
cols = ["unit", "cycle", "set1", "set2", "set3"] + [f"s_{i}" for i in range(1, 22)]
raw = pd.read_csv(ROOT / "CMAPSSData/train_FD004.txt", sep=r"\s+", header=None, names=cols)

# 1. regime-normalised sensors
sets = StandardScaler().fit_transform(raw[["set1", "set2", "set3"]])
raw["regime"] = KMeans(6, random_state=42, n_init=10).fit_predict(sets)
Z = raw.groupby("regime")[SENS].transform(lambda x: (x - x.mean()) / x.std(ddof=0)).to_numpy()
raw[SENS] = Z

# 2. per-engine features
T = raw.groupby("unit").cycle.max().rename("T")
pca = PCA(1).fit(raw[SENS]); hi = pca.transform(raw[SENS])[:, 0]
if np.corrcoef(hi, raw.cycle)[0, 1] < 0: hi = -hi
raw["hi"] = hi
feat = []
for u, g in raw.groupby("unit"):
    h = g.hi.to_numpy(); n = len(h); base = h[:30]
    smooth = pd.Series(h).rolling(10, min_periods=1).mean().to_numpy()
    rise = smooth[-10:].mean() - base.mean()
    t25 = int(np.argmax(smooth >= base.mean() + 0.25 * rise)); t75 = int(np.argmax(smooth >= base.mean() + 0.75 * rise))
    row = {"unit": u, "T": n, "hi_early": base.mean(), "hi_end": h[-10:].mean(), "t25_frac": t25 / n, "rise_cycles": t75 - t25,
           "hi_slope_last50": np.polyfit(np.arange(50), h[-50:], 1)[0]}
    row.update({f"early_{s}": g[s].iloc[:30].mean() for s in SENS}); row.update({f"end_{s}": g[s].iloc[-15:].mean() - g[s].iloc[:30].mean() for s in SENS})
    feat.append(row)
F = pd.DataFrame(feat).set_index("unit")

# 3. fault-mode proxy
sig = StandardScaler().fit_transform(F[[f"end_{s}" for s in SENS]])
sil = {k: silhouette_score(sig, KMeans(k, random_state=42, n_init=20).fit_predict(sig)) for k in (2, 3, 4)}
F["mode"] = KMeans(2, random_state=42, n_init=20).fit_predict(sig)
F["mode"] = F["mode"].map({m: i for i, m in enumerate(F.groupby("mode").T.mean().sort_values().index)})  # 0 = shorter-lived cluster
print("Fault-mode proxy: silhouette for k = 2, 3, 4:", {k: round(v, 2) for k, v in sil.items()})
print(F.groupby("mode").agg(engines=("T", "size"), life_mean=("T", "mean"), life_sd=("T", "std"), t25_frac=("t25_frac", "mean"), rise_cycles=("rise_cycles", "mean"), hi_slope=("hi_slope_last50", "mean")).round(2).to_string())
diff = (F.groupby("mode")[[f"end_{s}" for s in SENS]].mean().diff().iloc[-1]).abs().sort_values(ascending=False).head(4)
print("Sensors that separate the two clusters most (end-of-life shift, regime-normalised sd):", ", ".join(f"{i[4:]} {v:.2f}" for i, v in diff.items()))
print(f"Fleet life: mean {F['T'].mean():.0f}, sd {F['T'].std():.0f}, 5th-95th percentile {F['T'].quantile(.05):.0f}-{F['T'].quantile(.95):.0f} cycles")

# 4. Part I prediction errors
rows = []
for proto, d in RUN.items():
    p = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    pe = pd.read_csv(ROOT / d / "per_engine_by_seed.csv").rename(columns={"engine_id": "engine"})
    mid = p[p.stage == "Mid"].groupby("engine").error_q50_minus_true.mean()
    allb = p.groupby("engine").error_q50_minus_true.mean()
    covcol = "Bal_Coverage" if "Bal_Coverage" in pe else next(c for c in pe if "bal" in c.lower() and "cov" in c.lower())
    cov = pe.groupby("engine")[covcol].mean()
    for e in allb.index:
        rows.append({"protocol": proto, "engine": e, "mid_bias": mid.get(e, np.nan), "bias": allb[e], "bal_cov": cov.get(e, np.nan)})
val_sorted = np.sort(np.random.RandomState(42).permutation(np.arange(1, 250))[:49])
E0 = pd.DataFrame(rows)
E0["unit"] = [int(val_sorted[e - 1]) if p == "IID" else int(e) for p, e in zip(E0.protocol, E0.engine)]
for proto, d in RUN.items():   # the engine -> unit mapping must reproduce each engine's failure cycle exactly
    q = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    q = q[q.seed == q.seed.iloc[0]]; Tq = (q.cycle + (30 if proto == "IID" else 0) + q.true_RUL)[q.true_RUL < 125].groupby(q.engine).first()
    chk = pd.Series(Tq.index.map(lambda e: F["T"][int(val_sorted[e - 1]) if proto == "IID" else int(e)]), index=Tq.index)
    assert (chk == Tq).all(), (proto, (chk != Tq).sum())
print("engine id -> unit id mapping verified against failure cycles for IID, DS-A and DS-B; IID hard engines 36, 37, 49 are units",
      [int(val_sorted[e - 1]) for e in (36, 37, 49)])
E = E0.merge(F[["T", "mode", "t25_frac", "rise_cycles", "hi_early", "hi_slope_last50"]], left_on="unit", right_index=True)
E["T_dev"] = E["T"] - F["T"].median()
E["hard"] = [e in HARD[p] for p, e in zip(E.protocol, E.engine)]
E["extra"] = [e in EXTRA.get(p, []) for p, e in zip(E.protocol, E.engine)]
E.to_csv(OUT / "engine_table.csv", index=False)
pd.set_option("display.width", 200)
print("\nHard engines (seed-averaged, Part I 30-cycle model); T = failure cycle; mode 0 = shorter-lived cluster; bias = predicted minus true RUL:")
print(E[E.hard | E.extra].sort_values(["protocol", "engine"])[["protocol", "engine", "unit", "T", "mode", "t25_frac", "rise_cycles", "mid_bias", "bal_cov"]].round(2).to_string(index=False))
for proto in HARD:
    s = E[E.protocol == proto]
    r1 = spearmanr(s["T"], s.mid_bias); r2 = spearmanr(s.T_dev.abs(), s.mid_bias.abs())
    r3 = spearmanr(s["T"], s.bal_cov)
    print(f"{proto}: n={len(s)}  Spearman(life T, mid-life signed error) = {r1.statistic:+.2f} (p={r1.pvalue:.3f});  |life - median| vs |error| = {r2.statistic:+.2f} (p={r2.pvalue:.3f});  life vs Balanced coverage = {r3.statistic:+.2f}")
    print(f"      hard engines: life z-scores {np.round(((s[s.hard]['T'] - F['T'].mean()) / F['T'].std()).to_numpy(), 1).tolist()}; fault-mode cluster {s[s.hard]['mode'].tolist()}; share of cluster 1 among all test engines {s['mode'].mean():.2f}")

# 5. early-life predictability of life length
X = StandardScaler().fit_transform(F[[f"early_{s}" for s in SENS]]); y = np.log(F["T"].to_numpy())
r2 = []
for rep in range(5):
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 3, 20)), X, y, cv=KFold(5, shuffle=True, random_state=rep))
    r2.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
print(f"\nEarly life (first 30 cycles, 14 regime-normalised sensor means) predicting log life: cross-validated R^2 = {np.mean(r2):.2f} (5 repeats)")
F["mode_early"] = F["mode"]
print("Fault-mode cluster explains life length: eta^2 =", round(float(1 - F.groupby('mode').T.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum() / ((F['T'] - F['T'].mean()) ** 2).sum()), 2))

# 6. maintenance cost: zero-failure wasted life with and without the hard engines (Raw q10, 30-cycle model, as in the pilot)
def per_engine_needs(proto):
    p = pd.read_csv(ROOT / RUN[proto] / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    if proto == "IID": p["cycle"] += 30
    p = p[p.cycle >= 60].sort_values(["seed", "engine", "cycle"])
    Tm = (p.cycle + p.true_RUL)[p.true_RUL < 125].groupby(p.engine).first()
    return p, Tm
def zero_failure_waste(p, Tm, engines):
    out = []
    for seed, ds in p[p.engine.isin(engines)].groupby("seed"):
        need = {e: g[g.cycle < Tm[e]].q10.min() for e, g in ds.groupby("engine")}
        h = max(need.values()); w = []
        for e, g in ds.groupby("engine"):
            t = g.cycle[g.q10 <= h]; w.append(Tm[e] - (t.iloc[0] if len(t) else Tm[e]))
        out.append((h, np.mean(w)))
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out])
print("\nWasted life (cycles/engine) at zero failures, Raw q10 rule, 30 cycles:  all engines | without the hard engines | hard engines only")
cost = []
for proto in HARD:
    p, Tm = per_engine_needs(proto); allE = sorted(p.engine.unique()); hard = HARD[proto]; rest = [e for e in allE if e not in hard]
    a, b, c = zero_failure_waste(p, Tm, allE), zero_failure_waste(p, Tm, rest), zero_failure_waste(p, Tm, hard)
    print(f"  {proto:5s} {a[1]:5.1f} (h={a[0]:.1f}) | {b[1]:5.1f} (h={b[0]:.1f}) | {c[1]:5.1f} (h={c[0]:.1f})   [{len(hard)} of {len(allE)} engines are hard]")
    cost.append({"protocol": proto, "engines": len(allE), "hard": len(hard), "waste_all": a[1], "h_all": a[0], "waste_without_hard": b[1], "h_without_hard": b[0], "waste_hard_only": c[1]})
pd.DataFrame(cost).to_csv(OUT / "cost_with_and_without_hard_engines.csv", index=False)
F.to_csv(OUT / "engine_features_all249.csv")
