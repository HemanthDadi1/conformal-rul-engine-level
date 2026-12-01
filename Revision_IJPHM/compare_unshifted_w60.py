"""Is the 60-cycle gain a shift effect? 30- vs 60-cycle models, each with its own calibration (exact rank), scored on shifted and on
unshifted endpoints of the same test engines. Within each test set the two context lengths are matched (same seed, engine, cycle).
python compare_unshifted_w60.py ROOT OUT"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SRC = {("DS-A", 30): "FD004_DS_A_Rerun_Results", ("DS-A", 60): "FD004_DS_A_W60_Results",
       ("DS-B", 30): "FD004_DS_B_Rerun_Results", ("DS-B", 60): "FD004_DS_B_W60_Results"}
UN = {30: "{c}_unshifted_rowlevel.csv", 60: "{c}_W60_unshifted_rowlevel.csv"}
kth = lambda s, b: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * b)), len(s)) - 1])
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
mid = lambda y: (y > 40) & (y <= 80)


def corr(cond, w, seed):
    cal = pd.read_csv(ROOT / SRC[(cond, w)] / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
    lc, uc, yc, ec = cal.q10.values, cal.q90.values, cal.true_RUL.values, cal.engine.values
    s2 = np.maximum(lc - yc, yc - uc); b = np.array([np.quantile(s2[ec == e], 0.80) for e in np.unique(ec)])
    return {"Asymmetric CQR": (kth(lc - yc, 0.90), kth(yc - uc, 0.90)), "Balanced Engine CQR": (kth(b, 0.80),) * 2}


rows, eng = [], []
for cond in ("DS-A", "DS-B"):
    sets = {}
    for w in (30, 60):
        sh = pd.read_csv(ROOT / SRC[(cond, w)] / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
        un = pd.read_csv(ROOT / "FD004_Unshifted_Control" / UN[w].format(c=cond))
        sets[("shifted", w)], sets[("unshifted", w)] = sh, un
    for test in ("shifted", "unshifted"):
        keys = sets[(test, 60)][["seed", "engine", "cycle"]]
        for w in (30, 60):
            t_all = sets[(test, w)].merge(keys, on=["seed", "engine", "cycle"])
            assert len(t_all) == len(keys), (cond, test, w, len(t_all), len(keys))
            for seed, t in t_all.groupby("seed"):
                y = t.true_RUL.values; m = mid(y)
                for name, (dl, du) in corr(cond, w, seed).items():
                    lo, hi = np.maximum(0, t.q10.values - dl), np.maximum(0, t.q90.values + du); cov = (y >= lo) & (y <= hi)
                    e = pd.Series(cov).groupby(t.engine.values).mean() * 100
                    rows.append(dict(condition=cond, test=test, window=w, seed=seed, method=name, windows=len(y), RMSE=rmse(t.q50.values - y),
                                     Mid_RMSE=rmse(t.q50.values[m] - y[m]), PICP=100 * cov.mean(), Mid_PICP=100 * cov[m].mean(),
                                     MPIW=float((hi - lo).mean()), below80=int((e < 80).sum()), engines=len(e)))
                    eng += [dict(condition=cond, test=test, window=w, seed=seed, method=name, engine=k, coverage=v) for k, v in e.items()]
r = pd.DataFrame(rows); r.to_csv(OUT / "w60_shifted_vs_unshifted_by_seed.csv", index=False)
pd.DataFrame(eng).to_csv(OUT / "w60_shifted_vs_unshifted_per_engine.csv", index=False)
k = ["condition", "test", "method", "seed"]
p = r[r.window == 60].set_index(k)[["RMSE", "Mid_RMSE", "PICP", "Mid_PICP", "MPIW", "below80"]] - \
    r[r.window == 30].set_index(k)[["RMSE", "Mid_RMSE", "PICP", "Mid_PICP", "MPIW", "below80"]]
p.reset_index().to_csv(OUT / "w60_minus_w30_paired.csv", index=False)
pd.set_option("display.width", 250)
print(r.groupby(["condition", "test", "method", "window"])[["windows", "RMSE", "Mid_RMSE", "PICP", "Mid_PICP", "MPIW", "below80"]].mean().round(2).to_string())
g = p.groupby(["condition", "test", "method"])
print("\n60 - 30, paired by seed: mean, sd, seeds lower")
print(pd.concat([g.mean().round(2).add_suffix("_mean"), g.std().round(2)[["RMSE", "below80"]].add_suffix("_sd"),
                 g.agg(lambda x: int((x < 0).sum()))[["RMSE", "Mid_RMSE", "below80"]].add_suffix("_n_lower")], axis=1).to_string())
print("\nbelow80 per seed (60 - 30):")
print(p.below80.unstack("seed").to_string())
