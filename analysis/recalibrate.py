"""Recompute every calibration rule of Part I from the saved calibration and test predictions (no retraining).

RANK = "higher": the published implementation, np.quantile(s, ceil((n+1)b)/n, method="higher"), which returns order statistic k+1.
RANK = "exact":  the stated rule, the k-th smallest score with k = ceil((n+1)b) (method="inverted_cdf"); k > n gives the largest score.
python recalibrate.py ROOT OUT_DIR [FD002]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
FD002 = len(sys.argv) > 3 and sys.argv[3] == "FD002"
SRC = ({"IID": "FD004_FD002_IID_W30_Results", "DS-A": "FD004_FD002_DS_A_W30_Results", "DS-B": "FD004_FD002_DS_B_W30_Results"} if FD002 else
       {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"})
A = 0.20


def cq(s, b, rank):
    n = len(s); k = int(np.ceil((n + 1) * b))
    if rank == "higher":
        return float(np.quantile(s, min(1.0, k / n), method="higher"))
    return float(np.sort(s)[min(k, n) - 1])


def load(cond, seed):
    d = ROOT / SRC[cond]
    cal = pd.read_csv(d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
    t = pd.read_csv(d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    return cal, t[t.seed == seed].reset_index(drop=True)


def corrections(cal, rank):
    lc, uc, yc = cal.q10.values, cal.q90.values, cal.true_RUL.values
    s2 = np.maximum(lc - yc, yc - uc)
    out = {"Raw Quantiles": (0.0, 0.0), "Window CQR": (cq(s2, 1 - A, rank),) * 2,
           "Asymmetric CQR": (cq(lc - yc, 1 - A / 2, rank), cq(yc - uc, 1 - A / 2, rank))}
    b = np.array([np.quantile(s2[cal.engine.values == e], 0.80) for e in np.unique(cal.engine)])
    out["Balanced Engine CQR"] = (cq(b, 1 - A, rank),) * 2
    reg = None
    if "endpoint_regime" in cal:
        reg = {r: (cq((g.q10 - g.true_RUL).values, 1 - A / 2, rank), cq((g.true_RUL - g.q90).values, 1 - A / 2, rank))
               for r, g in cal.groupby("endpoint_regime")}
    return out, reg, b


def evaluate(t, lo, hi):
    y = t.true_RUL.values; cov = (y >= lo) & (y <= hi); w = hi - lo
    wk = w + (2 / A) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    e = pd.Series(cov).groupby(t.engine.values).mean() * 100
    return dict(PICP=100 * cov.mean(), MPIW=w.mean(), Winkler=wk.mean(), eng_mean=e.mean(), eng_median=e.median(),
                eng_p10=np.percentile(e, 10), eng_p25=np.percentile(e, 25), eng_worst=e.min(), below80=int((e < 80).sum()),
                below70=int((e < 70).sum()), mid_PICP=100 * cov[t.stage.values == "Mid"].mean()), e


rows, per_engine = [], []
for rank in ("higher", "exact"):
    for cond in SRC:
        seeds = sorted(pd.read_csv(ROOT / SRC[cond] / "test_predictions_rowlevel.csv", usecols=["seed"]).seed.unique())
        for seed in seeds:
            cal, t = load(cond, seed)
            corr, reg, b = corrections(cal, rank)
            lt, ut = t.q10.values, t.q90.values
            for name, (dl, du) in corr.items():
                m, e = evaluate(t, np.maximum(0, lt - dl), np.maximum(0, ut + du))
                rows.append(dict(rank=rank, condition=cond, seed=seed, method=name, corr_lower=dl, corr_upper=du, M_cal_engines=len(b), **m))
                per_engine += [dict(rank=rank, condition=cond, seed=seed, method=name, engine=k, coverage=v) for k, v in e.items()]
            if reg is not None and "endpoint_regime" in t and cond != "DS-A":  # not applicable when the test regime is absent from calibration
                dl = t.endpoint_regime.map(lambda r: reg[r][0]).values; du = t.endpoint_regime.map(lambda r: reg[r][1]).values
                m, e = evaluate(t, np.maximum(0, lt - dl), np.maximum(0, ut + du))
                rows.append(dict(rank=rank, condition=cond, seed=seed, method="Regime-conditional Asym. CQR", **m))
                per_engine += [dict(rank=rank, condition=cond, seed=seed, method="Regime-conditional Asym. CQR", engine=k, coverage=v) for k, v in e.items()]
res = pd.DataFrame(rows); res.to_csv(OUT / "recalibrated_by_seed.csv", index=False)
pd.DataFrame(per_engine).to_csv(OUT / "recalibrated_per_engine.csv", index=False)
print("rows", len(res))
