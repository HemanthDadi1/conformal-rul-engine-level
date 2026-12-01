"""Shifted vs unshifted on the same models, test engines and calibration (exact rank). Reviewer 2, comment 7.
Stage-standardized coverage reweights the unshifted per-stage coverage to the shifted set's stage mix, so a different life-stage
composition of the endpoints cannot explain the gap.  python compare_unshifted.py ROOT OUT"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); A = 0.20
SRC = {"DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
kth = lambda s, b: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * b)), len(s)) - 1])
stage = lambda r: np.where(r > 80, "Early", np.where(r > 40, "Mid", "Late"))
rows = []
for cond, d in SRC.items():
    sh = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    un = pd.read_csv(ROOT / "FD004_Unshifted_Control" / f"{cond}_unshifted_rowlevel.csv")
    assert set(un.engine) == set(sh.engine)
    for seed in sorted(sh.seed.unique()):
        cal = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
        lc, uc, yc, ec = cal.q10.values, cal.q90.values, cal.true_RUL.values, cal.engine.values
        s2 = np.maximum(lc - yc, yc - uc)
        b = np.array([np.quantile(s2[ec == e], 0.80) for e in np.unique(ec)])
        corr = {"Asymmetric CQR": (kth(lc - yc, 0.90), kth(yc - uc, 0.90)), "Balanced Engine CQR": (kth(b, 0.80),) * 2}
        for which, t in (("shifted", sh[sh.seed == seed]), ("unshifted", un[un.seed == seed])):
            y = t.true_RUL.values; st = stage(y)
            for name, (dl, du) in corr.items():
                lo, hi = np.maximum(0, t.q10.values - dl), np.maximum(0, t.q90.values + du); cov = (y >= lo) & (y <= hi)
                e = pd.Series(cov).groupby(t.engine.values).mean() * 100
                rows.append(dict(condition=cond, seed=seed, test=which, method=name, windows=len(y), RMSE=float(np.sqrt(np.mean((t.q50.values - y) ** 2))),
                                 PICP=100 * cov.mean(), MPIW=float((hi - lo).mean()), below80=int((e < 80).sum()), engines=len(e),
                                 **{f"PICP_{k}": 100 * cov[st == k].mean() for k in ("Early", "Mid", "Late")},
                                 **{f"share_{k}": float((st == k).mean()) for k in ("Early", "Mid", "Late")}))
r = pd.DataFrame(rows)
sh_mix = r[r.test == "shifted"].set_index(["condition", "seed", "method"])[["share_Early", "share_Mid", "share_Late"]]
u = r[r.test == "unshifted"].set_index(["condition", "seed", "method"])
r.loc[r.test == "unshifted", "PICP_stage_std"] = (sum(u[f"PICP_{k}"] * sh_mix[f"share_{k}"] for k in ("Early", "Mid", "Late"))).values
r.to_csv(OUT / "shifted_vs_unshifted_by_seed.csv", index=False)
pd.set_option("display.width", 250)
print(r.groupby(["condition", "method", "test"])[["windows", "RMSE", "PICP", "PICP_stage_std", "MPIW", "below80", "PICP_Early", "PICP_Mid", "PICP_Late", "share_Mid"]].mean().round(2).to_string())
