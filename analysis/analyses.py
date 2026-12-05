"""Revision analyses on the exact-rank rule (recalibrate.py RANK="exact"), from saved predictions only.
1 width-matched / fixed-level / implied-level baselines   2 engine-bootstrap intervals for engine counts (seed 42)
3 calibration-engine leave-one-out influence on Balanced   4 nominal-level sensitivity   5 engine-level target check
6 two-level (hierarchical) conformal baselines: engine-weighted pooling and one-window-per-engine subsampling
python analyses.py ROOT OUT_DIR [FD002]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.argv += [] ; ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
FD002 = len(sys.argv) > 3 and sys.argv[3] == "FD002"
SRC = ({"IID": "FD004_FD002_IID_W30_Results", "DS-A": "FD004_FD002_DS_A_W30_Results", "DS-B": "FD004_FD002_DS_B_W30_Results"} if FD002 else
       {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"})
A, RNG = 0.20, np.random.default_rng(42)


def kth(s, b):
    """Exact split-conformal quantile: k-th smallest, k = ceil((n+1) b), capped at n."""
    n = len(s); return float(np.sort(s)[min(int(np.ceil((n + 1) * b)), n) - 1])


def wquant(s, w, b):
    o = np.argsort(s); c = np.cumsum(w[o]) / w.sum(); return float(s[o][np.searchsorted(c, b)])


def engine_cov(t, lo, hi):
    cov = (t.true_RUL.values >= lo) & (t.true_RUL.values <= hi)
    return cov, pd.Series(cov).groupby(t.engine.values).mean() * 100


rows, boot, loo, lvl, hier = [], [], [], [], []
for cond, d in SRC.items():
    test = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    for seed in sorted(test.seed.unique()):
        cal = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
        t = test[test.seed == seed].reset_index(drop=True)
        lc, uc, yc, ec = cal.q10.values, cal.q90.values, cal.true_RUL.values, cal.engine.values
        lt, ut = t.q10.values, t.q90.values
        s2 = np.maximum(lc - yc, yc - uc); engines = np.unique(ec)
        b = np.array([np.quantile(s2[ec == e], 0.80) for e in engines])
        ql, qu = kth(lc - yc, 1 - A / 2), kth(yc - uc, 1 - A / 2); qb = kth(b, 1 - A)
        iv = lambda dl, du, l=lt, u=ut: (np.maximum(0, l - dl), np.maximum(0, u + du))
        bal_c = (np.maximum(0, lc - qb), np.maximum(0, uc + qb)); implied = float(((yc >= bal_c[0]) & (yc <= bal_c[1])).mean())
        target_w = float((bal_c[1] - bal_c[0]).mean())
        lo_m, hi_m = 0.0, 200.0
        for _ in range(60):
            m = (lo_m + hi_m) / 2; w = (np.maximum(0, uc + qu + m) - np.maximum(0, lc - ql - m)).mean()
            lo_m, hi_m = (m, hi_m) if w < target_w else (lo_m, m)
        # 6 hierarchical baselines: engine-equal weights (each window weight 1/n_e, finite-sample inflation by engine count)
        w = 1.0 / pd.Series(ec).map(pd.Series(ec).value_counts()).values; M = len(engines)
        q_w = wquant(s2, w, min(1.0, (1 - A) * (M + 1) / M))
        subs = [kth(np.array([RNG.choice(s2[ec == e]) for e in engines]), 1 - A) for _ in range(200)]
        methods = {"Asymmetric CQR": (ql, qu), "Balanced Engine CQR": (qb, qb), "Asymmetric, width-matched": (ql + m, qu + m),
                   "Window CQR at Balanced's implied level": (kth(s2, implied),) * 2,
                   "Engine-weighted pooled CQR": (q_w, q_w), "Subsampled CQR (one window per engine)": (float(np.median(subs)),) * 2}
        for L in (0.80, 0.90, 0.95): methods[f"Window CQR {int(L * 100)}%"] = (kth(s2, L),) * 2
        for name, (dl, du) in methods.items():
            lo, hi = iv(dl, du); cov, e = engine_cov(t, lo, hi)
            rows.append(dict(condition=cond, seed=seed, method=name, PICP=100 * cov.mean(), MPIW=float((hi - lo).mean()),
                             below80=int((e < 80).sum()), frac_engines_ge80=float((e >= 80).mean()), eng_p10=float(np.percentile(e, 10)),
                             eng_worst=float(e.min()), mid_PICP=100 * cov[t.stage.values == "Mid"].mean(), implied_level=100 * implied, n_test_engines=len(e)))
            if seed == 42 and name in ("Asymmetric CQR", "Balanced Engine CQR"):   # 2 engine bootstrap of the count
                ev = e.values; idx = RNG.integers(0, len(ev), (10000, len(ev)))
                bc = (ev[idx] < 80).sum(1); boot.append(dict(condition=cond, method=name, below80=int((ev < 80).sum()),
                                                            lo95=float(np.percentile(bc, 2.5)), hi95=float(np.percentile(bc, 97.5)), n=len(ev)))
        if seed == 42:   # 3 influence: drop one calibration engine at a time, recompute the Balanced correction
            for k, e_out in enumerate(engines):
                q1 = kth(np.delete(b, k), 1 - A); lo, hi = iv(q1, q1); cov, e = engine_cov(t, lo, hi)
                loo.append(dict(condition=cond, dropped_cal_engine=e_out, correction=q1, MPIW=float((hi - lo).mean()), below80=int((e < 80).sum())))
        for L in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):   # 4 level sensitivity: rules and engine target both at level L
            bL = np.array([np.quantile(s2[ec == e], L) for e in engines])
            for name, (dl, du) in {"Window CQR": (kth(s2, L),) * 2, "Asymmetric CQR": (kth(lc - yc, (1 + L) / 2), kth(yc - uc, (1 + L) / 2)),
                                   "Balanced Engine CQR": (kth(bL, L),) * 2}.items():
                lo, hi = iv(dl, du); cov, e = engine_cov(t, lo, hi)
                lvl.append(dict(condition=cond, seed=seed, level=L, method=name, PICP=100 * cov.mean(), MPIW=float((hi - lo).mean()),
                                frac_engines_at_target=float((e >= 100 * L).mean())))
pd.DataFrame(rows).to_csv(OUT / "baselines_exact_by_seed.csv", index=False)
pd.DataFrame(boot).to_csv(OUT / "count_bootstrap_seed42.csv", index=False)
pd.DataFrame(loo).to_csv(OUT / "balanced_calibration_loo_seed42.csv", index=False)
pd.DataFrame(lvl).to_csv(OUT / "level_sensitivity_by_seed.csv", index=False)
pd.set_option("display.width", 250)
r = pd.DataFrame(rows)
print(r.groupby(["condition", "method"], sort=False)[["PICP", "MPIW", "below80", "frac_engines_ge80", "eng_worst", "implied_level"]].mean().round(2).to_string())
print(pd.DataFrame(boot).to_string())
L_ = pd.DataFrame(loo); print(L_.groupby("condition").agg(corr_min=("correction", "min"), corr_max=("correction", "max"), b80_min=("below80", "min"), b80_max=("below80", "max")))
print(pd.DataFrame(lvl).groupby(["condition", "method", "level"])[["PICP", "MPIW", "frac_engines_at_target"]].mean().round(3).unstack("level").to_string())
