"""Mirror every result folder with its interval columns recomputed at the exact conformal rank, so the unchanged Part II
scripts (matched_compare, matched_factorial_sweep, matched_compare_fd002) can be rerun on it.
Before writing, the published rank ("higher") must reproduce the saved intervals; a folder that fails is reported and skipped.
python exact_root.py ROOT MIRROR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, MIR = Path(sys.argv[1]), Path(sys.argv[2]); MIR.mkdir(parents=True, exist_ok=True)
A = 0.20
NAMES = {"window": ("window_lower", "window_upper"), "asym": ("asymmetric_lower", "asymmetric_upper"),
         "bal": ("balanced_lower", "balanced_upper")}
SHORT = {"asym": ("asym_lower", "asym_upper"), "bal": ("bal_lower", "bal_upper")}


def cq(s, b, rank):
    n = len(s); k = int(np.ceil((n + 1) * b))
    return float(np.quantile(s, min(1.0, k / n), method="higher")) if rank == "higher" else float(np.sort(s)[min(k, n) - 1])


def corr(cal, rank):
    lc, uc, yc = cal.q10.values, cal.q90.values, cal.true_RUL.values
    s2 = np.maximum(lc - yc, yc - uc); eng = cal.engine_id.values if "engine_id" in cal else cal.engine.values
    b = np.array([np.quantile(s2[eng == e], 0.80) for e in np.unique(eng)])
    return {"window": (cq(s2, 1 - A, rank),) * 2, "asym": (cq(lc - yc, 1 - A / 2, rank), cq(yc - uc, 1 - A / 2, rank)),
            "bal": (cq(b, 1 - A, rank),) * 2}


report = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "test_predictions_rowlevel.csv").exists()):
    out = MIR / d.name; out.mkdir(exist_ok=True)
    for f in d.iterdir():
        if f.name != "test_predictions_rowlevel.csv" and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    t = pd.read_csv(d / "test_predictions_rowlevel.csv")
    cols = {k: (v if v[0] in t else SHORT.get(k, ("", ""))) for k, v in NAMES.items()}
    cols = {k: v for k, v in cols.items() if v[0] in t}
    maxdiff, ok = 0.0, True
    for seed in t.seed.unique():
        cf = d / f"calibration_predictions_seed{seed}.csv"
        if not cf.exists():  # runs that saved none: written later by notebook 18
            cf = ROOT / "FD004_Calibration_Predictions" / d.name / cf.name
        if not cf.exists():
            ok = False; break
        cal = pd.read_csv(cf); m = t.seed == seed
        hi, ex = corr(cal, "higher"), corr(cal, "exact")
        for k, (lo_c, up_c) in cols.items():
            for (rank_c, store) in ((hi, False), (ex, True)):
                dl, du = rank_c[k]
                lo = np.maximum(0, t.loc[m, "q10"] - dl); up = np.maximum(0, t.loc[m, "q90"] + du)
                if not store:
                    maxdiff = max(maxdiff, float(np.abs(lo - t.loc[m, lo_c]).max()), float(np.abs(up - t.loc[m, up_c]).max()))
                else:
                    t.loc[m, lo_c], t.loc[m, up_c] = lo, up
                    cov_c = lo_c.replace("_lower", "_covered")
                    if cov_c in t:
                        t.loc[m, cov_c] = (t.loc[m, "true_RUL"] >= lo) & (t.loc[m, "true_RUL"] <= up)
    ok = ok and maxdiff < 1e-3
    report.append(dict(folder=d.name, rules=",".join(cols), reproduced=ok, max_abs_diff_higher=maxdiff))
    tp = out / "test_predictions_rowlevel.csv"
    if tp.is_symlink() or tp.exists():
        tp.unlink()  # never write through a symlink into the original folder
    if ok:
        t.to_csv(tp, index=False)
    else:
        tp.symlink_to((d / "test_predictions_rowlevel.csv").resolve())
r = pd.DataFrame(report); r.to_csv(MIR / "exact_root_report.csv", index=False)
print(r.to_string(index=False))
