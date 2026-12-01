"""Two additions to the merged paper (reviewer 2.5 and 3.2), exact conformal rank, saved predictions only.

1. Cost of width: maintain an engine at the first scored cycle where the interval's lower bound (unclipped, q10 minus the
   lower-tail correction) is at or below a fixed lead time h (0, 10, 20 cycles). No threshold is tuned on any data. An engine
   fails if no trigger comes before its failure cycle T; otherwise wasted life is T minus the trigger cycle.
2. Fault-mode proxy for the persistent engines, from FD004_Paper3_Pilot/engine_table.csv (two k-means clusters of the
   end-of-life sensor signature; z_within = life relative to the engine's cluster).
python maintenance_and_faultmode.py ROOT OUT"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SRC = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
kth = lambda s, b: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * b)), len(s)) - 1])
PERSIST = {"IID": [184, 247], "DS-A": [17, 105, 115, 156, 184, 240], "DS-B": [17, 39, 156, 184, 240]}
IID_UNIT = {36: 184, 37: 185, 49: 247}  # saved IID engine numbers -> FD004 units (FD004_Paper3_Pilot/README.md)


def lower_corrections(cal):
    lc, uc, y, e = cal.q10.values, cal.q90.values, cal.true_RUL.values, cal.engine_id.values
    s2 = np.maximum(lc - y, y - uc); b = np.array([np.quantile(s2[e == k], 0.8) for k in np.unique(e)])
    return {"Raw quantiles": 0.0, "Asymmetric CQR (80%)": kth(lc - y, 0.9), "Window CQR (80%)": kth(s2, 0.8),
            "Balanced Engine CQR": kth(b, 0.8), "Window CQR (90%)": kth(s2, 0.9), "Window CQR (95%)": kth(s2, 0.95)}


rows, fails = [], []
for proto, d in SRC.items():
    t = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    if proto == "IID":
        t["cycle"] = t["cycle"] + 30  # this file stores the window index; the first endpoint is cycle 30
    else:  # a deployed system sees every cycle: add the same engines' unshifted endpoints (same models, notebook 16)
        u = pd.read_csv(ROOT / "FD004_Unshifted_Control" / f"{proto}_unshifted_rowlevel.csv")
        cols = ["seed", "engine", "cycle", "true_RUL", "q10"]
        t = pd.concat([t[cols], u[cols]], ignore_index=True)
        assert not t.duplicated(["seed", "engine", "cycle"]).any()
    T =(t.cycle + t.true_RUL)[t.true_RUL < 125].groupby([t.seed, t.engine]).first()
    for seed, ts in t.groupby("seed"):
        cal = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine": "engine_id"})
        corr = lower_corrections(cal)
        width = {}
        for m, dl in corr.items():
            for h in (0, 10, 20):
                nf, waste, n = 0, [], 0
                for eng, g in ts.sort_values("cycle").groupby("engine"):
                    Te = T[(seed, eng)]; hit = g.cycle.values[(g.q10.values - dl) <= h]
                    trig = hit[0] if len(hit) else np.inf
                    if trig >= Te:
                        nf += 1; fails.append(dict(protocol=proto, seed=seed, method=m, h=h, engine=eng))
                    else:
                        waste.append(Te - trig)
                    n += 1
                rows.append(dict(protocol=proto, seed=seed, method=m, h=h, correction=dl, engines=n, failures=nf,
                                 failure_rate=nf / n, wasted_life=float(np.sum(waste)) / n))
r = pd.DataFrame(rows); r.to_csv(OUT / "maintenance_by_seed.csv", index=False)
f = pd.DataFrame(fails); f.to_csv(OUT / "maintenance_failed_engines.csv", index=False)
summ = r.groupby(["protocol", "h", "method"]).agg(correction=("correction", "mean"), failures=("failures", "mean"),
                                                   failure_rate=("failure_rate", "mean"), wasted_life=("wasted_life", "mean"),
                                                   wasted_sd=("wasted_life", "std")).round(2)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(summ.to_string())
# share of failures (h = 0) that fall on the persistent engines
f0 = f[f.h == 0].copy()
f0["unit"] = [IID_UNIT.get(e, -1) if p == "IID" else e for p, e in zip(f0.protocol, f0.engine)]
f0["persistent"] = [u in PERSIST[p] for p, u in zip(f0.protocol, f0.unit)]
print("\nFailures at h = 0 on persistent engines (share):")
print(f0.groupby(["protocol", "method"]).persistent.agg(["sum", "count"]).to_string())

# fault-mode proxy
E = pd.read_csv(ROOT / "FD004_Paper3_Pilot/engine_table.csv")
E["unit_fd"] = E.unit
out = []
for p in ("IID", "DS-A", "DS-B"):
    s = E[E.protocol == p]
    rho = spearmanr(s.z_within, s.mid_bias)
    for u in PERSIST[p]:
        x = s[s.unit_fd == u].iloc[0]
        out.append(dict(protocol=p, unit=u, cluster=int(x["mode"]), life=int(x["T"]), z_within=round(x.z_within, 2), mid_bias=round(x.mid_bias, 1)))
    print(f"{p}: Spearman(z_within, mid-life bias) = {rho[0]:.2f} (p = {rho[1]:.1e}), engines with |z| >= 1.1: {(s.z_within.abs() >= 1.1).sum()} of {len(s)}")
fm = pd.DataFrame(out); fm.to_csv(OUT / "faultmode_persistent.csv", index=False); print(fm.to_string(index=False))
print("cluster sizes and life:", E.drop_duplicates("unit").groupby("mode").T.agg(["count", "mean", "std"]).round(0).to_dict())
