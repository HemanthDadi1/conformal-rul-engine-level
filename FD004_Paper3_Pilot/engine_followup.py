"""Follow-up on engine_analysis.py: life relative to the inferred fault-mode group, selectivity, which engines set the zero-failure threshold,
and the figure. python engine_followup.py ROOT OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
F = pd.read_csv(OUT / "engine_features_all249.csv", index_col="unit"); E = pd.read_csv(OUT / "engine_table.csv").drop(columns=["z_within"], errors="ignore")
g = F.groupby("mode")["T"]; F["z_within"] = (F["T"] - g.transform("mean")) / g.transform("std")
E = E.merge(F[["z_within"]], left_on="unit", right_index=True)
pd.set_option("display.width", 200)
print("Hard engines: life relative to their own inferred fault-mode group (z), and the sign of the Part I error")
h = E[(E.hard | E.extra) & (E.protocol != "DS-B")][["protocol", "engine", "unit", "mode", "T", "z_within", "mid_bias"]]
print(h.round(2).to_string(index=False))
for proto in ("IID", "DS-A", "DS-B"):
    s = E[E.protocol == proto]; r = spearmanr(s.z_within, s.mid_bias)
    big = s[s.z_within.abs() >= 1.1]; hard = s[s.hard | s.extra]
    print(f"{proto}: Spearman(z_within, mid-life signed error) = {r.statistic:+.2f} (p={r.pvalue:.4f}); engines with |z| >= 1.1: {len(big)} of {len(s)}; "
          f"hard engines with |z| >= 1.1: {int((hard.z_within.abs() >= 1.1).sum())} of {len(hard)}; hard engines with the error opposite to z: {int((np.sign(hard.z_within) == -np.sign(hard.mid_bias)).sum())} of {len(hard)}")
# which engines set the zero-failure threshold
RUN = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
val_sorted = np.sort(np.random.RandomState(42).permutation(np.arange(1, 250))[:49])
print("\nEngines that set the zero-failure threshold (largest required h, raw q10, 30 cycles), count over 5 seeds [* = in the hard set]:")
HARD = {"IID": [36, 37, 49], "DS-A": [17, 156, 184, 194, 240], "DS-B": [17, 156, 184, 194, 240]}
for proto, d in RUN.items():
    p = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    if proto == "IID": p["cycle"] += 30
    p = p[p.cycle >= 60]; Tm = (p.cycle + p.true_RUL)[p.true_RUL < 125].groupby(p.engine).first()
    need = p[p.cycle < p.engine.map(Tm)].groupby(["seed", "engine"]).q10.min().reset_index()
    top = need.loc[need.groupby("seed").q10.idxmax()]
    print("  ", proto, {f"{int(e)}{'*' if int(e) in HARD[proto] else ''}": int(c) for e, c in top.engine.value_counts().items()})

# figure
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e3e0"
C0, C1, GREY = "#2a78d6", "#eb6834", "#c9c8c2"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.4), dpi=150)
rng = np.random.RandomState(1)
for m, col, name in ((0, C0, "Cluster A: shorter-lived (146 engines)"), (1, C1, "Cluster B: longer-lived (103 engines)")):
    s = F[F["mode"] == m]; a.scatter(s["T"], m + rng.uniform(-0.28, 0.28, len(s)), s=14, color=col, alpha=0.55, lw=0, label=name)
hardunits = {(p, u) for p, u in zip(E.protocol, E.unit) if False}
H = E[(E.hard | E.extra) & (E.protocol != "DS-B")].drop_duplicates("unit")
for _, r in H.iterrows():
    a.scatter(r["T"], r["mode"], s=60, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
for text, xy, off in (("units 156, 194, 240, 17", (145, 0), (22, -22)), ("unit 247", (211, 1), (-8, 13)), ("unit 185", (259, 1), (0, 13)), ("unit 184", (379, 1), (0, 13))):
    a.annotate(text, xy, xytext=off, textcoords="offset points", ha="center", fontsize=8.5, color=INK)
a.set_yticks([0, 1]); a.set_yticklabels(["Cluster A", "Cluster B"], color=MUTED); a.set_ylim(-0.7, 1.7); a.set_xlabel("Life, cycles to failure", color=MUTED)
a.set_title("Engines by inferred fault-mode cluster; hard engines ringed", loc="left", fontsize=10, color=INK)
mk = {"IID": "o", "DS-A": "s"}
for proto in ("IID", "DS-A"):
    s = E[E.protocol == proto]; hard = s.hard
    b.scatter(s.z_within[~hard], s.mid_bias[~hard], s=22, marker=mk[proto], color=GREY, lw=0, label=f"{proto}, other engines")
    b.scatter(s.z_within[hard], s.mid_bias[hard], s=48, marker=mk[proto], color=C1 if proto == "IID" else C0, lw=0, label=f"{proto}, hard engines")
    for _, r in s[hard].iterrows():
        b.annotate(str(int(r.unit)), (r.z_within, r.mid_bias), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
b.axhline(0, color=MUTED, lw=0.8); b.axvline(0, color=MUTED, lw=0.8)
b.set_xlabel("Life relative to own cluster (sd)", color=MUTED); b.set_ylabel("Mid-life error, predicted minus true RUL (cycles)", color=MUTED)
b.set_title("The model predicts a typical life for the group", loc="left", fontsize=10, color=INK)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0); ax.legend(frameon=False, fontsize=8, loc="best")
fig.suptitle("Hard engines are those whose life departs from their group's typical life, in the direction opposite to the error", x=0.012, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "hard_engines.png"); plt.close(fig)
E.to_csv(OUT / "engine_table.csv", index=False)
