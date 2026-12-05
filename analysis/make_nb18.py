"""Build notebook 18: calibration predictions for the 21 Part II runs that saved none (inference only).
The data cell is taken verbatim from the generator that made those runs (make_gen_nb.py), so the windows are the ones the
models were trained and evaluated on. python make_nb18.py GENERATOR OUT.ipynb"""
import json, re, sys

gen, out = sys.argv[1:3]
src = open(gen).read()
m = re.search(r'md\("## Data and windows \(identical to the frozen pipeline\)"\)\ncode\(r"""\n(.*?)\n"""\)', src, re.S)
DATA = m.group(1)
assert "def make_windows" in DATA and "X_cal, y_cal, id_cal" in DATA
m2 = re.search(r'@tf\.keras\.utils\.register_keras_serializable\(package="fd004"\)\nclass FastTemporalAttention.*?for i, q in enumerate\(Q\)\]\)\)\n', src, re.S)
CUSTOM = m2.group(0)

RUNS = ([("FD004", c, w, "bilstm_attn") for w in (45, 90) for c in ("IID", "DS-A", "DS-B")] +
        [("FD004", c, w, a) for a in ("lstm_attn", "bilstm_noattn", "lstm_noattn") for w in (30, 60) for c in ("IID", "DS-A")] +
        [("FD002", c, 60, "bilstm_attn") for c in ("IID", "DS-A", "DS-B")])
assert len(RUNS) == 21

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# 18. Calibration predictions for the Part II runs that saved none (exact conformal rank)
The context sweep (45 and 90 cycles), the architecture factorial and the FD002 60-cycle runs saved test predictions but not
calibration predictions, so their intervals cannot be recomputed with the exact conformal rank. This notebook loads each saved
model, rebuilds the windows with the generator's own data cell (copied verbatim), and writes the calibration predictions.
Inference only, no training. Output: `FD004_Calibration_Predictions/<run folder>/calibration_predictions_seed<seed>.csv`;
the result folders are never written to. Two checks per seed: the re-predicted test quantiles must equal the saved ones, and the
published-rank corrections recomputed from the new calibration predictions must equal `corrections_by_seed.csv`.
A run that is already complete is skipped, so the notebook can be rerun after a disconnect.
""")
code(r'''
import os, sys, json, time, tempfile
from pathlib import Path
import numpy as np, pandas as pd
def _find_root():
    for c in [os.environ.get("FD004_ROOT", ""), "/content/drive/MyDrive/FD004_Research", str(Path.home() / "Downloads/FD004_Research")]:
        if c and Path(c, "CMAPSSData/train_FD004.txt").exists():
            return Path(c)
    raise FileNotFoundError("Set FD004_ROOT to the FD004_Research folder.")
if "google.colab" in sys.modules and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive; drive.mount("/content/drive")
ROOT = _find_root(); DEST = ROOT / "FD004_Calibration_Predictions"; DEST.mkdir(exist_ok=True)
print(ROOT, DEST)
''')
code("import tensorflow as tf\nfrom tensorflow.keras.layers import Layer\nQ = [0.10, 0.50, 0.90]\n\n" + CUSTOM + "print(tf.__version__)\n")
code("DATA_CELL = " + repr(DATA) + "\nRUNS = " + repr(RUNS) + "\nprint(len(RUNS), 'runs')\n")
code(r'''
A = 0.20
def cq_higher(s, a):
    n = len(s); return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n), method="higher"))

def run(dataset, cond, w, arch):
    slug = ("" if dataset == "FD004" else f"{dataset}_") + {"IID": "IID", "DS-A": "DS_A", "DS-B": "DS_B"}[cond] + f"_W{w}" + ("" if arch == "bilstm_attn" else f"_{arch}")
    res = ROOT / f"FD004_{slug}_Results"; dest = DEST / res.name; dest.mkdir(exist_ok=True)
    P = json.loads((res / "protocol.json").read_text())
    if all((dest / f"calibration_predictions_seed{s}.csv").exists() for s in P["model_seeds"]):
        print(res.name, "already done"); return
    ns = {"json": json, "DATASET": dataset, "CONDITION": cond, "W": w, "ARCH": arch, "PROTOCOL": P, "ROOT": ROOT,
          "OUT": Path(tempfile.mkdtemp())}   # the data cell's own small file writes go to a throwaway folder
    exec(DATA_CELL, ns)
    X_cal, y_cal, id_cal, X_test = ns["X_cal"], ns["y_cal"], ns["id_cal"], ns["X_test"]
    ref = pd.read_csv(res / "test_predictions_rowlevel.csv"); corr = pd.read_csv(res / "corrections_by_seed.csv")
    for seed in P["model_seeds"]:
        model = tf.keras.models.load_model(res / "models" / f"{slug}_rerun_seed{seed}.keras")
        r = ref[ref.seed == seed]; pt = model.predict(X_test, batch_size=512, verbose=0)
        assert len(r) == len(pt), (res.name, seed, len(r), len(pt))
        d_test = float(np.abs(pt[:, [0, 2]] - r[["q10", "q90"]].to_numpy()).max())
        pc = model.predict(X_cal, batch_size=512, verbose=0); lc, uc = pc[:, 0], pc[:, 2]
        s2 = np.maximum(lc - y_cal, y_cal - uc)
        b = np.array([np.quantile(s2[id_cal == e], 0.80) for e in np.unique(id_cal)])
        c = corr[corr.seed == seed].set_index("method")
        d_corr = max(abs(cq_higher(s2, A) - c.loc["Window", "q"]), abs(cq_higher(b, A) - c.loc["Balanced", "q"]),
                     abs(cq_higher(lc - y_cal, A / 2) - c.loc["Asymmetric", "q_lower"]), abs(cq_higher(y_cal - uc, A / 2) - c.loc["Asymmetric", "q_upper"]))
        print(f"{res.name} seed {seed}: max |test q - saved| = {d_test:.2e}, max |correction - saved| = {d_corr:.2e}")
        assert d_test < 1e-3 and d_corr < 1e-3, "rebuilt windows do not reproduce the saved run"
        pd.DataFrame({"engine_id": id_cal, "true_RUL": y_cal, "q10": lc, "q50": pc[:, 1], "q90": uc}).to_csv(
            dest / f"calibration_predictions_seed{seed}.csv", index=False)
        tf.keras.backend.clear_session()

t0 = time.time()
for spec in RUNS:
    run(*spec); print(f"  {(time.time() - t0) / 60:.1f} min")
print("All done:", sorted(p.name for p in DEST.iterdir()))
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"c{i:02d}"
json.dump(nb, open(out, "w"), indent=1); print("wrote", out)
