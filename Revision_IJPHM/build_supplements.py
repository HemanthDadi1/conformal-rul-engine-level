"""Supplementary Data S1 and S2 of the merged IJPHM paper, from saved outputs only (exact conformal rank unless a sheet says otherwise).
Rank-independent sheets (splits, thresholds, convergence, preprocessing) are copied from the earlier Part I / Part II workbooks.
python build_supplements.py ROOT OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R, P2 = ROOT / "Revision_IJPHM", ROOT / "Revision_IJPHM/p2_exact"
TITLE = ("Pooled coverage hides engine-level failures of conformal RUL intervals: engine heterogeneity, "
         "operating-condition shift and predictor design on C-MAPSS")
old1, old2 = pd.ExcelFile(ROOT / "Supplementary_Data_S1.xlsx"), pd.ExcelFile(ROOT / "Supplementary_Data_S2.xlsx")
csv = lambda p: pd.read_csv(p)


def write(path, sheets, readme):
    names = [n for n, _ in sheets]
    assert len(names) == len(set(names)) and all(len(n) <= 31 for n in names), names
    assert set(readme) == set(names), set(names) ^ set(readme)
    rd = pd.DataFrame([("Paper", TITLE)] + [(n, readme[n]) for n in names], columns=["sheet", "description"])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        rd.to_excel(xw, sheet_name="README", index=False)
        for n, df in sheets:
            df.to_excel(xw, sheet_name=n, index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 90 if ws.title == "README" else 40)
    print("wrote", path, len(sheets) + 1, "sheets")


# ------------------------------------------------------------------ S1: calibration, shift, failures, maintenance
SRC = {"IID": "FD004_IID_Rerun_Results", "DS-A": "FD004_DS_A_Rerun_Results", "DS-B": "FD004_DS_B_Rerun_Results"}
kth = lambda s, b: float(np.sort(s)[min(int(np.ceil((len(s) + 1) * b)), len(s)) - 1])
stage_rows = []
for c, d in SRC.items():
    t = pd.read_csv(ROOT / d / "test_predictions_rowlevel.csv").rename(columns={"engine_id": "engine"})
    for seed, ts in t.groupby("seed"):
        cal = pd.read_csv(ROOT / d / f"calibration_predictions_seed{seed}.csv").rename(columns={"engine_id": "engine"})
        s2 = np.maximum(cal.q10 - cal.true_RUL, cal.true_RUL - cal.q90).values
        q = kth(np.array([np.quantile(s2[cal.engine.values == e], 0.8) for e in np.unique(cal.engine)]), 0.8)
        y = ts.true_RUL.values; cov = (y >= np.maximum(0, ts.q10 - q)) & (y <= np.maximum(0, ts.q90 + q)); err = ts.q50.values - y
        st = np.where(y > 80, "Early", np.where(y > 40, "Mid", "Late"))
        for s_ in ("Early", "Mid", "Late"):
            m = st == s_
            stage_rows.append(dict(condition=c, seed=seed, stage=s_, windows=int(m.sum()), RMSE=float(np.sqrt((err[m] ** 2).mean())),
                                   bias_pred_minus_true=float(err[m].mean()), balanced_PICP=100 * float(cov[m].mean())))

rc = lambda f, ds: csv(f).assign(dataset=ds)
both = lambda name: pd.concat([rc(R / "out_fd004" / name, "FD004"), rc(R / "out_fd002" / name, "FD002")], ignore_index=True)
pe = both("recalibrated_per_engine.csv"); pe = pe[pe["rank"] == "exact"].drop(columns="rank")
eng = csv(ROOT / "FD004_Paper3_Pilot/engine_table.csv")[["protocol", "engine", "unit", "mode", "T", "z_within", "mid_bias", "bias"]].rename(
    columns={"engine": "engine_in_saved_files", "mode": "proxy_cluster", "T": "life_cycles", "mid_bias": "mid_life_bias_seed_mean",
             "bias": "bias_seed_mean"})
prot = old1.parse("Protocol")
prot.loc[prot.item == "Asymmetric CQR", "value"] = "k-th smallest score per tail, k = ceil((n+1)(1-alpha/2))"
prot.loc[prot.item == "Balanced Engine CQR", "value"] = "within-engine np.quantile(., 0.80) (linear), then the k-th smallest of the M engine scores, k = ceil((M+1)(1-alpha))"
prot = pd.concat([prot, pd.DataFrame([
    ("Window CQR", "k-th smallest two-sided score, k = ceil((n+1)(1-alpha))"),
    ("archived rank", "earlier versions used np.quantile(s, k/n, method='higher'), i.e. the (k+1)-th score; sheet 'Methods by seed' gives both"),
    ("maintenance rule", "maintain at the first cycle where q10 minus the lower-tail correction (unclipped) <= h; h = 0, 10, 20; nothing tuned")],
    columns=["item", "value"])], ignore_index=True)
enc = csv(ROOT / "FD004_Encoding_Selection_Clean/encoding_selection_clean.csv")
s1 = [
    ("IID split", old1.parse("IID split")), ("DS-A split", old1.parse("DS-A split")), ("DS-B split", old1.parse("DS-B split")),
    ("FD002 splits", old2.parse("FD002 splits")), ("DS-B thresholds", old1.parse("DS-B thresholds")),
    ("Shift preprocessing", old1.parse("Shift preprocessing")), ("Protocol", prot), ("Convergence", old1.parse("Convergence")),
    ("Encoding selection", enc), ("Encoding dev split", csv(ROOT / "FD004_Encoding_Selection_Clean/dev_split.csv")),
    ("Methods by seed", both("recalibrated_by_seed.csv")), ("Per-engine coverage", pe),
    ("Baselines by seed", both("baselines_exact_by_seed.csv")), ("Level sensitivity", both("level_sensitivity_by_seed.csv")),
    ("Count bootstrap seed 42", both("count_bootstrap_seed42.csv")), ("Calibration LOO seed 42", both("balanced_calibration_loo_seed42.csv")),
    ("Unshifted control", csv(R / "out_fd004/shifted_vs_unshifted_by_seed.csv")), ("Life stage by seed", pd.DataFrame(stage_rows)),
    ("Persistent engines", csv(R / "out_maintenance/faultmode_persistent.csv")), ("Fault-mode proxy", eng),
    ("Maintenance by seed", csv(R / "out_maintenance/maintenance_by_seed.csv")),
    ("Maintenance failures", csv(R / "out_maintenance/maintenance_failed_engines.csv")),
    ("Original vs rerun", csv(R / "out_fd004/original_vs_rerun_seed42.csv")),
]
readme1 = {
    "IID split": "FD004 IID protocol. Saved IID files number engines by position (fit/internal_val 1-200, calibration/evaluation 1-49); unit_id is the C-MAPSS unit. Units 184, 185, 247 are saved engines 36, 37, 49.",
    "DS-A split": "C-MAPSS unit ids; fit + internal_val = 174 training, 37 calibration, 38 test engines.",
    "DS-B split": "Same engine split as DS-A.",
    "FD002 splits": "FD002 engine ids by split for IID, DS-A and DS-B (182 training, 39 calibration, 39 test).",
    "DS-B thresholds": "Regime-specific envelope thresholds (0.80 quantile of the RMS standardized operating-setting distance over training engines).",
    "Shift preprocessing": "k-means centres and operating-setting scaler shared by DS-A and DS-B.",
    "Protocol": "Training, calibration and maintenance rules. All results use the exact conformal rank.",
    "Convergence": "Per-seed convergence of the 30-cycle FD004 runs on the restored model (best weights from epoch 31 on).",
    "Encoding selection": "Section 3.3: development-validation RMSE of three regime encodings, training engines only, five seeds.",
    "Encoding dev split": "The 150 fit and 37 validation engines of the encoding selection (no IID held-out or DS test engine).",
    "Methods by seed": "Every calibration rule, condition and seed at the archived ('higher') and exact rank, FD004 and FD002, 30 cycles (Table 2, Table 6). mid_PICP: windows with 40 < RUL <= 80.",
    "Per-engine coverage": "Coverage (%) of every test engine, method, condition and seed, exact rank. FD004 IID engines are saved-file numbers (see 'IID split').",
    "Baselines by seed": "Width-matched, implied-level, Window 80/90/95% and two-level (engine-weighted, subsampled) baselines; frac_engines_ge80 = share of engines covered at >= 80% (Table 3).",
    "Level sensitivity": "Nominal levels 70-95%: pooled coverage, width and share of engines at or above the level (Figure 1).",
    "Count bootstrap seed 42": "Engines below 80% with engine-cluster bootstrap 95% intervals (10,000 resamples), seed 42 (Section 5.1).",
    "Calibration LOO seed 42": "Balanced correction, width and engines below 80% when each calibration engine is dropped in turn (Section 5.3).",
    "Unshifted control": "Same models, calibration and 38 test engines scored on shifted and unshifted endpoints; PICP_stage_std reweights the unshifted coverage to the shifted life-stage mix (Table 4).",
    "Life stage by seed": "Balanced Engine CQR coverage, RMSE and bias by life stage, FD004 30 cycles (Figure 3).",
    "Persistent engines": "Engines below 80% Balanced coverage in all five seeds, with the fault-mode proxy cluster, life, life relative to the cluster (z_within) and seed-averaged mid-life bias (Section 5.5).",
    "Fault-mode proxy": "All test engines: proxy cluster (k-means, k = 2, end-of-life sensor signature, all 249 engines), life, z_within and seed-averaged bias (pred - true) of the 30-cycle model. Diagnostic only; the clusters use end-of-life data.",
    "Maintenance by seed": "Maintenance rule of Section 4.4 per condition, seed, method and lead time h: failures, failure rate and wasted life per engine (Table 5). DS-A/DS-B monitor shifted and unshifted cycles together.",
    "Maintenance failures": "Which engines failed under each rule, seed and lead time.",
    "Original vs rerun": "Seed-42 headline values of the original fixed-budget run against the rerun at the archived and exact rank (Section 8).",
}
write(OUT / "Supplementary_Data_S1.xlsx", s1, readme1)

# ------------------------------------------------------------------ S2: predictor changes
fs = P2 / "factorial_sweep"
s2 = [
    ("Convergence summary", old2.parse("Convergence summary")), ("Convergence all runs", old2.parse("Convergence all runs")),
    ("Flagged runs", old2.parse("Flagged runs")),
    ("Point LSTM 30v60 by seed", csv(ROOT / "FD004_P2E1_vs_P2E8_Results/matched_metrics_by_seed.csv")),
    ("Point LSTM paired", csv(ROOT / "FD004_P2E1_vs_P2E8_Results/paired_difference_60_minus_30_by_seed.csv")),
    ("Point LSTM bootstrap", csv(ROOT / "FD004_P2E1_vs_P2E8_Results/bootstrap_seed42.csv")),
    ("Point LSTM convergence", old2.parse("P2E1 vs P2E8 convergence")),
    ("Matched 30v60 FD004", csv(P2 / "matched/matched_metrics_by_seed.csv")),
    ("Matched 30v60 FD004 paired", csv(P2 / "matched/matched_differences_by_seed.csv")),
    ("Matched 30v60 FD004 boot", csv(P2 / "matched/matched_bootstrap_seed42.csv")),
    ("Matched 30v60 engines", csv(P2 / "matched/matched_problem_engine_counts.csv")),
    ("Context unshifted control", csv(R / "out_fd004/w60_shifted_vs_unshifted_by_seed.csv")),
    ("Context unshifted paired", csv(R / "out_fd004/w60_minus_w30_paired.csv")),
    ("Ensembles", csv(P2 / "ensembles/ensemble_metrics.csv")),
    ("Ensemble bootstrap", csv(P2 / "ensembles/ensemble_bootstrap_60_minus_30.csv")),
    ("Equal width", csv(P2 / "equal_width/equal_width_30v60.csv")),
    ("Window CQR level curves", csv(P2 / "equal_width/window_cqr_level_curves.csv")),
    ("Factorial by seed", csv(fs / "factorial_matched_by_seed.csv")), ("Factorial summary", csv(fs / "factorial_matched_summary.csv")),
    ("Factorial paired", csv(fs / "factorial_matched_paired_vs30.csv")),
    ("Sweep by seed", csv(fs / "sweep_matched_by_seed.csv")), ("Sweep summary", csv(fs / "sweep_matched_summary.csv")),
    ("Sweep paired", csv(fs / "sweep_matched_paired_vs30.csv")),
    ("Matched 30v60 FD002", csv(P2 / "fd002/matched_metrics_by_seed.csv")),
    ("Matched 30v60 FD002 paired", csv(P2 / "fd002/matched_differences_by_seed.csv")),
]
readme2 = {
    "Convergence summary": "Runs per dataset, architecture, protocol and window; converged = restored validation loss <= 0.60 x constant-quantile loss; collapsed = ratio > 0.95.",
    "Convergence all runs": "Every run of Section 6 with restored epoch and loss ratio.",
    "Flagged runs": "The near miss (IID 60-cycle seed 123, ratio 0.61) and the five collapsed runs; collapsed architecture runs are excluded from means, FD002 DS-A seed 789 is included.",
    "Point LSTM 30v60 by seed": "Section 6.1: single-direction point LSTM, 30 vs 60 cycles, 8,862 matched IID endpoints, five seeds.",
    "Point LSTM paired": "Paired 60 - 30 differences per seed for the point LSTM.",
    "Point LSTM bootstrap": "Seed-42 paired engine bootstrap for the point LSTM.",
    "Point LSTM convergence": "Convergence of the ten point-LSTM runs.",
    "Matched 30v60 FD004": "Table 7: Part I model at 30 and 60 cycles on identical endpoints (4,703 IID, 1,753 DS-A, 1,408 DS-B per seed), exact rank.",
    "Matched 30v60 FD004 paired": "Paired 60 - 30 differences per seed.",
    "Matched 30v60 FD004 boot": "Seed-42 paired engine-cluster bootstrap (10,000 resamples).",
    "Matched 30v60 engines": "Number of seeds in which each engine is below 80% Balanced coverage, per condition and window.",
    "Context unshifted control": "Figure 4: 30- and 60-cycle models scored on shifted and unshifted endpoints of the DS test engines, matched within each test set.",
    "Context unshifted paired": "Paired 60 - 30 differences on shifted and unshifted endpoints.",
    "Ensembles": "Five-seed ensembles (quantiles averaged, then calibrated), full test set and matched endpoints (Section 6.2).",
    "Ensemble bootstrap": "Engine-cluster bootstrap of the ensemble 60 - 30 differences.",
    "Equal width": "Engines below 80% and mid-life coverage at mean widths of 60, 70 and 80 cycles, per seed and ensemble (Section 6.2).",
    "Window CQR level curves": "Window CQR swept from 80% to 98% for every model, matched endpoints.",
    "Factorial by seed": "Architecture factorial (BiLSTM/LSTM x attention/none x 30/60 cycles x IID/DS-A), scored on 60-cycle endpoints (Section 6.3).",
    "Factorial summary": "Factorial means with all seeds and with collapsed seeds excluded.",
    "Factorial paired": "Paired 60 - 30 per architecture (improving pairs in parentheses).",
    "Sweep by seed": "Context sweep 30/45/60/90 cycles, scored on 90-cycle endpoints (Section 6.3).",
    "Sweep summary": "Sweep means.",
    "Sweep paired": "Paired 45/60/90 - 30 per condition.",
    "Matched 30v60 FD002": "FD002, 30 vs 60 cycles on matched endpoints (Section 6.3).",
    "Matched 30v60 FD002 paired": "FD002 paired 60 - 30 differences per seed.",
}
write(OUT / "Supplementary_Data_S2.xlsx", s2, readme2)
