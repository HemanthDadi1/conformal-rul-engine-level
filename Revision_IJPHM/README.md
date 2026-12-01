# Revision for IJPHM (after the JRSE rejection), 2026-12-01
Everything here is computed from saved calibration and test predictions; no model was retrained. Inputs are the result folders in `FD004_Research`.

| File | What |
|---|---|
| `recalibrate.py ROOT OUT [FD002]` | All calibration rules with the published rank (`higher`) and the exact rank; `out_*/recalibrated_by_seed.csv`, `recalibrated_per_engine.csv` |
| `analyses.py ROOT OUT [FD002]` | Exact rank: width/level baselines, two-level conformal baselines, count bootstrap, calibration-engine leave-one-out, level sensitivity |
| `notebooks/16_FD004_Unshifted_Control.ipynb` | Colab, inference only: same models and test engines, unshifted endpoints (reviewer 2, comment 7) |
| `notebooks/17_FD004_Encoding_Selection_Clean.ipynb` | Colab, 15 small trainings: regime-encoding comparison on training engines only (reviewer 2, comment 3) |
| `out_fd004/original_vs_rerun_seed42.csv` | Original fixed-budget run against the rerun (reviewer 3, comment 6) |

## Checks
- With the published rank the recomputation reproduces every published PICP, MPIW, Winkler, engine count, P10 and worst-engine value for all
  methods, conditions and seeds on FD004 and FD002 (max difference 1.5e-5, float rounding).
- Notebook 16's data preparation reproduces the frozen shifted test sets (2,043 DS-A and 1,623 DS-B windows); unshifted: 6,168 and 6,588.

## Findings
1. **Rank (reviewer 2, comment 2).** `method="higher"` returns order statistic k+1. Window and asymmetric CQR barely move (thousands of windows);
   Balanced Engine CQR does, because one rank among 25-37 engine scores is a large step. Five-seed means, published -> exact:
   IID 92.80% / 78.85 cycles / 3.2 engines below 80% -> 90.66% / 70.16 / 5.0; DS-A 89.86 / 70.19 / 9.0 -> 88.46 / 66.77 / 10.4;
   DS-B 90.38 / 75.99 / 8.6 -> 88.05 / 69.46 / 10.8. Seed 42 DS-A: 8 -> 13 engines below 80%. Implied pooled level: 93% -> 90.3-92.1%.
2. **Width effect holds with the exact rank.** Width-matched asymmetric CQR and Window CQR at the implied level match Balanced (IID 4.4 / 5.0 vs
   5.0 engines; DS-A 10.8 / 10.4 vs 10.4; DS-B 11.0 / 10.8 vs 10.8).
3. **What the engine-level rule targets.** It aims for P(new engine covered >= 80%) >= 80% under engine exchangeability. Share of test engines
   at >= 80% (five-seed mean): IID 0.79, DS-A 0.73, DS-B 0.72. FD002: 0.84, 0.75, 0.79. On target without shift, below it under shift.
4. **Level sensitivity.** At every nominal level from 70% to 95%, pooled rules (Window, Asymmetric) leave 30-66% of engines below that level;
   the engine-level rule puts 79-99% (IID) and 61-98% (shift) of engines at or above it, at a larger width.
5. **Two-level (hierarchical) baselines** (engine-equal weights; one window per engine, 200 subsamples) target average-engine coverage and sit
   between pooled and engine-level: IID 7.8 / 8.6 engines below 80%, DS-A 18.6 / 18.8, DS-B 20.2 / 20.0.
6. **Counts with engine-bootstrap 95% intervals (seed 42, exact).** IID 10 [5, 15] vs 4 [1, 8]; DS-A 23 [17, 29] vs 13 [7, 19];
   DS-B 23 [17, 29] vs 7 [3, 12] (Asymmetric vs Balanced).
7. **Influence of single calibration engines (seed 42).** Dropping one calibration engine moves the Balanced correction 11.5-13.2 (IID),
   6.1-7.6 (DS-A), 14.3-19.9 cycles (DS-B), and the count below 80% to 4-5, 13-14 and 7-12. DS-B depends on a few calibration engines.
8. **Original vs rerun.** Coverage within 1.4 points (published rank); RMSE within 0.9 cycles; but the persistent set differs:
   9 engines originally, 5 in the rerun (6 with the exact rank). Reviewer 3 is right that this belongs in the paper.

## Still to do
- Run notebook 16 on Colab, then compare shifted vs unshifted on the same engines (by life stage).
- Run notebook 17 on Colab (dev-fit 150 / dev-val 37 engines = the 200 IID training engines minus the 13 DS test engines; split checked locally).
  Caveat to state: the saved tensors' sensor scaling was fitted on all 200 training engines (unsupervised, no labels).
- Regenerate every table, figure and number of the merged paper with the exact rank; verify the two hierarchical-conformal references before citing.

## Unshifted control (notebook 16, run 2026-11-30; `compare_unshifted.py`, `out_fd004/shifted_vs_unshifted_by_seed.csv`)
Same five models per protocol, same 38 test engines, same calibration (exact rank); only the test endpoints differ. Five-seed means:
| | Asym. shifted | Asym. unshifted | Balanced shifted | Balanced unshifted | RMSE shifted / unshifted |
|---|---|---|---|---|---|
| DS-A | 74.70% | 74.56% (stage-standardized 74.27) | 88.46% | 88.16% (87.98) | 25.00 / 25.26 |
| DS-B | 73.90% | 75.24% (74.87) | 88.05% | 89.59% (89.38) | 25.20 / 24.14 |
Per-engine Balanced coverage on shifted vs unshifted endpoints correlates r = 0.91-0.94 (DS-A) and 0.84-0.94 (DS-B); most engines below 80%
on shifted endpoints are also below 80% on unshifted ones (seed 42: 11 of 13 in DS-A, 5 of 7 in DS-B).
**Conclusion:** the held-out regime (DS-A) costs nothing on these engines; the envelope shift (DS-B) costs about 1.3-1.5 points pooled and
3.6-5.7 points in mid-life. The drop "from IID" in the paper comes mainly from the engine split (these 38 test engines are covered worse than
the calibration engines even without shift), and engine-level failures are properties of the engines, not of the shift.

## Clean encoding selection (notebook 17, run 2026-11-30; `FD004_Encoding_Selection_Clean/`)
187 training engines (150 fit / 37 validation), none of them an IID validation or DS-A/DS-B test engine. Development-validation RMSE, five seeds:
one-hot 17.93 ± 0.35, embedding 18.91 ± 0.32, scalar 19.28 ± 0.42; one-hot lowest in all 5 seeds (margin 0.82-1.15 cycles).
**Conclusion:** the frozen one-hot choice does not depend on the test engines (reviewer 2, comment 3). Table 1 should report this clean comparison.

## Part II at the exact rank, and notebook 16b (2026-12-01)

Scripts: `exact_root.py` (mirror of the result folders with exact-rank intervals; the published rank must reproduce the saved
intervals first, max diff 2e-5), the unchanged `matched_compare.py` run on that mirror, `p2_exact/ensembles_exact.py` and
`p2_exact/equal_width_30v60_exact.py` (only the rank changed), `compare_unshifted_w60.py`.

**Matched 30 vs 60 (five seeds, Balanced engines below 80%):** IID 5.6 → 4.0, DS-A 13.2 → 10.4, DS-B 12.6 → 9.8
(published 3.6 → 3.6, 11.2 → 8.4, 10.6 → 8.4). Per-seed change under shift: DS-A −5, −5, −4, +1, −1; DS-B 0, +1, −6, −5, −4.
The published "fewer in 9 of 10 shift pairs, never more, sign test p ≈ 0.004" does not hold: 7 fewer, 2 more, 1 tie
(sign test p ≈ 0.18). DS-A Balanced mid-life coverage rises in 4 of 5 seeds (seed 789: −3.6), not all five. RMSE unchanged.
Persistent engines: DS-A 30 cycles now 17, 105, 115, 120, 156, 184, 200, 240; 60 cycles 17, 156, 240; DS-B 17, 39, 156, 184, 240
→ 17, 156, 184, 240.

**Ensembles:** RMSE and the bootstrap intervals are unchanged (rank-free). Balanced engines below 80% (matched): IID 5 → 4,
DS-A 10 → 9, DS-B 13 → 9.

**Equal width:** ensembles 60 ≤ 30 in 9 of 9 cells (DS-B 16.0 → 9.5, 11.0 → 6.0, 7.4 → 4.0); single seeds better 28, worse 13,
tied 1 of 42. Essentially the published result.

**Notebook 16b, is the context gain a shift effect?** Same 30- and 60-cycle models, scored on shifted and unshifted endpoints
of the same engines (matched within each test set), Balanced, 60 − 30 five-seed mean:

| | engines < 80% | mid-life coverage | mid-life RMSE |
|---|---|---|---|
| DS-A shifted | −2.8 | +9.3 | −3.1 |
| DS-A unshifted | −2.2 | +8.5 | −3.1 |
| DS-B shifted | −2.8 | +6.0 | −7.8 |
| DS-B unshifted | −1.2 | +1.2 | −6.1 |

Under DS-A the gain is the same without shift: it is a mid-life effect of the longer context, not a shift effect. Under DS-B part
of the coverage gain appears only under shift, but the point-error gain is mostly there without it. Files:
`out_fd004/w60_shifted_vs_unshifted_by_seed.csv`, `w60_minus_w30_paired.csv`, `w60_shifted_vs_unshifted_per_engine.csv`.

**Sweep, factorial, FD002 at the exact rank (notebook 18, 2026-12-01).** Notebook 18 wrote calibration predictions for the 21
runs that saved none (`FD004_Calibration_Predictions/`, 105 files); the published-rank corrections rebuilt from them match
`corrections_by_seed.csv` (max diff 9e-5) and every run reproduces its saved intervals (max diff 1e-4). Outputs in
`p2_exact/factorial_sweep/` and `p2_exact/fd002/`. RMSE is unchanged everywhere; Balanced engines below 80% rise by 1 to 2.

- Sweep (matched on 90-cycle endpoints), Balanced engines below 80% at 30/45/60/90: IID 5.4, 4.6, 4.2, 4.0; DS-A 13.8, 11.0,
  11.0, 7.8; DS-B 13.8, 10.6, 11.0, 12.0 (published 3.6-4.0; 12.2-7.0; 11.0-9.6). DS-A 90 − 30: −6.0 ± 2.6, fewer in 5 of 5
  seeds (published −5.2 ± 2.2, 5/5). DS-B 90 − 30: −1.8, 4/5 lower.
- Factorial, 60 − 30 engines below 80% (collapsed seeds excluded): BiLSTM+attention DS-A −2.8 (4/5), IID −1.6 (3/5);
  BiLSTM no attention DS-A −1.75 (2/4), IID −1.0; LSTM+attention DS-A −0.5, IID −1.2; LSTM no attention DS-A +3.0 (1/4 lower),
  IID +0.5. The most accurate DS-A 60-cycle models (LSTM no attention 17.9, BiLSTM no attention 17.4 cycles) leave 14.0 and 9.75
  engines below 80%, against 10.4 for the Part I model at 25.3: accuracy does not buy engine-level coverage.
- FD002 matched 60 − 30 engines below 80%: IID +1.8 (per seed 0, +5, −7, +1, +10), DS-A −3.0 (−1, −3, −6, +1, −6),
  DS-B −1.2 (+2, −2, −1, −5, 0). Published: IID −1.2, DS-A −3.4, DS-B −1.0. RMSE gains unchanged (5/5 seeds for IID and DS-B).


**Notebook 18** (`notebooks/18_Calibration_Predictions_Missing_Runs.ipynb`, Colab, inference only): writes calibration predictions
for those 21 runs to `FD004_Calibration_Predictions/`. Built by `make_nb18.py` from the generator's own data cell; locally verified
that the rebuilt test windows equal the saved ones for all 21 runs. In Colab it also checks the re-predicted test quantiles and the
published-rank corrections against the saved files. Afterwards: `python exact_root.py .. exact_root`, then rerun
`matched_factorial_sweep.py` and `matched_compare_fd002.py` on `exact_root`.

## Maintenance cost of width and fault-mode proxy (2026-12-01; `maintenance_and_faultmode.py`, `out_maintenance/`)
Reviewer 2.5 and 3.2. Rule: maintain at the first cycle where the unclipped lower bound (q10 minus the lower-tail correction, exact rank)
is <= h, h = 0/10/20, tuned on nothing. DS-A/DS-B monitor every cycle of the test engines (shifted + unshifted endpoints, notebook 16).
Replaces the oracle-threshold Paper 3 pilot for the paper. Five-seed means at h = 0 (failures; wasted cycles per engine):
IID Asym 0.4; 20.0, Balanced 0.0; 43.7. DS-A Asym 17.6 (7-33); 9.7, Balanced 0.2; 31.2. DS-B Asym 10.8 (1-26); 8.8, Balanced 0.0; 30.2.
Asym with h = 10: IID 0.0; 38.0, DS-A 0.2; 30.2, DS-B 0.2; 25.2. The engine-level width costs 21-24 cycles per engine, about a 10-cycle lead.
Fault-mode proxy (from `FD004_Paper3_Pilot/engine_table.csv`): 7 of 8 persistent engines are >= 1.1 SD from their cluster's mean life;
all but unit 184 short-lived and over-predicted in mid-life by 54-69 cycles; 184 long-lived, under-predicted by 45-54. Spearman(z, mid bias)
-0.76 / -0.84 / -0.79. Merged draft v2: `merged/FD004_merged_draft_v2.md` (Section 5.6 new, 5.5 fault-mode paragraph, Section 6 condensed).
