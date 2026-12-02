# Engine-level reliability of conformal RUL intervals on C-MAPSS

Code, saved predictions and results for the paper *Pooled coverage hides engine-level failures of conformal RUL intervals:
engine heterogeneity, operating-condition shift and predictor design on C-MAPSS* (manuscript under review).

The question: conformal prediction intervals for remaining useful life (RUL) meet their pooled coverage target, but do they
hold for each engine? On NASA C-MAPSS FD004 (with a replication on FD002), a bidirectional LSTM quantile model is trained with
five seeds under standard evaluation and two operating-condition shifts, and every calibration rule is evaluated per engine.

Everything here is computed from the saved predictions; no step needs retraining. All results use the exact split-conformal
rank (the k-th smallest score, k = ceil((n+1)(1-alpha))).

## Layout

The repository root plays the role of `ROOT` in every script.

| Path | Contents |
|---|---|
| `FD004_*_Results/` | One folder per training run (30 runs plus the point-LSTM comparison): protocol, engine split, convergence check, trained models, training histories, row-level calibration and test predictions, SHA-256 manifest |
| `FD004_Unshifted_Control/` | Predictions of the same models on the unshifted endpoints of the DS-A and DS-B test engines (notebooks 16, 16b) |
| `FD004_Calibration_Predictions/` | Calibration predictions of the 21 runs that saved none (notebook 18) |
| `FD004_Encoding_Selection_Clean/` | Regime-encoding comparison on training engines only (notebook 17) |
| `FD004_Paper3_Pilot/` | Fault-mode proxy: engine clusters, life and errors (`engine_table.csv`) and the scripts that made them |
| `Revision_IJPHM/` | All analysis scripts for the paper, the Colab notebooks 16-18, and their outputs (`out_fd004`, `out_fd002`, `out_maintenance`, `p2_exact`) |
| `Revision_IJPHM/merged/` | `numbers.md` (every number in the paper's tables) and Figures 1-4 |
| `scripts_part2/` | Matched-endpoint comparison scripts for context length, architectures and FD002 |
| `notebooks_training/` | The notebooks that trained every model (`part1`: 30-cycle runs and FD002; `part2`: 60-cycle, factorial and sweep runs) |
| `Part1_Supplementary_Data_S1.xlsx`, `Part2_Supplementary_Data_S2.xlsx` | Earlier supplements; `build_supplements.py` copies the engine splits and convergence sheets from them |
| `iid_engine_to_unit.csv` | Saved IID engine numbers (positions 1-49) to C-MAPSS unit numbers |

## Reproducing the paper

Python 3.12 or later with the packages in `requirements.txt`. From the repository root:

```bash
python Revision_IJPHM/recalibrate.py . Revision_IJPHM/out_fd004          # every calibration rule, both ranks
python Revision_IJPHM/recalibrate.py . Revision_IJPHM/out_fd002 FD002
python Revision_IJPHM/analyses.py . Revision_IJPHM/out_fd004              # baselines, bootstrap, LOO, level sensitivity
python Revision_IJPHM/analyses.py . Revision_IJPHM/out_fd002 FD002
python Revision_IJPHM/compare_unshifted.py . Revision_IJPHM/out_fd004     # shift vs unshifted control
python Revision_IJPHM/compare_unshifted_w60.py . Revision_IJPHM/out_fd004
python Revision_IJPHM/exact_root.py . Revision_IJPHM/exact_root          # exact-rank copy of every run's intervals
python scripts_part2/matched_compare.py Revision_IJPHM/exact_root Revision_IJPHM/p2_exact/matched
python scripts_part2/matched_factorial_sweep.py Revision_IJPHM/exact_root Revision_IJPHM/p2_exact/factorial_sweep
python scripts_part2/matched_compare_fd002.py Revision_IJPHM/exact_root Revision_IJPHM/p2_exact/fd002
python Revision_IJPHM/p2_exact/ensembles_exact.py . Revision_IJPHM/p2_exact/ensembles
python Revision_IJPHM/p2_exact/equal_width_30v60_exact.py . Revision_IJPHM/p2_exact/equal_width
python Revision_IJPHM/maintenance_and_faultmode.py . Revision_IJPHM/out_maintenance
python Revision_IJPHM/cost_ratio.py . Revision_IJPHM/out_cost             # failure-cost ratio analysis and figure
python Revision_IJPHM/cost_selection.py . Revision_IJPHM/out_cost         # threshold chosen on calibration engines; FD002 cost
python Revision_IJPHM/merged_numbers.py . Revision_IJPHM/merged           # tables and Figures 1-4
python Revision_IJPHM/build_supplements.py . Revision_IJPHM/merged/supplements
```

`Revision_IJPHM/README.md` records what each analysis found and the checks behind it (for example, that the archived rank
reproduces every earlier published value to 1.5e-5).

Retraining or rerunning the Colab notebooks needs the NASA C-MAPSS data, which are not redistributed here. Download
`train_FD004.txt` and `train_FD002.txt` from the NASA Prognostics Data Repository and put them in `CMAPSSData/`.

## Earlier archives

The training runs were first published in
[fd004-conformal-rul-reliability](https://github.com/HemanthDadi1/fd004-conformal-rul-reliability) (calibration, shift, FD002)
and [fd004-degradation-aware-rul](https://github.com/HemanthDadi1/fd004-degradation-aware-rul) (context length, ensembles,
architectures). This repository gathers what the merged paper needs in one place.

## License

MIT (code). The C-MAPSS data belong to NASA and are not included.
