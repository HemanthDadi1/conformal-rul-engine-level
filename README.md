# Engine-level reliability of conformal RUL intervals on C-MAPSS

Code, saved predictions and results for a study of engine-level reliability and failure cost of conformal remaining useful
life (RUL) intervals.

**Paper:** [preprint (PDF)](paper/preprint.pdf), not peer reviewed.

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
| `analysis/` | All analysis scripts, the Colab notebooks 16-18, and their outputs (`out_fd004`, `out_fd002`, `out_maintenance`, `p2_exact`) |
| `analysis/merged/` | `numbers.md` (every number in the main tables) and Figures 1-4 |
| `scripts_part2/` | Matched-endpoint comparison scripts for context length, architectures and FD002 |
| `notebooks_training/` | The notebooks that trained every model (`part1`: 30-cycle runs and FD002; `part2`: 60-cycle, factorial and sweep runs) |
| `Part1_Supplementary_Data_S1.xlsx`, `Part2_Supplementary_Data_S2.xlsx` | Earlier supplements; `build_supplements.py` copies the engine splits and convergence sheets from them |
| `iid_engine_to_unit.csv` | Saved IID engine numbers (positions 1-49) to C-MAPSS unit numbers |

## Reproducing the results

Python 3.12 or later with the packages in `requirements.txt`. From the repository root:

```bash
python analysis/recalibrate.py . analysis/out_fd004          # every calibration rule, both ranks
python analysis/recalibrate.py . analysis/out_fd002 FD002
python analysis/analyses.py . analysis/out_fd004              # baselines, bootstrap, LOO, level sensitivity
python analysis/analyses.py . analysis/out_fd002 FD002
python analysis/compare_unshifted.py . analysis/out_fd004     # shift vs unshifted control
python analysis/compare_unshifted_w60.py . analysis/out_fd004
python analysis/exact_root.py . analysis/exact_root          # exact-rank copy of every run's intervals
python scripts_part2/matched_compare.py analysis/exact_root analysis/p2_exact/matched
python scripts_part2/matched_factorial_sweep.py analysis/exact_root analysis/p2_exact/factorial_sweep
python scripts_part2/matched_compare_fd002.py analysis/exact_root analysis/p2_exact/fd002
python analysis/p2_exact/ensembles_exact.py . analysis/p2_exact/ensembles
python analysis/p2_exact/equal_width_30v60_exact.py . analysis/p2_exact/equal_width
python analysis/maintenance_and_faultmode.py . analysis/out_maintenance
python analysis/cost_ratio.py . analysis/out_cost             # failure-cost ratio analysis and figure
python analysis/cost_selection.py . analysis/out_cost         # threshold chosen on calibration engines; FD002 cost
python analysis/merged_numbers.py . analysis/merged           # tables and Figures 1-4
python analysis/build_supplements.py . analysis/merged/supplements
```

`analysis/README.md` records what each analysis found and the checks behind it (for example, that the archived rank
reproduces every earlier published value to 1.5e-5).

Retraining or rerunning the Colab notebooks needs the NASA C-MAPSS data, which are not redistributed here. Download
`train_FD004.txt` and `train_FD002.txt` from the NASA Prognostics Data Repository and put them in `CMAPSSData/`.

## Earlier archive

The context-length, ensemble and architecture runs were first published in
[fd004-degradation-aware-rul](https://github.com/HemanthDadi1/fd004-degradation-aware-rul). This repository gathers what the
study needs in one place.

## License

MIT (code). The C-MAPSS data belong to NASA and are not included.
