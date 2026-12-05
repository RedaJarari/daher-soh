# soh_hybrid experiments (4-5 Dec 2026)

`results/` holds the raw output of every experiment, numbered in order.
All scores are macro-cell MAE in SoH points; "CV" is 5-fold by cell, stratified by domain
(fold of every cell in `results/cv_cell_folds.csv`).

| File | Experiment | Key number |
|---|---|---|
| 00_gru_baseline | Provided GRU, same CV | 4.70 |
| 01_knn_vs_gbdt_and_domain_holdout | Reference curves alone vs LightGBM; 2 domains held out | 2.81 |
| 02_error_breakdown_and_end_hint | Error by #check-ups and horizon; end-of-series hint | 2.46 with hint |
| 03_kfold_by_domain_official_evaluator | Train on 2 domains, test on the 3rd | 5.7 average |
| 04_tuning_round1_one_at_a_time | 11 settings changed one at a time | 2.74-2.90 |
| 05_tuning_round2_combinations | Best combinations, 3 seeds | 2.752 -> 2.693 |
| 06_pasted_features | Team's 16 physics features added as-is | 2.736 (no gain) |
| 07_feature_group_selection | Backward elimination over 14 groups | 2.735 -> 2.635 |
| 08_extreme_value_theory | EVT: end of life, sudden fade, model error tail | see docs |
| 09_selection_confirmation_and_catboost | Selection on fresh seeds; CatBoost vs LightGBM | 2.640; CatBoost +0.14 |
| 10_grid_search | 3x4 grid (leaves x min leaf), 5 folds x 3 seeds = 180 fits | best 2.637 (31 leaves, min leaf 20) |
| 11_evt_validation | EVT goodness of fit and out-of-sample backtest by cell folds | EVT passes the backtest |
| cv_residuals_sample.csv | 400 CV residuals per cell (input of EVT part 3) | |

`scripts/` are the working scripts as they were run (archive, not a library):
`build.py` builds the pair dataset with fold-honest reference curves, `cv.py` is the
CV harness, every other file is one experiment run through it:

```bash
python build.py DIR            # DIR must contain train.pkl (train.parquet as a pickle)
python cv.py DIR run1.py
```

They import the feature code under its earlier names (`features`, `reference` from a
`submissions/soh_hybrid` folder); the maintained version is `src/soh_hybrid/`.
