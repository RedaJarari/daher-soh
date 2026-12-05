# RUL estimator: Wiener degradation process

Full write-up with the mathematics: [`rul_estimator.pdf`](rul_estimator.pdf) (source `rul_estimator.tex`).

Remaining useful life (RUL) = EFC from the moment a cell's SoH reaches 95, 90 or 85 % until it
reaches 80 %. Degradation D = 1 − SoH/100 is a Wiener process with drift, so the RUL is inverse
Gaussian. 378 landmark predictions on 126 cells, 5-fold cross-validation by cell.

| Variant | What changes | Median error (EFC) | 90 % interval coverage | Bias (pred / true) |
|---|---|---|---|---|
| A original script | global drift, noise from interpolated `soh_pct` rows | 194 | **9 %** | 1.09 |
| B | global drift, noise from measured check-ups | 196 | 67 % | 0.98 |
| C | drift per cell, Bayesian update from its own check-ups | **151** | **84 %** | 0.63 |
| D | C on a power time scale t^b (b = 0.9) | 147 | 79 % | 0.49 |

True median RUL: 278 EFC. Main findings: the original noise estimate is 47× too small because
`soh_pct` is interpolated between check-ups; a global drift gives every cell the same RUL; a
per-cell drift helps but all Wiener variants stay imprecise (median relative error 60-70 %) and
C, D are pessimistic, because fade is fast at first, then slow, then may collapse (knees).

| Figure | Content |
|---|---|
| ![](figures_rul/01_interpolated_vs_measured.png) | Interpolated rows vs measured check-ups; noise estimates |
| ![](figures_rul/02_wiener_residual_qq.png) | Are check-up increments Gaussian? Heavy tails |
| ![](figures_rul/03_predicted_vs_true.png) | Predicted vs true RUL, all variants |
| ![](figures_rul/04_metrics.png) | Error, coverage and bias by landmark |
| ![](figures_rul/05_population_rul.png) | Population of true RULs vs the single global law |
| ![](figures_rul/06_examples.png) | Predicted end-of-life intervals on 3 cells |

## Run (repo root, `train.parquet` at the root)

```bash
python -m src.rul.original_script   # the team's script, 2 fixes (parquet reader, typo)
python -m src.rul.run_rul           # 4 variants, CV, tables in experiments/rul/, figures in docs/figures_rul/
```

`src/rul/wiener.py` holds the model, estimators and evaluation.
