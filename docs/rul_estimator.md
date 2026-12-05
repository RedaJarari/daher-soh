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

## The original script in four pictures (`figures_rul/simple/`)

| Figure | What it shows |
|---|---|
| ![](figures_rul/simple/S1_script_assumption_vs_reality.png) | **S1.** Orange: 30 cells simulated with the script's θ and σ, starting at SoH 90 %. Grey: the 126 real cells from the moment they reach 90 %. The script imagines every cell falls along the same straight line and reaches 80 % after about 320 EFC; real cells reach it anywhere from 20 to 2,500 EFC |
| ![](figures_rul/simple/S2_same_prediction_for_every_cell.png) | **S2.** Two real cells at SoH 90 %. The script gives both the same answer (323 EFC left, 90 % sure 272–383). The short-lived one had 63 EFC left, the long-lived one 1,166 |
| ![](figures_rul/simple/S3_true_life_vs_interval.png) | **S3.** Each dot is a cell's true remaining life from SoH 90 %. The band is the script's 90 % interval: it catches 8 of 126 cells. With the noise measured on check-ups (right), the band catches 84 of 126 |
| ![](figures_rul/simple/S4_outcomes.png) | **S4.** For each landmark: share of cells that died earlier than the interval (orange), inside it (blue), or lived longer (green). Original script: about half die earlier, 40 % live longer, under 15 % inside. Per-cell drift: 82-88 % inside |

## Detailed figures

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
python -m src.rul.simple_plots      # the 4 simple figures of the original script
```

`src/rul/wiener.py` holds the model, estimators and evaluation.
