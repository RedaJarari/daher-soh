# RUL with confidence: LightGBM forecast + Brownian-motion uncertainty

How each error histogram is computed, step by step with real numbers (French): [`histogramme_calcul.pdf`](histogramme_calcul.pdf).

Write-up with the mathematics: [`rul_hybrid.pdf`](rul_hybrid.pdf) (source `rul_hybrid.tex`), starting with a
roadmap of the whole theory from A to Z.
Starting point: the team's note [`notes/IMG_1663_confidence_note.jpg`](notes/IMG_1663_confidence_note.jpg).

**Idea.** True SoH = LightGBM forecast ŝ(Δe) + error ε, ε ~ N(0, σ²(Δe)). Then the survival
curve is S(Δe) = P(RUL > Δe) = Φ((ŝ(Δe) − 80) / σ(Δe)), and the RUL at confidence 1 − α solves
ŝ(Δe) − 80 = z₁₋α σ(Δe). A Brownian error model gives σ²(Δe) = s₀² + w·Δe + κ·Δe²; fitted on
cross-validation errors, κ = 0: the spread grows like √Δe (2.1 pts at the origin, 4 at 300 EFC,
6.4 at 1,000 EFC).

**Estimating a and b in the note's σ = a + b·Δe (no Brownian motion)** — four estimators on the
cross-validation errors (`python -m src.rul.sigma_estimators`; details in the PDF, section 2):

| Estimator | a | b | Errors inside ±1.645σ |
|---|---|---|---|
| 1. Moments on bins (RMS) | 2.49 | 0.0038 | 87.1 % |
| 2. Regression of \|e\| (E\|e\| = σ√(2/π)) | 3.14 | 0.0004 | 85.6 % |
| 3. Maximum likelihood | 4.72 | 0.00025 | 91.5 % |
| 4. 90 % quantile regression of \|e\| | 4.10 | 0.00063 | 90.0 % |

They disagree because the errors are heavy-tailed (RMS / mean\|e\| = 1.6-2.5 instead of 1.25 for a
Gaussian): the RMS follows the few huge knee errors, the others the bulk. For a 90 % interval,
quantile regression (4) is the recommended estimator.

**Results** (378 RUL predictions, 126 cells never seen in training; true median RUL 278 EFC):

| Method | Median error (EFC) | Median rel. error | 90 % coverage | Bias |
|---|---|---|---|---|
| Wiener, original script | 194 | 70 % | 9 % | 1.09 |
| Wiener, drift per cell | 151 | 63 % | 84 % | 0.63 |
| **LightGBM + note formula, Brownian σ** | **43** | **15 %** | **95 %** | **1.01** |
| LightGBM + note formula, linear σ | 43 | 15 % | 95 % | 1.01 (intervals up to 4× wider) |
| LightGBM + Brownian paths (first passage) | 52 | 21 % | 94 % | 0.89 |
| Brownian σ + empirical error tails | 45 | 16 % | 83 % | 1.03 |

| Figure | Content |
|---|---|
| ![](figures_rul_hybrid/05_errors_histogram_qq.png) | Histogram (log scale) and QQ plot of the standardised errors for the 4 estimators of a, b: peaked centre, heavy tails (1.28 % beyond ±4 vs 0.006 % for a Gaussian) |
| ![](figures_rul_hybrid/09_errors_histogram_qq_soh_above_80.png) | Same as 05, only pairs whose true SoH is above 80 % (783,719 pairs): smaller errors (a = 1.5-2.9, b ≈ 0), tails still heavy (2.5 % beyond ±4) but now mostly positive (pessimistic forecasts). Selection effect: conditioning on the true SoH removes the cells that fell faster than forecast |
| ![](figures_rul_hybrid/10_errors_histogram_qq_soh_above_80_efc_above_200.png) | Same, true SoH > 80 % and target EFC > 200 (749,917 pairs, 101 cells): negative tail almost Gaussian, positive tail (pessimistic forecasts) still very heavy, 3.0 % beyond ±4 |
| ![](figures_rul_hybrid/11_errors_histogram_qq_soh_80_95.png) | 80 % < true SoH < 95 % (780,384 pairs, 131 cells): practically the same as SoH > 80 %, only 3,335 pairs removed |
| ![](figures_rul_hybrid/12_errors_histogram_qq_soh_80_90.png) | 80 % < true SoH < 90 % (736,880 pairs, 131 cells): a = 1.7-2.9, b ≈ 0, 2.1 % beyond ±4, heavy positive tail |
| ![](figures_rul_hybrid/13_errors_histogram_qq_soh_80_85.png) | 80 % < true SoH < 85 % (546,531 pairs, 130 cells): a = 1.8-2.9, b ≈ 0, 2.3 % beyond ±4, positive tail shorter (≈ +8) |
| ![](figures_rul_hybrid/14_errors_histogram_qq_soh_80_81.png) | 80 % < true SoH < 81 % (138,367 pairs, 118 cells): closest to Gaussian, 1.3 % beyond ±4, tails ≈ −3 / +6, σ ≈ 2.4 pts. The band that decides the end-of-life crossing |
| ![](figures_rul_hybrid/15_errors_histogram_qq_soh_at_80.png) | True SoH at 80 % (79.75-80.25 %, 75,583 pairs, 105 cells): closest to Gaussian, 0.97 % beyond ±4, tails ≈ −3 / +5, σ ≈ 2.1 + 0.00075·Δe |
| ![](figures_rul_hybrid/06_errors_by_horizon_histogram_qq.png) | Same by horizon group: tails heaviest at short horizons, never Gaussian |
| ![](figures_rul_hybrid/07_brownian_marginal_histogram_qq.png) | Brownian model, marginal claim: errors / σ_B(Δe) vs N(0, 1). 86.9 % inside ±1.645, 2.2 % beyond ±4: same heavy tails as the linear σ |
| ![](figures_rul_hybrid/08_brownian_increments_histogram_qq_acf.png) | Brownian model, path claim: increments along a forecast are not independent (autocorrelation 0.65 at lag 1, 0.22 at lag 10; Brownian: 0). The error is persistent, which is why the first-passage simulation is too pessimistic |
| ![](figures_rul_hybrid/01_sigma_vs_horizon.png) | Error spread vs horizon (Brownian vs linear fit) and mean error |
| ![](figures_rul_hybrid/02_example_forecast_and_survival.png) | One cell: forecast, 90 % band, Brownian paths, survival curves |
| ![](figures_rul_hybrid/03_metrics.png) | Error, coverage and bias of every method |
| ![](figures_rul_hybrid/04_predicted_vs_true.png) | Predicted vs true RUL |

## Run (repo root, `train.parquet` at the root)

```bash
python -m src.rul.hybrid folds --models DIR
for k in 0 1 2 3 4; do python -m src.soh_hybrid.train --exclude DIR/fold$k.txt --out DIR/model_f$k; done
python -m src.rul.hybrid predict --models DIR     # ~3 min
python -m src.rul.hybrid evaluate                  # tables in experiments/rul_hybrid/, figures in docs/figures_rul_hybrid/
```
`experiments/rul_hybrid/cv_residuals.parquet` (34 MB) is regenerated by `predict` and not committed.
