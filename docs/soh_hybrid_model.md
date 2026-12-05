# soh_hybrid: the submitted SoH forecaster

Submission folder: [`submissions/soh_hybrid/`](../submissions/soh_hybrid/) (official format, self-contained;
submission note in French: [`NOTE_SOUMISSION.md`](../submissions/soh_hybrid/NOTE_SOUMISSION.md)).

## Method

**Forecast = SoH at the last check-up − predicted loss.** At the forecast origin the last check-up
(EFC, SoH) is known exactly; LightGBM predicts the SoH lost between that check-up and each target EFC.
Before the first check-up the anchor is (EFC 0, SoH 100 %). Because the anchor is exact, an error on SoH
equals an error on the predicted loss.

**63 causal features**, computed only from the history up to the origin:

| Group | Content |
|---|---|
| Check-up history | number of check-ups, first SoH, total loss, spacing, EFC since the last check-up |
| Fade slopes | slope over the last 1 / 2 / 4 intervals and overall, acceleration |
| Linear extrapolation | loss if the fade continued at each slope |
| Recent usage | medians over the last 24 rows: duration, current, voltage, temperature, SoC, rest |
| Ageing drift | recent duration / current / voltage spread relative to early life and to the last check-up |
| Stress per cycle | high-SoC, hot, cold and high-C-rate hours per EFC, days per EFC |
| Physics indicators | linear check-up forecast, SEI (high SoC × hot) and plating (cold × high C-rate) stress, thermal sensitivity, coulombic efficiency |
| Horizon | EFC from the last check-up and from the origin to the target, target EFC |
| Reference curves (k-NN) | loss over the same EFC span of the 5 training cells with the most similar early-life usage; a cell is never its own neighbour |

**Training** (`src/soh_hybrid/train.py`): origin/target pairs drawn like the official evaluator (stride 8),
at most 1,500 per cell, the same total weight per cell (as the macro MAE), L1 objective (conditional median),
300 trees, learning rate 0.04, 31 leaves, at least 20 samples per leaf; 3 seeds, predictions averaged.

## Validation

5-fold cross-validation **by cell** (whole cells held out), folds stratified by domain.

| Model | Macro MAE (SoH pts) |
|---|---|
| Provided `mean_rate` baseline | 26.49 |
| Hold the last check-up | 11.07 |
| Provided GRU, retrained per fold | 4.70 |
| **soh_hybrid** (after tuning, feature-group selection and a 3 × 4 grid search) | **2.64** |

- Official evaluator (`evaluate_submissions.py`, fresh Python 3.14 environment) on 27 cells held out of
  training: **2.467**, about 25 s of prediction.
- Leave one domain out (training on 2 domains, testing the 3rd): 4.8 to 6.7 — expect a higher error on a
  corpus absent from training.
- Error is concentrated in a few cells with a sudden "knee"; the probability of such falls is quantified in
  [`evt_fade_rate.pdf`](evt_fade_rate.pdf).

## Reproduce

```bash
# train.parquet at the repo root
python -m src.soh_hybrid.train      # -> models/soh_hybrid (not committed), about 1 min
python -m src.soh_hybrid.package    # -> submissions/soh_hybrid
```
Retraining and packaging reproduce the committed submission folder byte for byte.

Check a folder with the official script (validation set = a `test.parquet` of held-out cells + `schema.json`):
```bash
python evaluate_submissions.py --data-dir DIR --submissions submissions
```
