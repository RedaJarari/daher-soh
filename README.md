# daher-soh

Forecasting the future State of Health (SoH) of lithium-ion cells at several horizons.
Daher Data Challenge, 4–6 Dec 2026.

## Setup

1. Clone the repo and copy the organizers' `train.parquet` to the repo root (it is not committed).
2. Install the dependencies (Python ≥ 3.11 is needed for `evaluate_submissions.py`):
   ```bash
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Layout

| Path | Content |
|---|---|
| `evaluate_*.py`, `schema.json`, `submissions/{mean_rate,gru_simple}/`, `DOCUMENTATION_ETUDIANTS_v2.md` | Starter kit, **never modified** (its `train_*.py` scripts were removed: same logic in `src/models/`) |
| `submissions/<model>/` | Our submission folders, written by the model's `save()` |
| `src/` | All our code: features, evaluation, models, scripts |
| `docs/` | Challenge documents and our notes |
| `splits.json` | Frozen validation splits + `train.parquet` fingerprint |

## Validation

| Paradigm | Role |
|---|---|
| `cv` | 5 folds grouped by test condition (or by cell): **ranks** models |
| `lodo` | Leave one domain out: can **veto** a model that fails on a new cell type |
| `sealed` | ~15% of cells, official script, opened **only before each submission** |

`splits.json` is frozen: everyone uses the same splits. It was generated once by `python src/make_splits.py`
(deterministic, seed 2026) and stores the `train.parquet` fingerprint.
Cells are grouped by **operating condition**: replicate cells run under the same condition are near-twins
(~0.6 SoH pts apart vs ~6.9 for random cells), so a whole group always stays on the same side of a split.
131 cells → 71 condition groups; sealed = 21 cells (12 groups).

## Evaluating a model

A model is `src/models/<name>.py` exposing `class Model` with 4 methods:
`fit(train_df) -> self`, `predict(history_df, target_efc) -> array of SoH %`, `save(folder)`, `load(folder)` (classmethod).
Models never read the data or the splits themselves: the bench does. It scores the model after
`save` -> `load` (like the official worker), so `load` must restore everything `predict` needs.
To be submittable, `save(folder)` must write a self-contained folder (see `src/models/lgbm_knn.py`).

```bash
python -m src.bench run <name>          # cv + lodo -> results/<name>__<date>__<commit>.json (--jobs N, default 4)
python -m src.bench leaderboard         # latest clean run of each model, ranked by cv MAE
python -m src.bench compare <a> <b>     # bootstrap over condition groups: is a really better than b?
python -m src.bench sealed <name>       # official script on sealed cells, only before a submission
python -m src.bench selftest            # checks our protocol == official script
```

Several models in a row, with a progress bar (runs `bench run` for each, same results):

```bash
python -m src.run_all <name>...           # --jobs N, default 4
```

Figures and tables for the oral (physics by temperature, aircraft metrics, bench vs aircraft), from the results
already computed: `python -m src.oral_figures` -> `docs/figures/`.

- Runs on uncommitted code are marked **dirty** and hidden from the leaderboard: commit, then run.
  **Don't edit code while a bench is running.**
- Results are only compared if they were scored with the same `splits.json`, `schema.json`, official script,
  `src/protocol.py`, `src/metrics.py` and `src/bench.py`: changing any of them means rerunning the models.
- Clean = `src/`, `splits.json`, `submissions/`, `schema.json` fully committed (new untracked files count as dirty).
- `sealed` refuses unless the model has a clean run on the current commit, its lodo MAE averaged over the
  3 domains is at most 5% worse than the cv champion's, and sealed has been opened fewer than 2 times.
  Each opening is logged in `results/sealed_log.json` before the score exists.
- Commit your result JSON with your model. Out-of-fold predictions (`results/oof/*.parquet`) stay local.

## Submission

The organizers evaluate a **self-contained folder**: `submission.py` and `requirements.txt` at its root, plus
every file the model uses (`DOCUMENTATION_ETUDIANTS_v2.md`, line 80). Ours are `submissions/<model>/`, written by
the model's `save()`; for the final one, train on all cells:

```bash
python -m src.models.lgbm_knn_clip   # -> submissions/lgbm_knn_clip/ (code copy, weights, submission.py, requirements.txt)
```

The root `requirements.txt` is our development environment. Each submission folder has its own, inference only:
keep it lean and pinned, wheels must exist for Python 3.14.
At each slot, tag the commit (`sub-sat-20h`, `sub-sun-09h`, `final`) and put the tag in the email.
