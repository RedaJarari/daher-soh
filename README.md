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
| `evaluate_*.py`, `train_*.py`, `schema.json`, `submissions/`, `DOCUMENTATION_ETUDIANTS_v2.md` | Starter kit, **never modified** |
| `src/` | All our code: features, evaluation, models, scripts |
| `docs/` | Challenge documents and our notes |
| `splits.json` | Frozen validation splits + `train.parquet` fingerprint |

## Validation

| Paradigm | Role |
|---|---|
| `cv` | 5 folds grouped by test condition (or by cell): **ranks** models |
| `lodo` | Leave one domain out: can **veto** a model that fails on a new cell type |
| `sealed` | ~15% of cells, official script, opened **only before each submission** |

`splits.json` is frozen: everyone uses the same splits.

## Submission

The repo root is the submission: `submission.py` (imports our code from `src/`) + `requirements.txt`,
the only dependency file. Keep it lean: wheels must exist for Python 3.14.
At each slot, tag the commit (`sub-sat-20h`, `sub-sun-09h`, `final`) and put the tag in the email.

## Official submission folder

`submissions/soh_hybrid/` is the self-contained submission (official format: `submission.py`,
`requirements.txt`, weights, modules, `NOTE_SOUMISSION.md`). Rebuild it with
`python -m src.soh_hybrid.train && python -m src.soh_hybrid.package`. Tested end to end with
`evaluate_submissions.py` under Python 3.14: 2.467 MAE on 27 held-out cells.

## Model: soh_hybrid (LightGBM + reference curves)

Root `submission.py` serves `models/soh_hybrid` (set `VARIANT` to switch). CV macro MAE
**2.64** (GRU baseline 4.70). Method, results, rare-event analysis (extreme value theory)
and how to retrain: [`docs/soh_hybrid.md`](docs/soh_hybrid.md). Experiment logs:
[`experiments/soh_hybrid/`](experiments/soh_hybrid/).

```bash
python -m src.soh_hybrid.train   # retrain (needs train.parquet at the root)
## RUL estimator (Wiener process)

Remaining useful life to SoH 80 % with a Wiener degradation process (inverse Gaussian first
passage time): the team's script plus three improved estimators, evaluated on 378 landmark
predictions. Results and figures: [`docs/rul_estimator.md`](docs/rul_estimator.md); mathematics:
[`docs/rul_estimator.pdf`](docs/rul_estimator.pdf).

```bash
python -m src.rul.run_rul
```

## RUL with confidence (LightGBM + Brownian uncertainty)

The SoH forecast becomes a remaining-useful-life estimator with a survival curve and confidence
bounds: median error 43 EFC (best Wiener model: 151), 90 % intervals covering 95 %.
Summary: [`docs/rul_hybrid.md`](docs/rul_hybrid.md); mathematics: [`docs/rul_hybrid.pdf`](docs/rul_hybrid.pdf).
