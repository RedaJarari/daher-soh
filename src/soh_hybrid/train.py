"""Train the submitted soh_hybrid model. From the repo root (train.parquet at the root):
    python -m src.soh_hybrid.train                                 -> models/soh_hybrid
    python -m src.soh_hybrid.train --exclude cells.txt --out DIR   (validation: hold cells out)
Then `python -m src.soh_hybrid.package` copies the result into submissions/soh_hybrid.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features as F
from . import reference as R

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

PARAMS = dict(objective="l1", learning_rate=0.04, num_leaves=31, min_data_in_leaf=20,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
              n_estimators=300, max_bin=63, verbose=-1, n_jobs=4)
SEEDS, CAP, STRIDE = (0, 1, 2), 1500, 8
# Feature group removed by the backward feature-group selection:
# whole-life usage medians, nominal capacity, C-rate, temperature span.
DROPPED = ("cap", "crate", "t_span")


def keep(name):
    return not name.startswith(("e_", "m_")) and name not in DROPPED


def read_train():
    try:
        return pd.read_parquet(ROOT / "train.parquet")
    except OSError:  # some pyarrow versions cannot read this file; polars can
        import polars
        return polars.read_parquet(ROOT / "train.parquet").to_pandas()


def build(train):
    """Origin/target pairs drawn like the official evaluator (stride 8), per cell."""
    cells, names = [], None
    for _, x in train.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        X, soh = F.to_matrix(x), x["soh_pct"].to_numpy(float)
        efc, n, origins = X[:, 0], len(x), []
        for o in range(0, n, STRIDE):
            t = np.arange(o + STRIDE, n, STRIDE)
            t = t[efc[t] > efc[o]]
            if t.size:
                f, (anchor, _) = F.origin_features(X[:o + 1])
                names = names or [k for k in f if keep(k)]
                E, S, _ = F.checkups(X[:o + 1])
                origins.append((f, np.array([f[k] for k in R.DESC]), E, S, efc[t], anchor - soh[t]))
        z = F.origin_features(X[:200])[0]
        cells.append(dict(z=np.array([z[k] for k in R.DESC]), efc=efc, soh=soh, origins=origins))
    return cells, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=MODELS / "soh_hybrid")
    parser.add_argument("--exclude", type=Path, help="file of cell_id to hold out (validation)")
    args = parser.parse_args()
    train = read_train()
    if args.exclude:
        train = train[~train["cell_id"].isin(args.exclude.read_text().split())]
    cells, names = build(train)
    lib = R.Library.build([c["z"] for c in cells], [(c["efc"], c["soh"]) for c in cells])
    rng, Xs, ys, ws = np.random.default_rng(0), [], [], []
    for i, c in enumerate(cells):
        allowed = np.ones(len(cells), bool)
        allowed[i] = False  # a cell is never its own neighbour (as at inference)
        rows, y = [], []
        for f, z, E, S, t, loss in c["origins"]:
            rows.append(np.hstack([F.pair_matrix(f, names, t), lib.query(z, E, S, t, allowed)]))
            y.append(loss)
        if not rows:
            continue
        rows, y = np.vstack(rows), np.concatenate(y)
        keep = np.arange(len(y)) if len(y) <= CAP else rng.choice(len(y), CAP, replace=False)
        Xs.append(rows[keep].astype(np.float32))
        ys.append(y[keep])
        ws.append(np.full(len(keep), len(cells) / len(keep)))  # same total weight per cell (macro MAE)
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("gbdt_*.txt"):
        old.unlink()
    for seed in SEEDS:
        model = lgb.LGBMRegressor(**PARAMS, seed=seed).fit(X, y, sample_weight=w)
        model.booster_.save_model(str(args.out / f"gbdt_{seed}.txt"))
    np.savez_compressed(args.out / "library.npz", **lib.arrays())
    meta = dict(names=names, end_hint=False, n_cells=len(cells), n_pairs=len(y))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(cells)} cells, {len(y)} pairs, {X.shape[1]} features -> {args.out}")


if __name__ == "__main__":
    main()
