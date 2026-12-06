"""lgbm_knn, ported from soh_hybrid (lightgbm-soh-hybrid branch): SoH at the last check-up minus a loss
predicted by LightGBM (L1, 3 seeds) from the shared features and reference curves.

Changes from the branch:
- fit/save/load, so the harness rebuilds the reference library and the boosters on each
  fold's training cells only.
- No test leakage through the reference curves: when building the training pairs, a cell's
  neighbours exclude its whole condition group (its replicate near-twins), not only the cell itself.
  At test time on a new condition no twin exists, so training must not rely on one.
- No "end hint" variant: it reads where the test series ends, i.e. when the cell died.

ANCHORED = False (subclass lgbm_knn_abs) learns SoH(target) directly instead of the loss; all else equal.
CLIP = True (subclass lgbm_knn_clip) post-processes the prediction so the SoH never goes back up (F.monotone).

save() writes a self-contained submission folder: submission.py, requirements.txt, the weights and
a copy of this file, features.py, reference.py and the subclass's module if any.
Final submission, trained on all cells:
    python -m src.models.lgbm_knn          -> submissions/lgbm_knn/
"""
import json
import shutil
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

if __package__ == "src.models":
    from src import features as F, reference as R
else:  # copied into a submission folder: the modules sit next to this file
    import features as F
    import reference as R

GROUPS = F.SELECTED     # feature groups kept by the branch's selection (CORE always included)
PARAMS = dict(objective="l1", learning_rate=0.04, num_leaves=31, min_data_in_leaf=20,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
              n_estimators=300, max_bin=63, verbose=-1, n_jobs=4)
SEEDS = (0, 1, 2)
CAP = 1500              # training pairs per cell

SUBMISSION = '''"""Self-contained submission folder written by src/models/{name}.py (Model.save)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from {name} import Model  # noqa: E402


def load_model():
    return Model.load(HERE)


def predict(model, history_df, target_efc):
    return model.predict(history_df, target_efc)
'''
REQUIREMENTS = "numpy\npandas\nlightgbm==4.5.0\n"


def _cus(X, e_k, s_k):
    """CUs visible in a history (the neutral anchor before the first CU)."""
    E, S, _ = F.checkups(X)
    return (E, S) if len(E) else (np.array([e_k]), np.array([s_k]))


class Model:
    ANCHORED = True     # learn the loss since the last CU (True) or SoH(target) itself (False)
    CLIP = False        # post-process: SoH <= S_K and non-increasing in the target EFC

    def fit(self, train_df):
        from src.make_splits import condition_groups    # training only: not needed in a submission
        train_df = train_df.sort_values(["cell_id", "point_index"])
        self.cols = F.columns(GROUPS)

        # Reference library: every training cell, described by its early-life usage.
        cells, descs, curves = {}, [], []
        for cell_id, g in train_df.groupby("cell_id", sort=False):
            X = F.to_matrix(g)
            cells[cell_id] = (len(cells), X)
            f0 = F.origin_features(X[:F.EARLY])
            descs.append([f0[k] for k in R.DESC])
            curves.append((X[:, F.I["EFC"]], g["soh_pct"].to_numpy(dtype=float)))
        self.lib = R.Library.build(descs, curves)

        # Training pairs + KNN columns, never looking at the cell's own condition group.
        group = condition_groups(train_df)[1].reindex(list(cells)).to_numpy()
        pairs = F.build_pairs(train_df, cap=CAP)
        target, desc = pairs["target"].to_numpy(), pairs[R.DESC].to_numpy(dtype=float)
        anchor = pairs[["E_K", "S_K"]].to_numpy()
        knn = np.empty((len(pairs), len(R.KNN)), dtype=np.float32)
        for (cell_id, origin), rows in pairs.groupby(["cell_id", "origin"], sort=False).indices.items():
            i, X = cells[cell_id]
            E, S = _cus(X[:origin + 1], *anchor[rows[0]])
            knn[rows] = self.lib.query(desc[rows[0]], E, S, X[target[rows], F.I["EFC"]],
                                       allowed=group != group[i])

        x = pd.concat([pairs[self.cols].astype(np.float32),
                       pd.DataFrame(knn, columns=R.KNN, index=pairs.index)], axis=1)
        if self.ANCHORED:
            y = (pairs["S_K"] - pairs["y_true"]).to_numpy()          # anchored target: loss since the CU
        else:
            y = pairs["y_true"].to_numpy()                           # absolute target: SoH at the target
        w = pairs["weight"].to_numpy() * pairs["cell_id"].nunique()   # every cell weighs the same
        self.boosters = [lgb.LGBMRegressor(**PARAMS, seed=seed).fit(x, y, sample_weight=w).booster_
                         for seed in SEEDS]
        return self

    def predict(self, history_df, target_efc):
        X, t = F.to_matrix(history_df), np.asarray(target_efc, dtype=float)
        f = F.origin_features(X)
        z = np.array([f[k] for k in R.DESC], dtype=float)
        E, S = _cus(X, f["E_K"], f["S_K"])
        M = np.hstack([F.pair_features(f, t)[self.cols].to_numpy(np.float32), self.lib.query(z, E, S, t)])
        out = np.mean([b.predict(M, num_threads=1) for b in self.boosters], axis=0)
        loss = out if self.ANCHORED else f["S_K"] - out
        if self.CLIP:
            loss = F.monotone(loss, t)
        return np.clip(f["S_K"] - loss, 0.0, 105.0)

    def __deepcopy__(self, memo):
        return self     # no per-cell state: everything is recomputed from the history

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("gbdt_*.txt"):
            old.unlink()
        for k, booster in enumerate(self.boosters):
            booster.save_model(str(folder / f"gbdt_{k}.txt"))
        self.lib.save(folder / "library.npz")
        (folder / "meta.json").write_text(json.dumps({"cols": self.cols}, indent=1), encoding="utf-8")
        own = Path(sys.modules[type(self).__module__].__file__)    # this file, or a subclass's module
        for module in [F.__file__, R.__file__, __file__, own]:
            if Path(module).resolve() != (folder / Path(module).name).resolve():
                shutil.copy(module, folder / Path(module).name)
        (folder / "submission.py").write_text(SUBMISSION.format(name=own.stem), encoding="utf-8")
        (folder / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder, model = Path(folder), cls()
        model.cols = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["cols"]
        model.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob("gbdt_*.txt"))]
        model.lib = R.Library.load(folder / "library.npz")
        return model


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "submissions" / Path(__file__).stem
    Model().fit(pd.read_parquet(root / "train.parquet")).save(out)
    print(f"Trained on all cells -> {out.relative_to(root)}")
