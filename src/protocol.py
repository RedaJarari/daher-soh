"""In-process copy of the official protocol (evaluate_future_soh.py).

Same (origin, target) pairs, same incremental history fed row by row, same deepcopy of the
model per cell. `python -m src.bench selftest` checks that the MAE matches the official script.
"""
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES = json.loads((ROOT / "schema.json").read_text(encoding="utf-8-sig"))["features"]
STRIDE = 8  # official default for both origins and targets


def count_cus(group):
    """Number of distinct check-ups visible at each row (rebuilt from soh_last_cu / EFC_last_cu)."""
    e = group["EFC_last_cu"].to_numpy(dtype=float)
    s = group["soh_last_cu"].to_numpy(dtype=float)
    valid = np.isfinite(e) & np.isfinite(s)
    new = valid & ~((e == np.roll(e, 1)) & (s == np.roll(s, 1)))
    new[0] = valid[0]
    return np.cumsum(new)


def evaluate(model, cells_df, stride=STRIDE):
    """Run the official protocol on every cell of cells_df. Returns (pairs DataFrame, predict seconds)."""
    out = {k: [] for k in ["cell_id", "origin", "target", "efc_origin", "efc_target",
                           "n_cu", "y_origin", "y_true", "y_pred"]}
    elapsed = 0.0
    for cell_id, group in cells_df.groupby("cell_id", sort=False):
        group = group.sort_values("point_index")
        efc = group["EFC"].to_numpy(dtype=float)
        truth = group["soh_pct"].to_numpy(dtype=float)
        n_cu = count_cus(group)
        # Same JSON round trip as the official evaluator, so models see identical dtypes and values.
        rows = json.loads(group[FEATURES].to_json(orient="values", double_precision=15))
        cell_model = deepcopy(model)
        history, sent = None, 0
        for origin in range(0, len(group), stride):
            targets = np.arange(origin + stride, len(group), stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            new_rows = pd.DataFrame(rows[sent:origin + 1], columns=FEATURES)
            history = new_rows if history is None else pd.concat([history, new_rows], ignore_index=True)
            sent = origin + 1
            target_efc = np.asarray(efc[targets].tolist(), dtype=float)
            start = perf_counter()
            pred = np.asarray(cell_model.predict(history.copy(), target_efc), dtype=float)
            elapsed += perf_counter() - start
            if pred.shape != targets.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid prediction for {cell_id} at origin {origin}.")
            k = len(targets)
            out["cell_id"] += [cell_id] * k
            out["origin"] += [origin] * k
            out["target"] += targets.tolist()
            out["efc_origin"] += [efc[origin]] * k
            out["efc_target"] += efc[targets].tolist()
            out["n_cu"] += [int(n_cu[origin])] * k
            out["y_origin"] += [truth[origin]] * k
            out["y_true"] += truth[targets].tolist()
            out["y_pred"] += pred.tolist()
    return pd.DataFrame(out), elapsed
