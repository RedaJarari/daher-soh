"""Scorecard computed from the (origin, target) pairs returned by protocol.evaluate.

Every metric is macro per cell, like the official score: average over the pairs of each cell,
then average over cells.
"""
import numpy as np
import pandas as pd

HORIZONS = [0, 50, 100, 200, 400, 800, 1600, np.inf]   # EFC between origin and target
N_CU_BINS = [0, 2, 5, 10, np.inf]                      # check-ups visible at the origin
EOL = 80.0                                             # SoH threshold for the RUL metric


def macro(pairs, column):
    return float(pairs.groupby("cell_id")[column].mean().mean()) if len(pairs) else float("nan")


def rul_error(pairs):
    """Error on the EFC at which SoH first falls below 80%, for origins still above it whose
    true trajectory does cross 80% within the evaluated targets.

    rul80_mae_efc / rul80_late_rate: on origins where the prediction crosses too
    (late = predicted later than reality, the dangerous direction).
    rul80_missed_rate: the prediction never crosses although reality does (also dangerous).
    """
    keys = ["cell_id", "origin"]
    above = pairs[pairs["y_origin"] > EOL]
    true_cross = above[above["y_true"] <= EOL].groupby(keys)["efc_target"].min()
    if true_cross.empty:
        return {"rul80_mae_efc": float("nan"), "rul80_late_rate": float("nan"),
                "rul80_missed_rate": float("nan"), "rul80_n_origins": 0}
    pred_cross = above[above["y_pred"] <= EOL].groupby(keys)["efc_target"].min()
    r = pd.DataFrame({"true": true_cross}).join(pred_cross.rename("pred"))
    r["err"] = r["pred"] - r["true"]
    seen = r.dropna(subset=["err"]).groupby(level="cell_id")["err"]
    return {
        "rul80_mae_efc": float(seen.apply(lambda e: e.abs().mean()).mean()) if len(seen) else float("nan"),
        "rul80_late_rate": float(seen.apply(lambda e: (e > 0).mean()).mean()) if len(seen) else float("nan"),
        "rul80_missed_rate": float(r["err"].isna().groupby(level="cell_id").mean().mean()),
        "rul80_n_origins": int(len(r)),
    }


def scorecard(pairs):
    """pairs needs: cell_id, domain, efc_origin, efc_target, n_cu, y_origin, y_true, y_pred."""
    p = pairs.copy()
    p["err"] = p["y_pred"] - p["y_true"]
    p["abs"] = p["err"].abs()
    p["asym"] = np.where(p["err"] > 0, 2.0, 1.0) * p["abs"]   # over-estimating SoH costs double
    p["over"] = (p["err"] > 0).astype(float)
    horizon = pd.cut(p["efc_target"] - p["efc_origin"], HORIZONS)
    n_cu = pd.cut(p["n_cu"], N_CU_BINS)
    return {
        "mae": macro(p, "abs"),
        "asym_mae": macro(p, "asym"),
        "bias": macro(p, "err"),
        "over_rate": macro(p, "over"),
        **rul_error(p),
        "mae_by_domain": {d: macro(g, "abs") for d, g in p.groupby("domain")},
        "mae_by_horizon": {str(b): macro(g, "abs") for b, g in p.groupby(horizon, observed=True)},
        "mae_by_n_cu": {str(b): macro(g, "abs") for b, g in p.groupby(n_cu, observed=True)},
        "n_cells": int(p["cell_id"].nunique()),
        "n_pairs": int(len(p)),
        "per_cell_mae": p.groupby("cell_id")["abs"].mean().round(6).to_dict(),
    }
