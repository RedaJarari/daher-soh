import json
from pathlib import Path

import numpy as np


def load_model():
    path = Path(__file__).with_name("weights.json")
    return float(json.loads(path.read_text(encoding="utf-8"))["rate_points_per_efc"])


def predict(model, history_df, target_efc):
    origin = history_df.iloc[-1]

    if origin["has_cu"]:
        anchor_soh = float(origin["soh_last_cu"])
        anchor_efc = float(origin["EFC_last_cu"])
    else:
        anchor_soh, anchor_efc = 100.0, 0.0

    return anchor_soh - model * (np.asarray(target_efc, dtype=float) - anchor_efc)