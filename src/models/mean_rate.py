"""Starter-kit baseline: SoH at the last check-up minus a mean fade rate x EFC since that check-up.

Same logic as submissions/mean_rate, but the rate is refit on the training cells of each fold.
"""
import json

import numpy as np


class Model:
    def fit(self, train_df):
        rates = []
        for _, cell in train_df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
            dx = np.diff(cell["EFC"].to_numpy(dtype=float))
            dy = np.diff(cell["soh_pct"].to_numpy(dtype=float))
            valid = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
            if valid.any():
                rates.append(float(np.mean(-dy[valid] / dx[valid])))
        self.rate = float(np.mean(rates))
        return self

    def predict(self, history_df, target_efc):
        origin = history_df.iloc[-1]
        if origin["has_cu"]:
            anchor_soh, anchor_efc = float(origin["soh_last_cu"]), float(origin["EFC_last_cu"])
        else:
            anchor_soh, anchor_efc = 100.0, 0.0
        return anchor_soh - self.rate * (np.asarray(target_efc, dtype=float) - anchor_efc)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "weights.json").write_text(json.dumps({"rate": self.rate}), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        model = cls()
        model.rate = json.loads((folder / "weights.json").read_text(encoding="utf-8"))["rate"]
        return model
