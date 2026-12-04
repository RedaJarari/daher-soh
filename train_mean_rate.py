from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    train = pd.read_parquet(
        ROOT / "train.parquet", columns=["cell_id", "point_index", "EFC", "soh_pct"]
    ).sort_values(["cell_id", "point_index"])
    rates = []
    for _, cell in train.groupby("cell_id", sort=False):
        dx = np.diff(cell["EFC"].to_numpy(dtype=float))
        dy = np.diff(cell["soh_pct"].to_numpy(dtype=float))
        valid = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
        if valid.any():
            rates.append(float(np.mean(-dy[valid] / dx[valid])))
    if not rates or not np.isfinite(rate := float(np.mean(rates))) or rate <= 0:
        raise ValueError("Taux moyen de dégradation invalide.")
    path = ROOT / "submissions/mean_rate/weights.json"
    path.write_text(json.dumps({"rate_points_per_efc": rate}) + "\n", encoding="utf-8")
    print(f"{rate:.6f} points de SoH/EFC → {path}")


if __name__ == "__main__":
    main()
