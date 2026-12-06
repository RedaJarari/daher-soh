"""lgbm_knn_abs: lgbm_knn with an absolute target (the "absolute vs delta" experiment).

LightGBM learns SoH(target) directly instead of the loss since the last check-up, and its output is
the prediction (clipped to [0, 105]). Everything else is lgbm_knn's: same features (S_K stays an
input), same KNN columns, parameters, seeds, cap and weights.

save() (inherited) also copies this file and makes submission.py import it. Final submission:
    python -m src.models.lgbm_knn_abs      -> submissions/lgbm_knn_abs/
"""
from pathlib import Path

import pandas as pd

if __package__ == "src.models":
    from src.models import lgbm_knn
else:  # copied into a submission folder: lgbm_knn.py sits next to this file
    import lgbm_knn


class Model(lgbm_knn.Model):
    ANCHORED = False


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "submissions" / Path(__file__).stem
    Model().fit(pd.read_parquet(root / "train.parquet")).save(out)
    print(f"Trained on all cells -> {out.relative_to(root)}")
