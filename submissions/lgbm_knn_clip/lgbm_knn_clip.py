"""lgbm_knn_clip: lgbm_knn + the clip post-processing (the "physical plausibility" experiment).

Same boosters as lgbm_knn; only predict() changes: the predicted loss since the last check-up is
clipped at 0 and made non-decreasing in the target EFC (F.monotone, the same as gru_clip), so the
predicted SoH never exceeds S_K and never goes back up.

save() (inherited) also copies this file and makes submission.py import it. Final submission:
    python -m src.models.lgbm_knn_clip      -> submissions/lgbm_knn_clip/
"""
from pathlib import Path

import pandas as pd

if __package__ == "src.models":
    from src.models import lgbm_knn
else:  # copied into a submission folder: lgbm_knn.py sits next to this file
    import lgbm_knn


class Model(lgbm_knn.Model):
    CLIP = True


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "submissions" / Path(__file__).stem
    Model().fit(pd.read_parquet(root / "train.parquet")).save(out)
    print(f"Trained on all cells -> {out.relative_to(root)}")
