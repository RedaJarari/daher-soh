"""Self-contained submission folder written by src/models/lgbm_knn_clip.py (Model.save)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lgbm_knn_clip import Model  # noqa: E402


def load_model():
    return Model.load(HERE)


def predict(model, history_df, target_efc):
    return model.predict(history_df, target_efc)
