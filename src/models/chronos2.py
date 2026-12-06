"""chronos2: Chronos-2 (Amazon's time-series foundation model, 120M parameters) used zero-shot, as a comparison.

No training on our cells: fit() only stores the median check-up spacing in EFC (a default step).
For each origin, the SoH measured at the check-ups seen so far is resampled on a regular EFC grid (step = the
cell's median check-up spacing) and Chronos-2 forecasts the next steps; the forecast median (the MAE-optimal
point) is read at the target EFCs by linear interpolation, starting from S_K at the last check-up.

Comparison only, not a submission: the weights come from the Hugging Face cache (amazon/chronos-2), not from
the saved folder. Runs on the GPU if there is one, else on the CPU.
"""
import json
import os
from pathlib import Path

import numpy as np

if __package__ == "src.models":
    from src import features as F
else:
    import features as F

MODEL_ID = "amazon/chronos-2"
MAX_CONTEXT = 2048      # grid points of history given to the model
MAX_STEPS = 256         # forecast steps: the step is widened if the farthest target needs more


def _checkups(X):
    """CU EFCs (strictly increasing) and SoH visible in the history; neutral anchor before the first CU."""
    E, S, _ = F.checkups(X)
    if not len(E):
        return np.array([0.0]), np.array([100.0])
    E, first = np.unique(E, return_index=True)
    return E, S[first]


class Model:
    def fit(self, train_df):
        steps = []
        for _, g in train_df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
            E, _ = _checkups(F.to_matrix(g))
            if len(E) > 1:
                steps.append(np.median(np.diff(E)))
        self.step0 = float(np.median(steps))
        return self

    def predict(self, history_df, target_efc):
        import torch
        t = np.asarray(target_efc, dtype=float)
        E, S = _checkups(F.to_matrix(history_df))
        step = np.median(np.diff(E)) if len(E) > 1 else self.step0
        step = max(step, 1.0, (t.max() - E[-1]) / MAX_STEPS)
        n = min(int((E[-1] - E[0]) / step) + 1, MAX_CONTEXT)
        context = np.interp(E[-1] - step * np.arange(n)[::-1], E, S)
        horizon = max(1, int(np.ceil((t.max() - E[-1]) / step)))
        q, _ = self.pipe.predict_quantiles([torch.tensor(context, dtype=torch.float32)],
                                           prediction_length=horizon, quantile_levels=[0.5])
        curve = np.r_[S[-1], q[0][0, :, 0].float().cpu().numpy()]
        return np.clip(np.interp(t, E[-1] + step * np.arange(horizon + 1), curve), 0.0, 105.0)

    def __deepcopy__(self, memo):
        return self     # no per-cell state

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps({"step0": self.step0, "model_id": MODEL_ID}), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        os.environ.setdefault("USE_TF", "0")                 # transformers must not import TensorFlow
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import torch
        from chronos import BaseChronosPipeline
        model = cls()
        model.step0 = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))["step0"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))   # the bench runs 4 folds in parallel
        model.pipe = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map=device)
        return model
