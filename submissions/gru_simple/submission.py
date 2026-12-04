from pathlib import Path

import numpy as np
import torch
from torch import nn

HISTORY = 32
FEATURES = [
    "EFC", "age_days", "delta_EFC", "v_mean", "i_rms", "t_mean",
    "soc_mean", "rest_fraction", "has_cu", "soh_last_cu", "EFC_last_cu",
]


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("median", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.encoder = nn.GRU(len(FEATURES), 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(33, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, history):
        filled = torch.where(torch.isfinite(history), history, self.median)
        _, hidden = self.encoder(((filled - self.median) / self.scale).clamp(-10, 10))
        return hidden[-1]

    def forecast(self, encoded, horizons):
        features = torch.cat([encoded, horizons[:, None]], dim=1)
        return 100.0 + 20.0 * self.head(features).squeeze(1)


def window(values, origin):
    rows = np.arange(origin - HISTORY + 1, origin + 1).clip(min=0)
    return values[rows]


def scale_horizon(delta):
    return np.log1p(delta) / 5.0


def load_model():
    torch.set_num_threads(1)
    model = GRU()
    state = torch.load(
        Path(__file__).with_name("weights.pt"), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def predict(model, history_df, target_efc):
    origin = float(history_df["EFC"].iloc[-1])
    values = history_df[FEATURES].tail(HISTORY).to_numpy(dtype=np.float32)
    history = torch.from_numpy(window(values, len(values) - 1)[None])
    horizons = torch.as_tensor(scale_horizon(np.asarray(target_efc) - origin), dtype=torch.float32)
    encoded = model.encode(history).expand(len(horizons), -1)
    return model.forecast(encoded, horizons).numpy()
