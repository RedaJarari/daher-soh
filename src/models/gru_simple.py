"""Starter-kit baseline: small GRU over the last 32 rows + horizon.

Reuses the network from submissions/gru_simple and the training loop of the organizers'
train_gru_simple.py (removed from the repo, see commit 43ae64f), refit on the training cells of each fold.
"""
import numpy as np
import torch
from torch.nn import functional as F

from submissions.gru_simple.submission import FEATURES, GRU, HISTORY, scale_horizon, window

SEED = 20261116
EPOCHS = 3
PAIRS_PER_CELL = 128
BATCH_SIZE = 64


class Model:
    def fit(self, train_df):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        train_df = train_df.sort_values(["cell_id", "point_index"])
        values = train_df[FEATURES].astype("float32").replace([np.inf, -np.inf], np.nan)
        median = values.median().fillna(0)
        scale = values.fillna(median).std().fillna(1)
        scale = scale.where(scale > 1e-6, 1)
        self.net = GRU()
        self.net.median.copy_(torch.from_numpy(median.to_numpy(np.float32)))
        self.net.scale.copy_(torch.from_numpy(scale.to_numpy(np.float32)))

        histories, horizons, targets = [], [], []
        for _, cell in train_df.groupby("cell_id", sort=False):
            if len(cell) < 2:
                continue
            x = cell[FEATURES].to_numpy(dtype=np.float32)
            efc = cell["EFC"].to_numpy(dtype=float)
            soh = cell["soh_pct"].to_numpy(dtype=float)
            for origin in rng.integers(0, len(cell) - 1, size=PAIRS_PER_CELL):
                target = rng.integers(origin + 1, len(cell))
                distance = efc[target] - efc[origin]
                if np.isfinite(distance) and distance > 0 and np.isfinite(soh[target]):
                    histories.append(window(x, origin))
                    horizons.append(scale_horizon(distance))
                    targets.append(soh[target])
        x = torch.from_numpy(np.stack(histories))
        h = torch.tensor(horizons, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=1e-3)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(y)).split(BATCH_SIZE):
                loss = F.l1_loss(self.net.forecast(self.net.encode(x[batch]), h[batch]), y[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net.eval()
        return self

    @torch.inference_mode()
    def predict(self, history_df, target_efc):
        origin = float(history_df["EFC"].iloc[-1])
        values = history_df[FEATURES].tail(HISTORY).to_numpy(dtype=np.float32)
        history = torch.from_numpy(window(values, len(values) - 1)[None])
        horizons = torch.as_tensor(scale_horizon(np.asarray(target_efc) - origin), dtype=torch.float32)
        encoded = self.net.encode(history).expand(len(horizons), -1)
        return self.net.forecast(encoded, horizons).numpy()

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")

    @classmethod
    def load(cls, folder):
        torch.set_num_threads(1)
        model = cls()
        model.net = GRU()
        model.net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        model.net.eval()
        return model
