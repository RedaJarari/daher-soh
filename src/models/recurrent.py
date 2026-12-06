"""Recurrent family: one shared core (sequence encoder + MLP head) and thin variants.

The variants are a controlled comparison: they only change three class attributes, everything else
(seed, epochs, inputs, sizes) is shared.

    ENCODER  "gru" | "xlstm"           sequence encoder ("xlstm": XLSTMEncoder of xlstm_blocks.py)
    TARGET   "delta" | "abs"           "delta": the head predicts the loss since the last check-up (CU),
                                       SoH = S_K - loss. "abs": it predicts the SoH itself (MONO "none" only)
    MONO     "none" | "clip" | "pinn" | "mono"   how the loss is kept non-decreasing in the horizon:
             none  nothing
             clip  same training; at prediction loss >= 0, then running max over targets sorted by EFC
             pinn  physics-informed penalty on d loss / dh < 0 over random horizons, and on loss(h=0) != 0
             mono  monotone by construction: loss(h) = sum_k softplus(a_k) * phi_k(h), phi_k increasing, phi_k(0) = 0

    gru_abs (gru, abs, none)   gru_delta (gru, delta, none)   gru_clip (gru, delta, clip)
    gru_pinn (gru, delta, pinn)   gru_mono (gru, delta, mono)   xlstm_delta (xlstm, delta, none)

Inputs of one prediction (origin = last row of the history, K = last CU visible):
- sequence: the last WINDOW rows, left-padded with zeros + a mask (True = real row). The per-row
  channels do not depend on the cell type: currents as C-rates (divided by the capacity estimated by
  features.origin_features), temperatures, SoC, voltages, durations, delta_EFC, Arrhenius factor of t_mean.
- origin vector: the origin-level features of features.py (SELECTED groups + cell_type, no pair column).
- horizon h = target EFC - E_K (EFC since the last CU, >= 0), expanded into a few inputs inside torch so
  that autograd can differentiate with respect to h.
Rows and origin vector are standardised with training statistics; NaN/inf -> 0, then clipped to +-CLAMP.

Training: features.build_pairs gives the (origin, target) pairs, drawn like the official evaluator. A
batch is BATCH origins: each window is encoded once, then the head runs on all its targets. L1 loss in
SoH points weighted so every cell weighs the same (like the official macro MAE), AdamW + cosine decay,
gradient clipping, a fixed number of epochs (no early stopping), seeded (bit-identical on CPU).

save() writes a self-contained folder (weights.pt, meta.json, copies of features.py, this file, the
variant's file, xlstm_blocks.py if used, submission.py, requirements.txt). Final submission of a variant,
trained on all cells:  python -m src.models.gru_pinn   -> submissions/gru_pinn/
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__ == "src.models":
    from src import features as F
else:  # copied into a submission folder: the modules sit next to this file
    import features as F

CURRENTS = ["i_rms", "i_mean", "i_std"]     # divided by the capacity -> C-rates
ROW = ["t_mean", "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction",
       "v_mean", "v_std", "duration_hours", "delta_EFC"]
CHANNELS = [c + "_crate" for c in CURRENTS] + ROW + ["arrhenius_t_mean"]
ORIGIN_COLS = [c for c in F.columns(F.SELECTED + ["cell_type"]) if c not in F.PAIR]
CONFIG = ["ENCODER", "TARGET", "MONO", "WINDOW", "HIDDEN", "WIDTH", "DROPOUT", "EPOCHS", "BATCH", "LR",
          "WEIGHT_DECAY", "GRAD_CLIP", "CAP", "SEED", "CLAMP", "H_MAX", "PINN_SAMPLES", "LAMBDA_MONO",
          "LAMBDA_ZERO"]

SUBMISSION = '''"""Self-contained submission folder written by src/models/{name}.py (Model.save)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from {name} import Model  # noqa: E402


def load_model():
    return Model.load(HERE)


def predict(model, history_df, target_efc):
    return model.predict(history_df, target_efc)
'''
REQUIREMENTS = "numpy\npandas\ntorch\n"


# ---------------------------------------------------------------- inputs
def raw_channels(X):
    """to_matrix rows -> (n, len(CHANNELS)) float32. Currents are still in A: the model divides them
    by the capacity of the origin (the capacity is estimated from the whole history)."""
    cols = [X[:, F.I[c]] for c in CURRENTS + ROW] + [F._arrhenius(X[:, F.I["t_mean"]])]
    return np.column_stack(cols).astype(np.float32)


def horizon_inputs(h):
    """h (EFC since the last CU, >= 0) -> (n, 3) inputs of the head, differentiable in h."""
    x = h / 1000.0
    return torch.stack([x, torch.sqrt(x + 1e-4), torch.log1p(h / 100.0)], -1)


def basis(h):
    """Increasing functions of h with phi(0) = 0 (the "mono" head's dictionary).
    h/s and sqrt(h/s) at several scales s are the same function up to a factor, so they get one
    scale each; saturating terms at 3 scales (early fade), a square for accelerating knees."""
    x = h / 1000.0
    return torch.stack([x, torch.sqrt(x + 1e-4) - 1e-2, 1 - torch.exp(-h / 100.0),
                        1 - torch.exp(-h / 500.0), 1 - torch.exp(-h / 2000.0), x * x], -1)


N_BASIS = 6


def _stats(a):
    """Mean and std of each column over its finite values (std 1 when degenerate)."""
    a = np.where(np.isfinite(a), a, np.nan).astype(float)
    ok = np.isfinite(a).any(0)
    mean = np.zeros(a.shape[1])
    std = np.ones(a.shape[1])
    mean[ok], std[ok] = np.nanmean(a[:, ok], 0), np.nanstd(a[:, ok], 0)
    return mean.tolist(), np.where(std > 1e-6, std, 1.0).tolist()


# ---------------------------------------------------------------- network
class GRUEncoder(nn.Module):
    """GRU over the window -> state after the last step (always a real row: padding is on the left).
    The mask is fed as an extra channel, so the GRU can tell padding from real rows."""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.gru = nn.GRU(n_in + 1, hidden, batch_first=True)

    def forward(self, x, mask):     # x [B, T, n_in], mask [B, T] bool -> [B, hidden]
        out, _ = self.gru(torch.cat([x, mask[..., None].to(x.dtype)], -1))
        return out[:, -1]


def make_encoder(kind, n_in, hidden):
    if kind == "gru":
        return GRUEncoder(n_in, hidden)
    if kind == "xlstm":
        if __package__ == "src.models":
            from src.models.xlstm_blocks import XLSTMEncoder
        else:
            from xlstm_blocks import XLSTMEncoder
        return XLSTMEncoder(n_in, hidden)
    raise ValueError(f"unknown encoder {kind!r}")


def _mlp(n_in, width, n_out, dropout):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Dropout(dropout),
                         nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, n_out))


def _standardise(x, mean, std, clamp):
    return torch.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).clamp(-clamp, clamp)


class Net(nn.Module):
    """context(): window + origin vector -> context vector (one per origin).
    forward(): context + horizon -> loss since the CU in SoH points (TARGET "delta") or SoH (TARGET "abs")."""

    def __init__(self, cfg, stats):
        super().__init__()
        self.cfg = cfg
        for k in ["row_mean", "row_std", "origin_mean", "origin_std"]:     # from meta.json, not weights.pt
            self.register_buffer(k, torch.tensor(stats[k], dtype=torch.float32), persistent=False)
        self.y_mean, self.y_scale = stats["y_mean"], stats["y_scale"]
        self.encoder = make_encoder(cfg["ENCODER"], len(CHANNELS), cfg["HIDDEN"])
        n_ctx = cfg["HIDDEN"] + len(ORIGIN_COLS)
        if cfg["MONO"] == "mono":
            self.head = _mlp(n_ctx, cfg["WIDTH"], N_BASIS, cfg["DROPOUT"])
            nn.init.constant_(self.head[-1].bias, -3.0)     # softplus(-3) = 0.05: starts near a flat curve
        else:
            self.head = _mlp(n_ctx + 3, cfg["WIDTH"], 1, cfg["DROPOUT"])

    def context(self, rows, mask, cap, origin):
        """rows [B, T, C] raw channels, mask [B, T], cap [B] (Ah), origin [B, n] raw -> [B, n_ctx]."""
        x = torch.cat([rows[..., :len(CURRENTS)] / cap[:, None, None], rows[..., len(CURRENTS):]], -1)
        x = _standardise(x, self.row_mean, self.row_std, self.cfg["CLAMP"]) * mask[..., None]
        o = _standardise(origin, self.origin_mean, self.origin_std, self.cfg["CLAMP"])
        return torch.cat([self.encoder(x, mask), o], -1)

    def forward(self, ctx, h):      # ctx [n, n_ctx] or [1, n_ctx] (shared by every horizon), h [n] -> [n]
        if self.cfg["MONO"] == "mono":
            # Coefficients once per context; the sum in float64 then rounded: rounding is monotone, so the
            # output is exactly non-decreasing in h (float32 sums can wobble by ~1e-5 pts).
            a = nn.functional.softplus(self.head(ctx)).double()
            return (self.y_scale * (a * basis(h.double())).sum(-1)).to(h.dtype)
        x = torch.cat([ctx.expand(len(h), -1), horizon_inputs(h)], -1)
        return self.y_mean + self.y_scale * self.head(x).squeeze(-1)


# ---------------------------------------------------------------- model
class Model:
    ENCODER = "gru"
    TARGET = "delta"
    MONO = "none"

    WINDOW = 64         # rows fed to the encoder (~1 EFC per row): the recent usage, the rest is in the origin vector
    HIDDEN = 64         # encoder state size
    WIDTH = 128         # head MLP width (2 hidden layers, SiLU: smooth, so d loss / dh is meaningful for "pinn")
    DROPOUT = 0.1       # in the head: ~90 training cells, ~12,000 strongly correlated origins
    EPOCHS = 30         # fixed, no early stopping; a fold (~90 cells) fits in ~2 min on 3 idle CPU threads
    BATCH = 64          # origins per step; each brings all its training targets (~14 on average)
    LR = 2e-3           # AdamW, cosine decay to 0 over all steps
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    CAP = 1500          # training pairs per cell (build_pairs)
    SEED = 2026
    CLAMP = 10.0        # standardised inputs are clipped to +-CLAMP (a new domain cannot blow up the head)
    # "pinn" only. Slopes are measured in SoH points per 100 EFC (the unit of the r1 features).
    # LAMBDA_MONO: at initialisation the slopes are tiny and random (penalty ~1e-4), 1e4 makes the term ~15%
    # of the initial L1 (~6 pts); the delta head becomes monotone on the training origins within the first
    # epoch, after which the term is ~0 and only acts where a violation appears (a violation of
    # -0.1 pt/100 EFC everywhere would cost 100: effectively a hard constraint).
    # LAMBDA_ZERO: loss(h=0) starts near 0, then the unpenalised head settles at an offset of 2-3 pts at the
    # CU; 0.1 makes the term ~10-15% of the L1 over the first epoch, decreasing as the offset is removed.
    H_MAX = 3000.0      # horizons sampled uniformly in [0, H_MAX] EFC, beyond the last labelled EFC too
    PINN_SAMPLES = 4    # random horizons per origin and step (8 costs 1.6x the epoch time)
    LAMBDA_MONO = 1e4
    LAMBDA_ZERO = 0.1

    # ------------------------------------------------------------ fit
    def fit(self, train_df):
        cfg = self.cfg = {k: getattr(self, k) for k in CONFIG}
        assert cfg["TARGET"] == "delta" or cfg["MONO"] == "none", "TARGET 'abs' only with MONO 'none'"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        threads = torch.get_num_threads()
        if device.type == "cpu":
            torch.set_num_threads(3)    # the bench fits 4 folds in parallel on 12 cores
        try:
            torch.manual_seed(cfg["SEED"])
            data = self._prepare(train_df)
            self.net = Net(cfg, self.stats).to(device)
            # Without this, denormal floats appear after ~5 epochs and the CPU epochs get ~1.8x slower.
            torch.set_flush_denormal(device.type == "cpu")
            self.log = self._train({k: torch.as_tensor(v, device=device) for k, v in data.items()})
        finally:
            torch.set_num_threads(threads)
            torch.set_flush_denormal(False)
        self.net = self.net.cpu().eval()
        return self

    def _prepare(self, train_df):
        """Per-row channels of every training cell (one matrix) + the pairs, grouped by origin."""
        cfg = self.cfg
        train_df = train_df.sort_values(["cell_id", "point_index"])
        raw, cap_rows, offset = [], [], {}
        for cell_id, g in train_df.groupby("cell_id", sort=False):
            X = F.to_matrix(g)
            offset[cell_id] = sum(len(r) for r in raw)
            raw.append(raw_channels(X))
            cap_rows.append(np.full(len(X), F.origin_features(X)["cap"]))
        raw = np.vstack(raw)
        crate = raw.copy()      # statistics of the channels with each cell's own capacity
        crate[:, :len(CURRENTS)] /= np.concatenate(cap_rows)[:, None]
        row_mean, row_std = _stats(crate)

        pairs = F.build_pairs(train_df, cap=cfg["CAP"])
        cell, origin = pairs["cell_id"].to_numpy(), pairs["origin"].to_numpy()
        first = np.flatnonzero(np.r_[True, (cell[1:] != cell[:-1]) | (origin[1:] != origin[:-1])])
        o = pairs.iloc[first]                     # one row per origin (its targets are contiguous)
        start = o["cell_id"].map(offset).to_numpy()
        origin_x = o[ORIGIN_COLS].to_numpy(np.float32)
        origin_mean, origin_std = _stats(origin_x)
        y = pairs["y_true"].to_numpy()
        if cfg["TARGET"] == "delta":    # head output = loss since the CU, scaled by its spread
            y_mean, y_scale = 0.0, float(np.std(pairs["S_K"].to_numpy() - y))
        else:                           # head output = SoH, standardised
            y_mean, y_scale = float(np.mean(y)), float(np.std(y))
        self.stats = dict(row_mean=row_mean, row_std=row_std, origin_mean=origin_mean, origin_std=origin_std,
                          y_mean=y_mean, y_scale=y_scale)
        return dict(
            raw=raw, start=start, row=start + o["origin"].to_numpy(), origin=origin_x,
            cap=o["cap"].to_numpy(np.float32), s_k=o["S_K"].to_numpy(np.float32),
            first=first, count=np.diff(np.r_[first, len(pairs)]),
            h=np.maximum(pairs["h"].to_numpy(np.float32), 0.0), y=y.astype(np.float32),
            w=pairs["weight"].to_numpy(np.float32))

    def _windows(self, d, b):
        """Windows of origins b: the WINDOW rows ending at each origin, left-padded with zeros."""
        idx = d["row"][b, None] - self.cfg["WINDOW"] + 1 + torch.arange(self.cfg["WINDOW"], device=b.device)
        mask = idx >= d["start"][b, None]
        rows = torch.where(mask[..., None], d["raw"][idx.clamp(min=0)], 0.0)
        return rows, mask

    def _train(self, d):
        cfg, net = self.cfg, self.net
        n = len(d["first"])
        steps = cfg["EPOCHS"] * -(-n // cfg["BATCH"])
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        gen = torch.Generator().manual_seed(cfg["SEED"])
        dev = d["raw"].device
        log = []
        net.train()
        for _ in range(cfg["EPOCHS"]):
            tot = np.zeros(3)
            for b in torch.randperm(n, generator=gen).split(cfg["BATCH"]):
                b = b.to(dev)
                ctx = net.context(*self._windows(d, b), d["cap"][b], d["origin"][b])
                # every target of these origins: pair ids first[b] + 0..count[b]-1
                c = d["count"][b]
                owner = torch.repeat_interleave(torch.arange(len(b), device=dev), c)
                pid = d["first"][b][owner] + torch.arange(len(owner), device=dev) \
                    - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
                out = net(ctx[owner], d["h"][pid])
                pred = d["s_k"][b][owner] - out if cfg["TARGET"] == "delta" else out
                w = d["w"][pid]
                l1 = (w * (pred - d["y"][pid]).abs()).sum() / w.sum()
                loss, pen = l1, torch.zeros(2)
                if cfg["MONO"] == "pinn":
                    hs = (cfg["H_MAX"] * torch.rand(len(b) * cfg["PINN_SAMPLES"], device=dev)).requires_grad_()
                    grad, = torch.autograd.grad(net(ctx.repeat_interleave(cfg["PINN_SAMPLES"], 0), hs).sum(), hs,
                                                create_graph=True)
                    mono = torch.relu(-100.0 * grad).pow(2).mean()      # slope in SoH points per 100 EFC
                    zero = net(ctx, torch.zeros(len(b), device=dev)).pow(2).mean()
                    loss = l1 + cfg["LAMBDA_MONO"] * mono + cfg["LAMBDA_ZERO"] * zero
                    pen = torch.stack([mono, zero]).detach().cpu()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg["GRAD_CLIP"])
                opt.step()
                sched.step()
                tot += len(b) * np.r_[l1.item(), pen.numpy()]
            log.append((tot / n).tolist())     # per epoch: L1, monotonicity penalty, h=0 penalty
        return log

    # ------------------------------------------------------------ predict
    def predict(self, history_df, target_efc):
        cfg, W = self.cfg, self.cfg["WINDOW"]
        X = F.to_matrix(history_df)
        f = F.origin_features(X)
        t = np.asarray(target_efc, dtype=float)
        rows = raw_channels(X[-W:])
        window = np.zeros((1, W, len(CHANNELS)), np.float32)
        window[0, W - len(rows):] = rows
        mask = np.zeros((1, W), bool)
        mask[0, W - len(rows):] = True
        origin = np.array([[f[c] for c in ORIGIN_COLS]], np.float32)
        h = np.maximum(t - f["E_K"], 0.0).astype(np.float32)
        with torch.inference_mode():
            ctx = self.net.context(torch.from_numpy(window), torch.from_numpy(mask),
                                   torch.tensor([f["cap"]], dtype=torch.float32), torch.from_numpy(origin))
            out = self.net(ctx, torch.from_numpy(h)).numpy().astype(float)
        if cfg["TARGET"] == "abs":
            return np.clip(out, 0.0, 105.0)
        if cfg["MONO"] == "clip":
            out = F.monotone(out, t)
        return np.clip(f["S_K"] - out, 0.0, 105.0)

    def __deepcopy__(self, memo):
        return self     # no per-cell state: everything is recomputed from the history

    # ------------------------------------------------------------ save / load
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()}, folder / "weights.pt")
        meta = {"cfg": self.cfg, "stats": self.stats, "channels": CHANNELS, "origin_cols": ORIGIN_COLS}
        (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        variant = sys.modules[type(self).__module__].__file__     # the subclass's file, e.g. gru_pinn.py
        modules = [F.__file__, __file__, variant]
        if self.cfg["ENCODER"] == "xlstm":
            modules.append(str(Path(__file__).with_name("xlstm_blocks.py")))
        for module in modules:
            if Path(module).resolve() != (folder / Path(module).name).resolve():
                shutil.copy(module, folder / Path(module).name)
        (folder / "submission.py").write_text(SUBMISSION.format(name=Path(variant).stem), encoding="utf-8")
        (folder / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")

    @classmethod
    def load(cls, folder):
        torch.set_num_threads(1)
        folder, model = Path(folder), cls()
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["channels"] == CHANNELS and meta["origin_cols"] == ORIGIN_COLS, "inputs changed since save"
        model.cfg, model.stats = meta["cfg"], meta["stats"]
        model.net = Net(model.cfg, model.stats)
        model.net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        model.net.eval()
        return model


def main(cls):
    """Final submission of a variant: train on every cell of train.parquet -> submissions/<variant>/."""
    root = Path(__file__).resolve().parents[2]
    out = root / "submissions" / Path(sys.modules[cls.__module__].__file__).stem
    cls().fit(pd.read_parquet(root / "train.parquet")).save(out)
    print(f"Trained on all cells -> {out.relative_to(root)}")


if __name__ == "__main__":
    main(Model)
