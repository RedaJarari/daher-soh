import sys, numpy as np, pandas as pd, torch
from torch.nn import functional as Fn
sys.path.insert(0, ".")
from submissions.gru_simple.submission import FEATURES, GRU, scale_horizon, window, load_model
torch.set_num_threads(2)
d = pd.read_pickle(sys.argv[1] + "/train.pkl").sort_values(["cell_id", "point_index"])
cells = [(dm[7:10], x[FEATURES].to_numpy(np.float32), x.EFC.to_numpy(float), x.soh_pct.to_numpy(float)) for (dm, c), x in d.groupby(["domain_id", "cell_id"], sort=False)]
dom = np.array([c[0] for c in cells]); J = len(cells)
rng = np.random.default_rng(0); fold = np.zeros(J, int)
for d_ in np.unique(dom):
    idx = rng.permutation(np.nonzero(dom == d_)[0]); fold[idx] = np.arange(len(idx)) % 5
@torch.inference_mode()
def score(model, c):
    _, x, efc, soh = c; n = len(efc); err = 0.0; cnt = 0
    for o in range(0, n, 8):
        t = np.arange(o + 8, n, 8); t = t[efc[t] > efc[o]]
        if not t.size: continue
        h = torch.as_tensor(scale_horizon(efc[t] - efc[o]), dtype=torch.float32)
        enc = model.encode(torch.from_numpy(window(x, o)[None])).expand(len(h), -1)
        err += np.abs(model.forecast(enc, h).numpy() - soh[t]).sum(); cnt += len(t)
    return err / cnt
def train(ci, seed=20261116):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    allx = np.vstack([cells[i][1] for i in ci]); v = pd.DataFrame(allx).replace([np.inf, -np.inf], np.nan)
    med = v.median().fillna(0); sc = v.fillna(med).std().fillna(1); sc = sc.where(sc > 1e-6, 1)
    m = GRU(); m.median.copy_(torch.from_numpy(med.to_numpy(np.float32))); m.scale.copy_(torch.from_numpy(sc.to_numpy(np.float32)))
    H, Z, Y = [], [], []
    for i in ci:
        _, x, efc, soh = cells[i]
        if len(efc) < 2: continue
        for o in rng.integers(0, len(efc) - 1, size=128):
            t = rng.integers(o + 1, len(efc)); dd = efc[t] - efc[o]
            if dd > 0: H.append(window(x, o)); Z.append(scale_horizon(dd)); Y.append(soh[t])
    X = torch.from_numpy(np.stack(H)); Z = torch.tensor(Z, dtype=torch.float32); Y = torch.tensor(Y, dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        for b in torch.randperm(len(Y)).split(64):
            loss = Fn.l1_loss(m.forecast(m.encode(X[b]), Z[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
def rep(tag, mae):
    print(f"{tag:36s} macro {mae.mean():.3f} | " + " ".join(f"{d_} {mae[dom == d_].mean():.3f}" for d_ in np.unique(dom)), flush=True)
m = load_model(); rep("GRU provided weights (in-sample)", np.array([score(m, c) for c in cells]))
mae = np.zeros(J)
for k in range(5):
    m = train(np.nonzero(fold != k)[0])
    for i in np.nonzero(fold == k)[0]: mae[i] = score(m, cells[i])
rep("GRU retrained, 5-fold CV", mae)
