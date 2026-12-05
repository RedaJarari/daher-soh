import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "submissions/soh_hybrid")
import features as F, reference as R
S = sys.argv[1]
d = pd.read_pickle(S + "/train.pkl").sort_values(["cell_id", "point_index"])
t0 = time.time(); cells = []; names = None
for (dom, c), x in d.groupby(["domain_id", "cell_id"], sort=False):
    X = F.to_matrix(x); efc = X[:, 0]; soh = x.soh_pct.to_numpy(float); n = len(x)
    rows = []; og = []; tg = []; anc = []; org = []
    for o in range(0, n, 8):
        t = np.arange(o + 8, n, 8); t = t[efc[t] > efc[o]]
        if not t.size: continue
        f, (sk, ek) = F.origin_features(X[:o + 1])
        if names is None: names = [k for k in f if not k.startswith("e_")]
        E, Sc, _ = F.checkups(X[:o + 1])
        org.append((np.array([f[k] for k in R.DESC]), E, Sc, efc[t]))
        rows.append(F.pair_matrix(f, names, efc[t])); og.append(np.full(len(t), o)); tg.append(t); anc.append(np.full(len(t), sk))
    if not rows: continue
    tg = np.concatenate(tg)
    fz, _ = F.origin_features(X[:200])
    cells.append(dict(cell=c, dom=dom, M=np.vstack(rows), o=np.concatenate(og), t=tg, sk=np.concatenate(anc), y=soh[tg], efc=efc, soh=soh, org=org,
                      z=np.array([fz[k] for k in R.DESC]), end=efc[-1]))
print("cells", len(cells), "pairs", sum(len(c["y"]) for c in cells), round(time.time() - t0, 1), "s", flush=True)
dom = np.array([c["dom"][7:10] for c in cells]); J = len(cells)
def folds(k=5, seed=0):
    rng = np.random.default_rng(seed); f = np.zeros(J, int)
    for d_ in np.unique(dom):
        idx = rng.permutation(np.nonzero(dom == d_)[0]); f[idx] = np.arange(len(idx)) % k
    return f
fold = folds()
lib = R.Library.build([c["z"] for c in cells], [(c["efc"], c["soh"]) for c in cells])
masks = {"full": np.ones(J, bool), "lodo_d18": dom != "d18", "lodo_e30": dom != "e30"}
masks.update({f"f{k}": fold != k for k in range(5)})
for i, c in enumerate(cells):
    c["knn"] = {}
    for key, m in masks.items():
        a = m.copy(); a[i] = False
        c["knn"][key] = np.vstack([lib.query(z, E, Sc, t, a) for z, E, Sc, t in c["org"]])
    del c["org"]
print("knn done", round(time.time() - t0, 1), "s")
pd.to_pickle(dict(cells=cells, names=names + F.PAIR, knn=R.KNN, fold=fold), S + "/ds.pkl", protocol=4)
