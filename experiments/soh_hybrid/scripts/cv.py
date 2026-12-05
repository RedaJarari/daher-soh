import sys, time, numpy as np, pandas as pd, lightgbm as lgb
S = sys.argv[1]
ds = pd.read_pickle(S + "/ds.pkl"); cells = ds["cells"]; names = ds["names"]; KNN = ds["knn"]; fold = ds["fold"]
dom = np.array([c["dom"][7:10] for c in cells]); ix = {n_: k for k, n_ in enumerate(names)}; kx = {n_: k for k, n_ in enumerate(KNN)}
def report(tag, mae, sel=None):
    mae = np.asarray(mae); ok = np.isfinite(mae)
    print(f"{tag:40s} macro {mae[ok].mean():.3f} | " + " ".join(f"{d_} {mae[ok & (dom == d_)].mean():.3f}" for d_ in np.unique(dom[ok])), flush=True)
def mat(c, key, cols, kcols):
    return np.hstack([c["M"][:, cols], c["knn"][key][:, kcols]]) if kcols else c["M"][:, cols]
def base(c, key, resid):
    if not resid: return 0.0
    b = c["knn"][key][:, kx[resid]].astype(float); return np.where(np.isfinite(b), b, 0.0)
def fit(ci, key, cols, kcols, params, cap, seed, resid):
    rng = np.random.default_rng(seed); Xs, ys, ws = [], [], []
    for i in ci:
        c = cells[i]; m = len(c["y"]); idx = np.arange(m) if m <= cap else rng.choice(m, cap, replace=False)
        Xs.append(mat(c, key, cols, kcols)[idx]); ys.append((c["sk"] - c["y"] - base(c, key, resid))[idx]); ws.append(np.full(len(idx), 1.0 / len(idx)))
    if params.get("_model") == "cat":
        from catboost import CatBoostRegressor
        q = dict(loss_function="MAE", iterations=1000, learning_rate=0.08, depth=6, l2_leaf_reg=3.0, rsm=1.0,
                 thread_count=4, random_seed=seed, verbose=0, allow_writing_files=False)
        q.update({k: v for k, v in params.items() if k != "_model"})
        return CatBoostRegressor(**q).fit(np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws) * len(ci))
    p = dict(objective="l1", learning_rate=0.08, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.7, bagging_fraction=0.7,
             bagging_freq=1, lambda_l2=1.0, n_estimators=300, max_bin=63, verbose=-1, n_jobs=4, seed=seed)
    p.update(params)
    return lgb.LGBMRegressor(**p).fit(np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws) * len(ci))
def cv(tag, drop=(), knn=True, resid=None, params={}, lodo=False, cap=1500, seeds=(0,), ret=False):
    cols = [k for k, n_ in enumerate(names) if n_ not in drop]
    kcols = [k for k, n_ in enumerate(KNN) if n_ not in drop] if knn else []
    mae = np.full(len(cells), np.nan); preds = {}
    plan = [("lodo_d18", dom != "d18", dom == "d18"), ("lodo_e30", dom != "e30", dom == "e30")] if lodo else [(f"f{k}", fold != k, fold == k) for k in range(5)]
    for key, tr, va in plan:
        ms = [fit(np.nonzero(tr)[0], key, cols, kcols, params, cap, s, resid) for s in seeds]
        for i in np.nonzero(va)[0]:
            c = cells[i]; Xv = mat(c, key, cols, kcols)
            p = c["sk"] - base(c, key, resid) - np.mean([m.predict(Xv) for m in ms], axis=0)
            mae[i] = np.abs(p - c["y"]).mean(); preds[i] = p
    report(tag, mae); return (mae, preds) if ret else mae
def knn_only(col, lodo=False):
    mae = np.full(len(cells), np.nan)
    plan = [("lodo_d18", dom == "d18"), ("lodo_e30", dom == "e30")] if lodo else [(f"f{k}", fold == k) for k in range(5)]
    for key, va in plan:
        for i in np.nonzero(va)[0]:
            c = cells[i]; mae[i] = np.abs(c["sk"] - np.nan_to_num(c["knn"][key][:, kx[col]].astype(float)) - c["y"]).mean()
    report(f"knn only [{col}]" + (" LODO" if lodo else ""), mae); return mae
if __name__ == "__main__":
    exec(open(sys.argv[2]).read())
