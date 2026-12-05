exec(open(S + "/add_user_feats.py").read())
import itertools
sel = pd.read_pickle(S + "/select_result.pkl"); G = sel["groups"]
drop_sel = tuple(f for g, fs in G.items() if g not in sel["active"] for f in fs)
GRID = dict(num_leaves=[15, 31, 63], min_data_in_leaf=[5, 10, 20, 40])  # 3 x 4 = 12 configs
FIXED = dict(learning_rate=0.04, n_estimators=300); SEEDS = (0, 1, 2)
res = {}
for nl, md in itertools.product(GRID["num_leaves"], GRID["min_data_in_leaf"]):
    t0 = time.time(); tag = f"leaves={nl:<3d} min_leaf={md:<3d}"
    res[(nl, md)] = cv(tag, drop=drop_sel, params=dict(FIXED, num_leaves=nl, min_data_in_leaf=md), seeds=SEEDS)
    print(f"    {time.time() - t0:.0f}s", flush=True); pd.to_pickle(res, S + "/grid.pkl")
best = min(res, key=lambda k: res[k].mean())
print(f"\nGRID ({len(res)} configs x 5 folds x {len(SEEDS)} seeds = {len(res) * 5 * len(SEEDS)} fits), macro MAE:")
print(pd.DataFrame({k: v.mean() for k, v in res.items()}, index=[0]).T.unstack().round(3).to_string())
for k, v in sorted(res.items(), key=lambda kv: kv[1].mean())[:4]:
    d = v - res[best]; print(f"  {k}: {v.mean():.3f}  vs best {d.mean():+.3f} (se {d.std() / len(d) ** .5:.3f})")
print("BEST", dict(num_leaves=best[0], min_data_in_leaf=best[1], **FIXED), round(res[best].mean(), 3))
