exec(open(S + "/add_user_feats.py").read())
sel = pd.read_pickle(S + "/select_result.pkl"); G = sel["groups"]
drop_sel = tuple(f for g, fs in G.items() if g not in sel["active"] for f in fs)
drop_orig = tuple(f for g in ["U_cu", "U_sqrt", "U_impedance", "U_stress", "U_thermal", "sqrt_target"] for f in G[g])
TUNED = dict(min_data_in_leaf=10, learning_rate=0.04, n_estimators=300); NEW = (3, 4, 5)
def save(tag, P):
    rows = [pd.DataFrame(dict(cell_id=cells[i]["cell"], err=cells[i]["y"] - p)) for i, p in P.items()]
    pd.concat(rows).to_csv(f"{S}/resid_{tag}.csv", index=False)
def paired(a, b, tag):
    d = a - b; print(f"    {tag}: {d.mean():+.3f} (se {d.std() / len(d) ** .5:.3f})", flush=True)
print("== confirmation on fresh seeds 3,4,5 (tuned LightGBM)", flush=True)
o, _ = cv("LGB original 69 features", drop=drop_orig, params=TUNED, seeds=NEW, ret=True)
s, Ps = cv("LGB selected groups", drop=drop_sel, params=TUNED, seeds=NEW, ret=True); paired(s, o, "selected - original"); save("lgb_sel", Ps)
print("== CatBoost vs LightGBM, selected features, 1 seed", flush=True)
l1 = cv("LGB selected, 1 seed", drop=drop_sel, params=TUNED, seeds=(3,))
for tag, p in [("CAT depth6 lr.08 1000it", dict(_model="cat")), ("CAT depth8 lr.08 1000it", dict(_model="cat", depth=8)),
               ("CAT depth6 lr.04 2000it", dict(_model="cat", learning_rate=0.04, iterations=2000))]:
    t0 = time.time(); c1, Pc = cv(tag, drop=drop_sel, params=p, seeds=(3,), ret=True); paired(c1, l1, "CAT - LGB")
    print(f"    {time.time() - t0:.0f}s", flush=True); pd.to_pickle(Pc, f"{S}/catpred_{tag.split()[1]}_{tag.split()[2]}.pkl")
