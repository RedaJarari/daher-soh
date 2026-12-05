mae, P = cv("gbdt + knn (ref)", ret=True)
rows = []
for i, p in P.items():
    c = cells[i]; M = c["M"]
    rows.append(pd.DataFrame(dict(cell=i, err=np.abs(p - c["y"]), bias=p - c["y"], K=M[:, ix["K"]], h=M[:, ix["h"]], w=1.0 / len(p))))
r = pd.concat(rows)
wm = lambda g: pd.Series(dict(mae=np.average(g.err, weights=g.w), bias=np.average(g.bias, weights=g.w), wshare=g.w.sum() / len(cells)))
print(r.groupby(pd.cut(r.K, [0, 1, 2, 4, 8, 100])).apply(wm).round(3).to_string())
print(r.groupby(pd.cut(r.h, [0, 50, 150, 400, 1000, 6000])).apply(wm).round(3).to_string())
o = np.argsort(-mae)[:12]
print([(cells[i]["cell"][5:9], dom[i], len(cells[i]["efc"]), round(mae[i], 1)) for i in o])
print("median cell mae", np.median(mae), "share of total from top12", mae[o].sum() / mae.sum())
# end-of-series hint
for c in cells:
    e = pd.Series(c["M"][:, ix["efc_t"]]).groupby(c["o"]).transform("max").to_numpy()
    c["M"] = np.hstack([c["M"], (e - c["M"][:, ix["efc_o"]])[:, None], e[:, None]]).astype(np.float32)
names += ["end_h", "efc_end"]
cv("gbdt + knn + END HINT")
cv("gbdt + knn + END HINT LODO", lodo=True)
