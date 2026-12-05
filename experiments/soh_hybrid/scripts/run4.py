a = cv("cell 5-fold, no hint")
for c in cells:
    e = pd.Series(c["M"][:, ix["efc_t"]]).groupby(c["o"]).transform("max").to_numpy()
    c["M"] = np.hstack([c["M"], (e - c["M"][:, ix["efc_o"]])[:, None], e[:, None]]).astype(np.float32)
names += ["end_h", "efc_end"]
b = cv("cell 5-fold, end hint")
t = pd.DataFrame(dict(cell_id=[c["cell"] for c in cells], domain_id=[c["dom"] for c in cells], test_fold=fold, n_rows=[len(c["efc"]) for c in cells], mae_no_hint=a.round(3), mae_end_hint=b.round(3)))
t.sort_values(["test_fold", "domain_id", "cell_id"]).to_csv("cv_cell_folds.csv", index=False)
g = t.groupby("test_fold").agg(cells=("cell_id", "size"), b34=("domain_id", lambda s: s.str.contains("b346").sum()), d18=("domain_id", lambda s: s.str.contains("d18b").sum()), e30=("domain_id", lambda s: s.str.contains("e304").sum()), mae_no_hint=("mae_no_hint", "mean"), mae_end_hint=("mae_end_hint", "mean"))
print(g.round(3).to_string())
