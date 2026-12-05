for c in cells:
    e = pd.Series(c["M"][:, ix["efc_t"]]).groupby(c["o"]).transform("max").to_numpy()
    c["M"] = np.hstack([c["M"], (e - c["M"][:, ix["efc_o"]])[:, None], e[:, None]]).astype(np.float32)
names += ["end_h", "efc_end"]
cv("END HINT tuned x3", seeds=(0, 1, 2), params=dict(min_data_in_leaf=10, learning_rate=0.04, n_estimators=300))
