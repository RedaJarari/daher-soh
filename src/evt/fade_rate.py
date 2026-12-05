"""Extreme value analysis of the fade rate between check-ups (probability of a sudden capacity fall).

Data: the measured check-ups of train.parquet (never the interpolated soh_pct).
  fade rate    R_k = 100 (S_{k-1} - S_k) / (E_k - E_{k-1})      SoH points lost per 100 EFC
  acceleration A_k = R_k / median(earlier kept rates of the cell) (needs >= 2 earlier intervals)
Each cell's first interval (break-in fade) and intervals shorter than 10 EFC are dropped.

Model (peaks over threshold): above u = 90th percentile, the excesses follow a Generalised Pareto
law (shape xi, scale sigma), fitted by maximum likelihood. Then
  P(R > x) = zeta_u (1 + xi (x - u) / sigma)^(-1/xi),   zeta_u = share of intervals above u.
Uncertainty: bootstrap over cells. Checks: threshold stability, goodness of fit (parametric
bootstrap), out-of-sample backtest on cell folds, comparison with a normal law.

From the repo root (train.parquet at the root):
    python -m src.evt.fade_rate       -> results/evt_fade_rate.json, docs/figures/evt_fade_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIG = ROOT / "docs/figures"
QU, MIN_DE, B = 0.90, 10.0, 500
LEVELS = {"rate": [10, 20, 30, 50, 100], "accel": [3, 5, 10, 20]}
UNITS = {"rate": "pts / 100 EFC", "accel": "× own past rate"}


def read_train():
    try:
        return pd.read_parquet(ROOT / "train.parquet")
    except OSError:  # some pyarrow versions cannot read this file; polars can
        import polars
        return polars.read_parquet(ROOT / "train.parquet").to_pandas()


# ---------------------------------------------------------------- data
def intervals(d):
    """One row per kept interval between consecutive check-ups."""
    rows = []
    for (dom, c), x in d.sort_values(["cell_id", "point_index"]).groupby(["domain_id", "cell_id"]):
        cu = x.drop_duplicates("EFC_last_cu")[["EFC_last_cu", "soh_last_cu"]].to_numpy(float)
        cu = cu[np.argsort(cu[:, 0])]
        rates = []
        for k in range(1, len(cu)):
            de = cu[k, 0] - cu[k - 1, 0]
            rate = 100 * (cu[k - 1, 1] - cu[k, 1]) / de
            if k > 1 and de >= MIN_DE:  # first interval = break-in fade, not a failure
                past = np.median(rates) if len(rates) >= 2 else np.nan
                rows.append((c, dom[7:10], k, cu[k - 1, 0], cu[k, 0], de, cu[k - 1, 1], cu[k, 1], rate,
                             rate / past if past > 0 else np.nan))
            if k > 1:
                rates.append(rate)
    return pd.DataFrame(rows, columns=["cell", "domain", "k", "E_start", "E_end", "dE", "S_start", "S_end",
                                       "rate", "accel"])


# ---------------------------------------------------------------- model
def fit(x, q=QU):
    """Threshold, share above it, GPD shape and scale (maximum likelihood on the excesses)."""
    u = np.quantile(x, q)
    xi, _, sigma = stats.genpareto.fit(x[x > u] - u, floc=0)
    return dict(u=float(u), zeta=float(np.mean(x > u)), xi=float(xi), sigma=float(sigma), n_exc=int(np.sum(x > u)))


def prob(level, p, x=None):
    """P(value > level): GPD above the threshold, empirical share below it (if x is given)."""
    if level <= p["u"] and x is not None:
        return float(np.mean(x > level))
    return float(p["zeta"] * stats.genpareto.sf(level - p["u"], p["xi"], 0, p["sigma"]))


def return_level(m, p):
    """Value exceeded on average once in m intervals."""
    return float(p["u"] + p["sigma"] / p["xi"] * ((m * p["zeta"]) ** p["xi"] - 1))


def folds(cells_dom, k=5, seed=0):
    """Cells -> fold, assigned at random within each domain."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, g in cells_dom.groupby("domain"):
        ids = rng.permutation(g.cell.to_numpy())
        out.update({c: i % k for i, c in enumerate(ids)})
    return out


# ---------------------------------------------------------------- analysis
def analyse(r, col):
    x = r[col].dropna().to_numpy()
    cells = r.loc[r[col].notna(), "cell"].to_numpy()
    p = fit(x)
    lv = LEVELS[col]
    res = dict(n=int(len(x)), cells=int(len(np.unique(cells))), params=p,
               probabilities={str(L): prob(L, p, x) for L in lv},
               observed={str(L): float(np.mean(x > L)) for L in lv},
               return_levels={"100": return_level(100, p), "1000": return_level(1000, p)},
               stability={f"q{int(q * 100)}": fit(x, q)["xi"] for q in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97)})
    # bootstrap over cells
    rng = np.random.default_rng(0)
    ids = np.unique(cells)
    by = {c: x[cells == c] for c in ids}
    boot = []
    for _ in range(B):
        m = np.concatenate([by[c] for c in rng.choice(ids, len(ids))])
        pb = fit(m)
        boot.append([pb["xi"], pb["sigma"], pb["u"]] + [prob(L, pb) for L in lv]
                    + [return_level(100, pb), return_level(1000, pb)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    names = ["xi", "sigma", "u"] + [f"P>{L}" for L in lv] + ["rl100", "rl1000"]
    res["ci90"] = {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi)}
    # goodness of fit: Anderson-Darling and KS with parametric bootstrap (refit each time)
    z = np.sort(x[x > p["u"]] - p["u"])

    def ad(z, xi, s):
        F = np.clip(stats.genpareto.cdf(np.sort(z), xi, 0, s), 1e-12, 1 - 1e-12)
        i = np.arange(1, len(z) + 1)
        return -len(z) - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1])))
    a0 = ad(z, p["xi"], p["sigma"])
    k0 = stats.kstest(z, "genpareto", args=(p["xi"], 0, p["sigma"])).statistic
    sa, sk = [], []
    for _ in range(200):
        zs = stats.genpareto.rvs(p["xi"], 0, p["sigma"], size=len(z), random_state=rng)
        a, _, s = stats.genpareto.fit(zs, floc=0)
        sa.append(ad(zs, a, s))
        sk.append(stats.kstest(zs, "genpareto", args=(a, 0, s)).statistic)
    res["goodness_of_fit"] = dict(anderson_darling=float(a0), p_ad=float(np.mean(np.array(sa) >= a0)),
                                  ks=float(k0), p_ks=float(np.mean(np.array(sk) >= k0)))
    # out-of-sample backtest: fit on 4 folds of cells, predict on the 5th
    fo = folds(r[["cell", "domain"]].drop_duplicates())
    sub = r[r[col].notna()]
    bt = {}
    for L in lv:
        hits, pg, pn, cl = [], [], [], []
        for k in range(5):
            tr = sub[sub.cell.map(fo) != k][col].to_numpy()
            te = sub[sub.cell.map(fo) == k]
            pk = fit(tr)
            hits += list(te[col].to_numpy() > L)
            pg += [prob(L, pk)] * len(te)
            pn += [float(stats.norm.sf(L, tr.mean(), tr.std()))] * len(te)
            cl += list(te.cell)
        hits, cl = np.array(hits), np.array(cl)
        u_ids = np.unique(cl)
        groups = [np.nonzero(cl == c)[0] for c in u_ids]
        bs = [hits[np.concatenate([groups[i] for i in rng.integers(0, len(u_ids), len(u_ids))])].mean()
              for _ in range(200)]
        bt[str(L)] = dict(observed=float(hits.mean()), gpd=float(np.mean(pg)), normal=float(np.mean(pn)),
                          observed_ci90=[float(v) for v in np.percentile(bs, [5, 95])])
    res["backtest"] = bt
    if col == "rate":  # probability of at least one fall above L over a cell's life (independent intervals)
        n_c = sub.groupby("cell").size().to_numpy()
        res["per_cell"] = {str(L): dict(predicted=float(np.mean(1 - (1 - prob(L, p, x)) ** n_c)),
                                        observed=float((sub.groupby("cell")[col].max() > L).mean()))
                           for L in (20, 30, 50)}
    return res


# ---------------------------------------------------------------- figures
BLUE, ORANGE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2})


def figures(r, out):
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    # QQ plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title in [(axes[0], "rate", "Fade rate between check-ups"),
                           (axes[1], "accel", "Acceleration vs the cell's own past")]:
        x = r[col].dropna().to_numpy()
        p = out[col]["params"]
        z = np.sort(x[x > p["u"]] - p["u"])
        n = len(z)
        theo = stats.genpareto.ppf((np.arange(1, n + 1) - 0.5) / n, p["xi"], 0, p["sigma"]) + p["u"]
        sims = np.sort(stats.genpareto.rvs(p["xi"], 0, p["sigma"], size=(300, n), random_state=rng), axis=1)
        lo, hi = np.percentile(sims, [5, 95], axis=0)
        ax.fill_between(theo, lo + p["u"], hi + p["u"], color=BLUE, alpha=0.15, linewidth=0, label="90 % envelope")
        ax.plot(theo, z + p["u"], linestyle="none", marker="o", markersize=4, color=BLUE, label="Intervals above u")
        lim = [p["u"], max(theo.max(), z.max() + p["u"])]
        ax.plot(lim, lim, color=INK2, linestyle="--", linewidth=1, label="Perfect fit")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"GPD quantile ({UNITS[col]})")
        ax.set_ylabel(f"Observed ({UNITS[col]})")
        ax.set_title(f"{title}\nξ = {p['xi']:+.2f}, threshold u = {p['u']:.1f}")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("QQ plots of the Generalised Pareto fits (on the dashed line = good fit)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.05)
    fig.savefig(FIG / "evt_fade_qq.png")
    plt.close(fig)
    # tail probabilities
    x = r.rate.to_numpy()
    p = out["rate"]["params"]
    xs = np.sort(x)
    emp = 1 - np.arange(1, len(xs) + 1) / (len(xs) + 1)
    grid = np.linspace(p["u"], xs.max() * 1.3, 300)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    keep = xs >= np.quantile(x, 0.5)
    ax.plot(xs[keep], emp[keep], linestyle="none", marker="o", markersize=3, color=INK2, label="Observed")
    ax.plot(grid, [prob(g, p) for g in grid], color=BLUE, label="Extreme value fit (GPD)")
    ax.plot(grid, np.maximum(stats.norm.sf(grid, x.mean(), x.std()), 1e-7), color=ORANGE, linestyle="--",
            label="Normal law")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("Fade rate, SoH points lost per 100 EFC")
    ax.set_ylabel("P(fade rate > x)")
    ax.set_title("Probability of a sudden fall: the normal law says 'impossible'")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(FIG / "evt_fade_tail_probability.png")
    plt.close(fig)
    # backtest
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    obs, gpd, nor = [], [], []
    for col in ("rate", "accel"):
        for v in out[col]["backtest"].values():
            obs.append(v["observed"])
            gpd.append(v["gpd"])
            nor.append(max(v["normal"], 1e-5))
    ax.plot([8e-6, 0.2], [8e-6, 0.2], color=INK2, linestyle="--", linewidth=1)
    ax.plot(obs, gpd, linestyle="none", marker="o", markersize=8, color=BLUE, label="Extreme value prediction")
    ax.plot(obs, nor, linestyle="none", marker="s", markersize=7, color=ORANGE, label="Normal-law prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3e-4, 0.2)
    ax.set_ylim(8e-6, 0.2)
    ax.text(3.5e-4, 1.6e-5, "normal law: ≈ 0 for falls that\nhappen 0.06-1 % of the time", color=INK2, fontsize=8)
    ax.set_xlabel("Observed frequency on unseen cells")
    ax.set_ylabel("Predicted frequency (fit on other cells)")
    ax.set_title("Out-of-sample backtest (fade rate and acceleration)")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(FIG / "evt_fade_backtest.png")
    plt.close(fig)


def main():
    r = intervals(read_train())
    out = {"data": dict(intervals=int(len(r)), cells=int(r.cell.nunique()),
                        median_rate=float(r.rate.median()), max_rate=float(r.rate.max()),
                        median_interval_efc=float(r.dE.median()))}
    for col in ("rate", "accel"):
        out[col] = analyse(r, col)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "evt_fade_rate.json").write_text(json.dumps(out, indent=1))
    figures(r, out)
    p = out["rate"]
    print(f"{out['data']['intervals']} intervals, {out['data']['cells']} cells")
    print(f"rate: u={p['params']['u']:.3f} zeta={p['params']['zeta']:.4f} xi={p['params']['xi']:.4f} "
          f"sigma={p['params']['sigma']:.3f}  P(R>20)={p['probabilities']['20']:.4f}  "
          f"1-in-100={p['return_levels']['100']:.1f}")


if __name__ == "__main__":
    main()
