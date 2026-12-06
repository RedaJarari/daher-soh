"""Figures and tables for the oral, from the bench results already computed (no training).

    python -m src.oral_figures          -> docs/figures/*.png + tables printed (also docs/figures/tables.txt)

1. Physics: lgbm_knn_clip error by temperature setpoint (b346), cv vs lodo.
2. Metrics for an aircraft: false-healthy rate (truth < 80 %, prediction >= 80 %) for every model, and the
   "safe SoH" = prediction - a margin per horizon, calibrated on cv so that 90 % of the truths (macro per cell)
   lie above it (split conformal), with its coverage on cv and on lodo (new cell types).
3. Bench vs aircraft: the cells in (temperature, C-rate), coloured by error, with a HYPOTHETICAL aircraft profile
   (to confirm with Daher), and the error of the cells nearest to it.
Every number is macro per cell, like the official score.
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
FINAL = "lgbm_knn_clip"
EOL = 80.0                                                     # end of life, SoH %
CAP = {"b346": 3.0, "d18b": 5.0, "e304": 2.5}                  # Ah per domain
SETPOINTS = np.array([0, 10, 25, 40])                          # b346 chamber temperatures (KIT paper)
BUCKETS = [0, 100, 400, 1600, np.inf]                          # horizon buckets, EFC
# Aircraft profile: a HYPOTHESIS (the brief gives none): t_mean, C-rate, soc_mean, soc_std, rest_fraction, days/EFC
AIRCRAFT = {"t_mean": 15.0, "crate": 1.5, "soc_mean": 0.6, "soc_std": 0.25, "rest_fraction": 0.30, "days_per_efc": 0.5}
NEAREST = 15


def latest_results():
    """{model: (result dict, oof DataFrame)} for the latest run of each model that has its oof file."""
    out = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "*__*.json"))):
        r = json.loads(Path(f).read_text())
        oof = ROOT / "results" / "oof" / (Path(f).stem + ".parquet")
        if oof.exists():
            out[r["model"]] = (r, oof)              # sorted by date: the last one wins
    return {m: (r, pd.read_parquet(p)) for m, (r, p) in out.items()}


def per_cell(p, fn):
    """Macro per cell: fn on each cell's pairs, then mean over cells (cells where fn is NaN are skipped)."""
    return float(p.groupby("cell_id").apply(fn).mean())


def false_healthy(g):
    dead = g[g.y_true < EOL]
    return (dead.y_pred >= EOL).mean() if len(dead) else np.nan


def false_alarm(g):
    alive = g[g.y_true >= EOL]
    return (alive.y_pred < EOL).mean() if len(alive) else np.nan


def cell_table(df):
    """One row per cell: domain, setpoint (b346), descriptors of its usage."""
    rows = []
    for cell, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id"):
        dom = g.domain_id.iloc[0][7:11]
        rows.append({"cell_id": cell, "domain": dom,
                     "setpoint": SETPOINTS[np.abs(SETPOINTS - g.t_min.quantile(0.05)).argmin()] if dom == "b346" else np.nan,
                     "t_mean": g.t_mean.median(), "crate": g.i_rms.median() / CAP[dom],
                     "soc_mean": g.soc_mean.median(), "soc_std": g.soc_std.median(),
                     "rest_fraction": g.rest_fraction.median(),
                     "days_per_efc": g.age_days.max() / max(g.EFC.max(), 1e-6)})
    return pd.DataFrame(rows).set_index("cell_id")


def mae_by_cell(p):
    return p.assign(a=(p.y_pred - p.y_true).abs()).groupby("cell_id").a.mean()


def physics(cells, oof, lines):
    b = cells[cells.domain == "b346"]
    rows = []
    for sp in SETPOINTS:
        ids = b.index[b.setpoint == sp]
        rows.append([sp, len(ids)] + [mae_by_cell(oof[oof.paradigm == par]).reindex(ids).mean() for par in ("cv", "lodo")])
    t = pd.DataFrame(rows, columns=["setpoint_C", "cells", "cv_MAE", "lodo_MAE"])
    lines += ["## 1. Physics: lgbm_knn_clip MAE by temperature setpoint (b346)", t.round(2).to_string(index=False), ""]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(x - 0.2, t.cv_MAE.to_numpy(), 0.4, label="cv (condition seen)", color="#4C78A8")
    ax.bar(x + 0.2, t.lodo_MAE.to_numpy(), 0.4, label="lodo (new cell type)", color="#F58518")
    ax.set_xticks(x, [f"{s} °C\n({n} cells)" for s, n in zip(t.setpoint_C, t.cells)])
    ax.set_ylabel("MAE (SoH points)")
    ax.set_title("Cold cells are the hardest to forecast (lithium plating)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "1_physics_temperature.png", dpi=160)


def metrics(res, lines):
    rows = []
    for m, (r, p) in sorted(res.items(), key=lambda kv: kv[1][0]["cv"]["mae"]):
        row = {"model": m}
        for par in ("cv", "lodo"):
            q = p[p.paradigm == par]
            row[f"{par}_MAE"] = r[par]["mae"]
            row[f"{par}_bias"] = r[par]["bias"]
            row[f"{par}_false_healthy_%"] = 100 * per_cell(q, false_healthy)
            row[f"{par}_false_alarm_%"] = 100 * per_cell(q, false_alarm)
        rows.append(row)
    t = pd.DataFrame(rows)
    lines += ["## 2a. Metrics for an aircraft (false healthy = truth < 80 %, prediction >= 80 %: the dangerous error)",
              t.round(2).to_string(index=False), ""]


def safe_soh(oof, lines):
    p = oof.assign(h=oof.efc_target - oof.efc_origin, e=oof.y_pred - oof.y_true)
    p["bucket"] = pd.cut(p.h, BUCKETS, right=True, include_lowest=True)
    cv, lodo = p[p.paradigm == "cv"], p[p.paradigm == "lodo"]
    # Margin per bucket = the smallest one whose coverage, macro per cell like the score, reaches 90 % on cv.
    q90 = pd.Series({b: next(m for m in np.quantile(g.e, np.linspace(0.85, 0.999, 150))
                             if per_cell(g, lambda c, m=m: (c.y_true >= c.y_pred - m).mean()) >= 0.9)
                     for b, g in cv.groupby("bucket", observed=True)})
    rows = []
    for b, q in q90.items():
        rows.append([str(b), q] + [per_cell(d[d.bucket == b], lambda g: (g.y_true >= g.y_pred - q).mean()) * 100
                                   for d in (cv, lodo)])
    t = pd.DataFrame(rows, columns=["horizon_EFC", "q90_margin_pts", "coverage_cv_%", "coverage_lodo_%"])
    lines += ["## 2b. Safe SoH = prediction - q90(horizon); coverage = % of pairs where the truth is above it (target 90 %)",
              t.round(2).to_string(index=False), ""]

    # Example (chosen to illustrate, not typical): among cv origins whose future crosses 80 % over >= 1000 EFC
    # of targets, the one with the lowest MAE.
    span = cv.groupby(["cell_id", "origin"]).agg(lo=("y_true", "min"), hi=("y_true", "max"), h=("h", "max"),
                                                  mae=("e", lambda e: e.abs().mean()))
    ok = span[(span.lo < EOL - 2) & (span.hi > EOL + 2) & (span.h >= 1000)]
    cell, origin = ok.mae.idxmin()
    c = cv[cv.cell_id == cell]
    o = c[c.origin == origin].sort_values("efc_target")
    lines.append(f"example figure: {cell}, origin {origin}, MAE {ok.mae.loc[(cell, origin)]:.2f} "
                 f"(best of {len(ok)} origins crossing 80 %)")
    margin = o.bucket.map(q90).astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    truth = cv[cv.cell_id == cell].drop_duplicates("target").sort_values("efc_target")
    ax.plot(truth.efc_target.to_numpy(), truth.y_true.to_numpy(), color="0.3", lw=1.2, label="true SoH")
    ax.plot(o.efc_target.to_numpy(), o.y_pred.to_numpy(), color="#4C78A8", lw=2, label="forecast (lgbm_knn_clip)")
    ax.fill_between(o.efc_target.to_numpy(), (o.y_pred - margin).to_numpy(), o.y_pred.to_numpy(), color="#4C78A8", alpha=0.2, label="safe band (90 %)")
    ax.axvline(o.efc_origin.iloc[0], color="0.5", ls=":", lw=1)
    ax.axhline(EOL, color="#E45756", ls="--", lw=1, label="end of life (80 %)")
    ax.set_xlabel("EFC")
    ax.set_ylabel("SoH (%)")
    ax.set_title("Example forecast + safe lower bound (widens with the horizon)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "2_safe_soh_example.png", dpi=160)


def aircraft(cells, oof, lines):
    keys = list(AIRCRAFT)
    z = cells[keys]
    d = np.sqrt((((z - pd.Series(AIRCRAFT)) / z.std()) ** 2).sum(axis=1))
    err = {par: mae_by_cell(oof[oof.paradigm == par]) for par in ("cv", "lodo")}
    scored = d[err["cv"].index.intersection(d.index)]
    near = scored.nsmallest(NEAREST).index
    rho = pd.Series(scored).corr(err["cv"].reindex(scored.index), method="spearman")
    t = pd.DataFrame({"cells": [f"{NEAREST} nearest to the aircraft profile", "all cells"],
                      "cv_MAE": [err["cv"].reindex(near).mean(), err["cv"].mean()],
                      "lodo_MAE": [err["lodo"].reindex(near).mean(), err["lodo"].mean()]})
    lines += ["## 3. Bench vs aircraft (profile = HYPOTHESIS, to confirm with Daher): " + json.dumps(AIRCRAFT),
              f"min distance cell -> aircraft = {scored.min():.2f} std units; "
              f"Spearman(distance, cv error) = {rho:+.2f} (negative: closer = worse)",
              t.round(2).to_string(index=False), ""]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    c = cells.loc[scored.index]
    sc = ax.scatter(c.t_mean.to_numpy(), c.crate.to_numpy(), c=err["cv"].reindex(scored.index).to_numpy(), cmap="viridis_r", s=28,
                    edgecolors=np.where(c.index.isin(near), "#E45756", "none"), linewidths=1.2)
    ax.scatter([AIRCRAFT["t_mean"]], [AIRCRAFT["crate"]], marker="*", s=380, color="#E45756", edgecolors="k",
               label="aircraft (hypothesis)")
    fig.colorbar(sc, ax=ax, label="cv MAE of the cell (SoH points)")
    ax.set_xlabel("median temperature (°C)")
    ax.set_ylabel("median C-rate (i_rms / capacity)")
    ax.set_title("The test bench does not cover the aircraft's conditions")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "3_bench_vs_aircraft.png", dpi=160)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = latest_results()
    cells = cell_table(pd.read_parquet(ROOT / "train.parquet"))
    oof = res[FINAL][1]
    lines = [f"# Oral tables (from {', '.join(sorted(res))})", ""]
    physics(cells, oof, lines)
    metrics(res, lines)
    safe_soh(oof, lines)
    aircraft(cells, oof, lines)
    text = "\n".join(lines)
    (OUT / "tables.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {OUT.relative_to(ROOT)}/ (3 figures + tables.txt)")


if __name__ == "__main__":
    main()
