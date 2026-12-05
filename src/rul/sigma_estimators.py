"""Four estimators of the note's linear error model e ~ N(0, (a + b De)^2), no Brownian motion.

Data: cross-validation errors e = SoH_true - forecast at horizon De (experiments/rul_hybrid/
cv_residuals.parquet, written by `python -m src.rul.hybrid predict`). Every cell has the same
total weight (each pair weighs 1 / number of pairs of its cell), like the challenge score.

  1  moments on bins      : least squares of a + b De on the per-bin RMS error
  2  |error| regression   : E|e| = sigma sqrt(2/pi)  ->  weighted LS of sqrt(pi/2)|e| on De (closed form)
  3  maximum likelihood   : maximise sum w [-log(a + b De) - e^2 / (2 (a + b De)^2)]
  4  quantile regression  : 90 % quantile of |e| = c + d De (pinball loss), sigma = q90 / 1.645
Also: coverage of +-1.645 sigma, cell-bootstrap interval of estimator 2, tail heaviness.
From the repo root: python -m src.rul.sigma_estimators
"""
import json

import numpy as np
import pandas as pd
from scipy import optimize

from .hybrid import EXP, fit_sigma

Z90 = 1.6448536269514722


def main():
    r = pd.read_parquet(EXP / "cv_residuals.parquet")
    r["w"] = 1.0 / r.groupby("cell").err.transform("size")
    h, e = r.h.to_numpy(), r.err.to_numpy()
    w = r.w.to_numpy() / r.w.sum()
    out = {}
    p = fit_sigma(r)
    out["1_moments_on_bins"] = (p["a"], p["b"])
    y = np.sqrt(np.pi / 2) * np.abs(e)
    X = np.column_stack([np.ones_like(h), h])
    out["2_abs_error_regression"] = tuple(np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y)))

    def nll(t):
        s = np.exp(t[0]) + np.exp(t[1]) * h
        return np.sum(w * (np.log(s) + 0.5 * (e / s) ** 2))
    t = optimize.minimize(nll, np.log([2.5, 0.004]), method="Nelder-Mead").x
    out["3_maximum_likelihood"] = tuple(np.exp(t))

    def pinball(t):
        u = np.abs(e) - (t[0] + t[1] * h)
        return np.sum(w * np.maximum(0.9 * u, -0.1 * u))
    t = optimize.minimize(pinball, [4.0, 0.006], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000)).x
    out["4_quantile_regression"] = (t[0] / Z90, t[1] / Z90)

    rows = []
    for name, (a, b) in out.items():
        cover = float(np.sum(w * (np.abs(e) <= Z90 * (a + b * h))))
        rows.append(dict(method=name, a=a, b=b, coverage_pm1645sigma=cover,
                         sigma_at_100=a + 100 * b, sigma_at_1000=a + 1000 * b))
    table = pd.DataFrame(rows)

    # cell bootstrap of estimator 2 (sufficient statistics per cell -> fast)
    r["y"] = y
    for col, val in {"x0": r.w, "x1": r.w * r.h, "x2": r.w * r.h ** 2, "y0": r.w * r.y, "y1": r.w * r.h * r.y}.items():
        r[col] = val
    S = r.groupby("cell")[["x0", "x1", "x2", "y0", "y1"]].sum().to_numpy()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        s = S[rng.integers(0, len(S), len(S))].sum(0)
        boot.append(np.linalg.solve([[s[0], s[1]], [s[1], s[2]]], [s[3], s[4]]))
    boot = np.array(boot)
    ci = dict(a=np.percentile(boot[:, 0], [5, 95]).tolist(), b=np.percentile(boot[:, 1], [5, 95]).tolist())

    tails = []
    for lo, hi in [(0, 50), (50, 300), (300, 1000), (1000, 6000)]:
        g = r[(r.h > lo) & (r.h <= hi)].err
        tails.append(dict(horizon=f"{lo}-{hi}", mean_abs=g.abs().mean(), rms=np.sqrt((g ** 2).mean()),
                          ratio=np.sqrt((g ** 2).mean()) / g.abs().mean()))
    pd.set_option("display.width", 200)
    print(table.round(5).to_string(index=False))
    print("estimator 2, 90 % cell-bootstrap:", {k: [round(x, 5) for x in v] for k, v in ci.items()})
    print(pd.DataFrame(tails).round(2).to_string(index=False), "\n(Gaussian ratio RMS / mean|e| = 1.25)")
    (EXP / "sigma_linear_estimators.json").write_text(json.dumps(
        dict(estimators=table.to_dict("records"), bootstrap_estimator_2=ci, tails=pd.DataFrame(tails).to_dict("records")),
        indent=1, default=float))


if __name__ == "__main__":
    main()
