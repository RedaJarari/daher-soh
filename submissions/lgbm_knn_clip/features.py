"""Causal features for SoH forecasting, shared by training and inference.

Ported from the lightgbm-soh-hybrid branch (its features.py plus the team's physics features),
then extended with the groups marked "new" in GROUPS. Everything is computed from the history up
to the origin (its last row), so the features are causal by construction.

    f = origin_features(history_df)       # dict: summary of the history at the origin
    X = pair_features(f, target_efc)      # DataFrame: one row per target
    pairs = build_pairs(train_df)         # training table, origins/targets drawn like the evaluator
    cols = columns(SELECTED)              # feature names of some groups (CORE always included)

Conventions: slopes r1, r2, ... are SoH points lost per 100 EFC (positive = fading). lin_*, pl_loss
and the *_to_target columns are SoH points or stress accumulated between the last check-up (CU)
and the target. Anchored target for a model: loss = S_K - SoH(target).

The reference-curve (KNN) features need a library of training curves, so they live in
reference.py and are built in a model's fit (see src/models/lgbm_knn.py).

Standalone on purpose (numpy + pandas only): models copy this file into their submission folder.
"""
import numpy as np
import pandas as pd

# Input columns in schema.json order (the frozen contract of the challenge).
FEATURES = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min",
    "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu",
]
STRIDE = 8      # official default stride of origins and targets
I = {name: k for k, name in enumerate(FEATURES)}
NAN = float("nan")
EPS = 1e-5
SKIP = 3        # first rows are disturbed by the initial check-up
RECENT = 24     # rows of the "recent usage" window
EARLY = 200     # rows describing early life

LIFE = ["v_mean", "v_std", "i_rms", "t_mean", "t_min", "t_max", "soc_mean", "soc_std",
        "rest_fraction", "charge_Ah", "duration_hours", "max_rest_hours"]
REC = ["duration_hours", "i_rms", "v_mean", "v_std", "t_mean", "t_max", "soc_mean", "soc_std",
       "rest_fraction"]
HEAD = ["t_mean", "t_max", "i_rms", "soc_mean", "soc_std", "v_mean", "v_std", "duration_hours",
        "rest_fraction"]
CUM = ["high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
       "high_c_rate_hours_cumulative"]

# Physics constants of the new groups
EA = 40e3           # J/mol, activation energy of SEI growth (literature: 30-50 kJ/mol)
R_GAS = 8.314
T_REF = 298.15      # K
PLATING_T = 15.0    # deg C: charging below this temperature can plate lithium
PLATING_C = 0.5     # C-rate above which plating becomes likely when cold

CORE = ["efc_o", "age_o", "S_K", "E_K", "gap", "h", "h_o", "efc_t"]
GROUPS = {
    # --- from lightgbm-soh-hybrid
    "cu_meta": ["S_1", "loss", "K", "n_rows", "sp_last", "sp_med"],
    "cu_slopes": ["r1", "r2", "r4", "rprev", "rall", "accel"],
    "lin_extrap": ["lin_r1", "lin_r2", "lin_rall"],
    "usage_life": ["m_" + c for c in LIFE] + ["t_span"],
    "usage_recent": ["r_" + c for c in REC],
    "drift": [p + c for c in ["duration_hours", "i_rms", "v_std"] for p in ["q_", "g_"]] + ["d_v_mean"],
    "stress": ["c_" + c[:-17] for c in CUM] + ["days_per_efc"],
    "early_life": ["e_" + c for c in HEAD],     # their KNN descriptors, never a model feature there
    "U_cu": ["delta_EFC_since_cu", "soh_degradation_rate", "expected_soh_linear"],
    "U_sqrt": ["sqrt_EFC", "sqrt_age_days", "delta_sqrt_EFC_since_cu"],
    "U_impedance": ["r_dynamic_proxy", "r_degradation_ratio", "apparent_power_rms", "voltage_sag_index"],
    "U_stress": ["sei_calendar_stress", "plating_risk_score", "harsh_life_fraction", "efc_per_day"],
    "U_thermal": ["thermal_sensitivity_per_amp", "coulombic_efficiency_seg"],
    "sqrt_target": ["delta_sqrt_to_target"],
    # --- new
    "cell_type": ["cap", "crate", "crate_recent", "e_crate"],   # cap/crate were in usage_life there
    "time": ["days_per_efc_recent", "days_to_target"],
    "power_law": ["pl_a", "pl_b", "pl_loss"],
    "arrhenius": ["tau", "k_recent", "sei_to_target"],
    "plating": ["plating_frac"],
}
# Groups kept by their backward selection (cv by cell, without lodo), minus the KNN group.
SELECTED = ["cu_meta", "cu_slopes", "lin_extrap", "usage_recent", "drift", "stress",
            "U_cu", "U_stress", "U_thermal"]
PAIR = ["h", "h_o", "efc_t", "lin_r1", "lin_r2", "lin_rall", "delta_sqrt_to_target",
        "days_to_target", "sei_to_target", "pl_loss"]
ORIGIN = [n for n in CORE + [f for g in GROUPS.values() for f in g] if n not in PAIR]


def columns(groups=SELECTED):
    """Feature names of the given groups, CORE included, in a fixed order."""
    return CORE + [f for g in groups for f in GROUPS[g]]


def to_matrix(df):
    """History DataFrame -> float matrix (n, 27) in schema order."""
    return np.column_stack([np.asarray(df[c], dtype=float) for c in FEATURES])


def _med(a):
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else NAN


def _ratio(a, b):
    return a / b if b and np.isfinite(b) else NAN


def checkups(X):
    """Distinct CUs visible in the history: EFC, SoH, row where each appears."""
    e, s = X[:, I["EFC_last_cu"]], X[:, I["soh_last_cu"]]
    pos = np.nonzero(np.isfinite(e) & np.isfinite(s))[0]
    if not pos.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    e, s = e[pos], s[pos]
    keep = np.r_[True, np.diff(e) != 0]
    return e[keep], s[keep], pos[keep]


def _arrhenius(t_celsius):
    return np.exp(-EA / R_GAS * (1.0 / (t_celsius + 273.15) - 1.0 / T_REF))


def origin_features(history):
    """Causal summary of a history (DataFrame or to_matrix output; last row = origin)."""
    X = history if isinstance(history, np.ndarray) else to_matrix(history)
    col = lambda rows, c: rows[:, I[c]]
    n = len(X)
    efc_o, age_o = float(X[-1, I["EFC"]]), float(X[-1, I["age_days"]])
    E, S, P = checkups(X)
    K = len(E)
    if K == 0:  # no CU yet: neutral anchor
        E, S, P = np.array([0.0]), np.array([100.0]), np.array([0])

    def slope(i, j):
        return 100.0 * (S[i] - S[j]) / max(E[j] - E[i], 1e-6)

    f = {"n_rows": n, "efc_o": efc_o, "age_o": age_o, "K": K, "S_K": S[-1], "E_K": E[-1],
         "gap": efc_o - E[-1], "S_1": S[0], "loss": S[0] - S[-1],
         "r1": slope(-2, -1) if K >= 2 else NAN, "r2": slope(-3, -1) if K >= 3 else NAN,
         "r4": slope(-5, -1) if K >= 5 else NAN, "rprev": slope(-3, -2) if K >= 3 else NAN,
         "rall": slope(0, -1) if K >= 2 else NAN,
         "sp_last": E[-1] - E[-2] if K >= 2 else NAN,
         "sp_med": float(np.median(np.diff(E))) if K >= 2 else NAN}
    f["accel"] = f["r1"] - f["rprev"]

    # Usage: whole life, recent window, early life
    skip = SKIP if n > 8 else 0
    body, rec, early, head = X[skip:], X[-RECENT:], X[skip:35], X[skip:EARLY]
    for c in LIFE:
        f["m_" + c] = _med(col(body, c))
    for c in REC:
        f["r_" + c] = _med(col(rec, c))
    for c in HEAD:
        f["e_" + c] = _med(col(head, c))
    f["t_span"] = f["m_t_max"] - f["m_t_min"]

    # Cell type: capacity from charge per EFC, then C-rates
    de = col(body, "delta_EFC")
    cap = _med(np.where(de > 0.5, col(body, "charge_Ah") / np.maximum(de, 1e-6), NAN))
    f["cap"] = cap
    f["crate"] = _ratio(f["m_i_rms"], cap)
    f["crate_recent"] = _ratio(f["r_i_rms"], cap)
    f["e_crate"] = _ratio(f["e_i_rms"], cap)

    # Drift of usage signals vs early life and vs the last CU (ageing changes them)
    at = X[max(P[-1] - 12, 0):P[-1] + 13]
    for c in ["duration_hours", "i_rms", "v_std"]:
        f["q_" + c] = _ratio(f["r_" + c], _med(col(early, c)))
        f["g_" + c] = _ratio(f["r_" + c], _med(col(at, c)))
    f["d_v_mean"] = f["r_v_mean"] - _med(col(early, "v_mean"))

    # Stress exposure
    last = X[-1]
    for c in CUM:
        f["c_" + c[:-17]] = float(last[I[c]]) / max(efc_o, 1e-6)
    f["days_per_efc"] = age_o / max(efc_o, 1e-6)

    # Team physics features (U_*)
    s_k, e_k = f["S_K"], f["E_K"]
    f["delta_EFC_since_cu"] = max(0.0, efc_o - e_k)
    f["soh_degradation_rate"] = (100.0 - s_k) / (e_k + EPS) if e_k > 0.1 else 0.0
    f["expected_soh_linear"] = s_k - f["soh_degradation_rate"] * f["delta_EFC_since_cu"]
    f["sqrt_EFC"], f["sqrt_age_days"] = np.sqrt(max(efc_o, 0.0)), np.sqrt(max(age_o, 0.0))
    f["delta_sqrt_EFC_since_cu"] = max(0.0, f["sqrt_EFC"] - np.sqrt(max(e_k, 0.0)))
    hot, cold = last[I["hot_hours_cumulative"]], last[I["cold_hours_cumulative"]]
    f["sei_calendar_stress"] = last[I["high_soc_hours_cumulative"]] * hot
    f["plating_risk_score"] = cold * last[I["high_c_rate_hours_cumulative"]]
    f["harsh_life_fraction"] = (hot + cold) / (age_o * 24.0 + EPS)
    f["efc_per_day"] = efc_o / (age_o + EPS)
    i_std, i_rms, v_mean = col(rec, "i_std"), col(rec, "i_rms"), col(rec, "v_mean")
    first = X[:3]
    f["r_dynamic_proxy"] = _med(np.where(i_std > 0.01, col(rec, "v_std") / (i_std + EPS), NAN))
    r0 = _med(np.where(col(first, "i_std") > 0.01, col(first, "v_std") / (col(first, "i_std") + EPS), NAN))
    f["r_degradation_ratio"] = f["r_dynamic_proxy"] / (r0 + EPS)
    f["apparent_power_rms"] = _med(v_mean * i_rms)
    f["voltage_sag_index"] = _med(np.where(i_rms > 0.01, (4.2 - v_mean) / (i_rms + EPS), 0.0))
    chg = col(rec, "charge_Ah")
    f["thermal_sensitivity_per_amp"] = _med(np.where(i_rms > 0.01, col(rec, "t_delta") / (i_rms + EPS), 0.0))
    f["coulombic_efficiency_seg"] = _med(np.where(
        chg > 0.01, np.clip(col(rec, "discharge_Ah") / (chg + EPS), 0.0, 2.0), 1.0))

    # New: time per EFC lately (converts an EFC horizon into days)
    f["days_per_efc_recent"] = col(rec, "duration_hours").sum() / 24.0 / max(col(rec, "delta_EFC").sum(), 1e-3)

    # New: Arrhenius-weighted age (SEI clock), total and at the last CU
    k = _arrhenius(col(X, "t_mean")) * col(X, "duration_hours") / 24.0
    f["tau"] = float(k.sum())
    f["tau_K"] = float(k[:P[-1] + 1].sum())
    f["k_recent"] = _med(_arrhenius(col(rec, "t_mean")))

    # New: plating, share of hours both cold and at high C-rate
    hours = col(body, "duration_hours")
    risky = (col(body, "t_mean") < PLATING_T) & (col(body, "i_rms") / cap > PLATING_C) if np.isfinite(cap) else None
    f["plating_frac"] = float(hours[risky].sum() / max(hours.sum(), EPS)) if risky is not None else NAN

    # New: power law fitted on the CUs, loss = a * EFC^b
    ok = (E > 0) & (100.0 - S > 0.05)
    if ok.sum() >= 3:
        b, log_a = np.polyfit(np.log(E[ok]), np.log(100.0 - S[ok]), 1)
        f["pl_a"], f["pl_b"] = float(np.exp(log_a)), float(np.clip(b, 0.05, 5.0))
    else:
        f["pl_a"] = f["pl_b"] = NAN
    return f


def _pair_matrix(f, target_efc):
    """Origin summary crossed with its targets -> (m, len(ORIGIN) + len(PAIR)) matrix."""
    t = np.asarray(target_efc, dtype=float)
    h, h_o = t - f["E_K"], t - f["efc_o"]
    days = h_o * f["days_per_efc_recent"]
    e_k = max(f["E_K"], 0.0)
    pair = [h, h_o, t,
            f["r1"] * h / 100.0, f["r2"] * h / 100.0, f["rall"] * h / 100.0,
            np.sqrt(np.maximum(t, 0.0)) - np.sqrt(e_k),
            days,
            np.sqrt(f["tau"] + f["k_recent"] * days) - np.sqrt(f["tau_K"]),
            f["pl_a"] * (np.maximum(t, 0.0) ** f["pl_b"] - e_k ** f["pl_b"])]
    base = np.array([f[name] for name in ORIGIN], dtype=float)
    return np.column_stack([np.broadcast_to(base, (len(t), len(base)))] + [np.broadcast_to(p, len(t)) for p in pair])


def pair_features(f, target_efc):
    """One row per target: every feature of every group (select with columns())."""
    return pd.DataFrame(_pair_matrix(f, target_efc), columns=ORIGIN + PAIR)


def build_pairs(df, stride=STRIDE, cap=1500, seed=0):
    """Training table: origins and targets drawn like the official evaluator, per cell.

    At most `cap` pairs per cell (random); `weight` gives every cell the same total weight,
    like the macro-per-cell MAE. Columns: cell_id, origin, target, y_true, weight + features.
    """
    rng, blocks, meta = np.random.default_rng(seed), [], []
    for cell_id, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        X, soh = to_matrix(g), g["soh_pct"].to_numpy(dtype=float)
        efc, rows, idx = X[:, I["EFC"]], [], []
        for o in range(0, len(g), stride):
            t = np.arange(o + stride, len(g), stride)
            t = t[efc[t] > efc[o]]
            if t.size:
                rows.append(_pair_matrix(origin_features(X[:o + 1]), efc[t]))
                idx.append(np.column_stack([np.full(t.size, o), t]))
        if not rows:
            continue
        rows, idx = np.vstack(rows), np.vstack(idx)
        keep = np.arange(len(rows)) if cap is None or len(rows) <= cap else np.sort(rng.choice(len(rows), cap, replace=False))
        blocks.append(rows[keep])
        meta.append(pd.DataFrame({"cell_id": cell_id, "origin": idx[keep, 0], "target": idx[keep, 1],
                                  "y_true": soh[idx[keep, 1]], "weight": 1.0 / len(keep)}))
    return pd.concat([pd.concat(meta, ignore_index=True),
                      pd.DataFrame(np.vstack(blocks), columns=ORIGIN + PAIR)], axis=1)


def monotone(loss, t):
    """Clip post-processing: loss since the CU >= 0 and non-decreasing in the target EFC, i.e. the predicted
    SoH never exceeds S_K and never goes back up (running max over the targets sorted by EFC)."""
    order = np.argsort(t, kind="stable")
    out = np.empty_like(loss)
    out[order] = np.maximum.accumulate(np.maximum(loss[order], 0.0))
    return out
