exec(open(S + "/add_user_feats.py").read())
CORE = ["efc_o", "age_o", "S_K", "E_K", "gap", "h", "h_o", "efc_t"]
GROUPS = {
    "cu_meta": ["S_1", "loss", "K", "n_rows", "sp_last", "sp_med"],
    "cu_slopes": ["r1", "r2", "r4", "rprev", "rall", "accel"],
    "lin_extrap": ["lin_r1", "lin_r2", "lin_rall"],
    "usage_life": [n_ for n_ in names if n_.startswith("m_")] + ["cap", "crate", "t_span"],
    "usage_recent": [n_ for n_ in names if n_.startswith("r_")],
    "drift": [n_ for n_ in names if n_[:2] in ("q_", "g_")] + ["d_v_mean"],
    "stress": [n_ for n_ in names if n_.startswith("c_")] + ["days_per_efc"],
    "knn": list(KNN),
    "U_cu": ["delta_EFC_since_cu", "soh_degradation_rate", "expected_soh_linear"],
    "U_sqrt": ["sqrt_EFC", "sqrt_age_days", "delta_sqrt_EFC_since_cu"],
    "U_impedance": ["r_dynamic_proxy", "r_degradation_ratio", "apparent_power_rms", "voltage_sag_index"],
    "U_stress": ["sei_calendar_stress", "plating_risk_score", "harsh_life_fraction", "efc_per_day"],
    "U_thermal": ["thermal_sensitivity_per_amp", "coulombic_efficiency_seg"],
    "sqrt_target": ["delta_sqrt_to_target"],
}
allf = set(names) | set(KNN); grouped = set(CORE).union(*GROUPS.values())
assert grouped == allf, (allf - grouped, grouped - allf)
FAST = dict(min_data_in_leaf=10, learning_rate=0.08, n_estimators=150); SD = (0, 1, 2)
cache = {}
def score(active):
    key = tuple(sorted(active))
    if key not in cache:
        drop = tuple(f for g, fs in GROUPS.items() if g not in active for f in fs)
        cache[key] = cv("  " + ("+".join(sorted(active)) if len(active) < 4 else f"{len(active)} groups"), drop=drop, knn="knn" in active, params=FAST, seeds=SD)
        pd.to_pickle(cache, S + "/select_cache.pkl")
    return cache[key]
active = set(GROUPS); cur = score(active); log = [("all groups", cur.mean())]
print(f"START all {len(GROUPS)} groups: {cur.mean():.3f}", flush=True)
while len(active) > 1:
    trials = {g: score(active - {g}) for g in sorted(active)}
    print("pass summary (delta when the group is removed; negative = better without it):", flush=True)
    for g, m in sorted(trials.items(), key=lambda kv: kv[1].mean()):
        d = m - cur; print(f"    drop {g:14s} {d.mean():+.3f} (se {d.std() / len(d) ** .5:.3f})", flush=True)
    g, m = min(trials.items(), key=lambda kv: kv[1].mean())
    if m.mean() > cur.mean() + 0.005:  # removing anything now hurts by more than noise: stop
        break
    active.remove(g); cur = m; log.append((f"drop {g}", cur.mean()))
    print(f"==> DROP {g}: {cur.mean():.3f}, remaining {sorted(active)}", flush=True)
print("FINAL groups:", sorted(active), f"{cur.mean():.3f}"); print("path:", [(a, round(b, 3)) for a, b in log])
pd.to_pickle(dict(active=sorted(active), log=log, groups=GROUPS, core=CORE), S + "/select_result.pkl")
