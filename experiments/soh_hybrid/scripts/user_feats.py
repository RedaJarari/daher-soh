d = pd.read_pickle(S + "/train.pkl").sort_values(["cell_id", "point_index"])
eps = 1e-5; NEW = ["delta_EFC_since_cu", "soh_degradation_rate", "expected_soh_linear", "sqrt_EFC", "sqrt_age_days", "delta_sqrt_EFC_since_cu",
    "r_dynamic_proxy", "r_degradation_ratio", "apparent_power_rms", "voltage_sag_index", "sei_calendar_stress", "plating_risk_score",
    "thermal_sensitivity_per_amp", "coulombic_efficiency_seg", "efc_per_day", "harsh_life_fraction"]
G = dict(tuple(d.groupby("cell_id", sort=False)))
med = lambda s: s.rolling(24, min_periods=1).median()   # causal: last 24 rows up to the origin
for c in cells:
    x = G[c["cell"]].reset_index(drop=True); f = pd.DataFrame(index=x.index)
    scu = x.soh_last_cu.ffill().fillna(100.0); ecu = x.EFC_last_cu.ffill().fillna(0.0)
    f["delta_EFC_since_cu"] = np.maximum(0.0, x.EFC - ecu)
    f["soh_degradation_rate"] = np.where(ecu > 0.1, (100.0 - scu) / (ecu + eps), 0.0)
    f["expected_soh_linear"] = scu - f.soh_degradation_rate * f.delta_EFC_since_cu
    f["sqrt_EFC"] = np.sqrt(x.EFC.clip(lower=0)); f["sqrt_age_days"] = np.sqrt(x.age_days.clip(lower=0))
    f["delta_sqrt_EFC_since_cu"] = np.maximum(0.0, f.sqrt_EFC - np.sqrt(ecu.clip(lower=0)))
    r = pd.Series(np.where(x.i_std > 0.01, x.v_std / (x.i_std + eps), np.nan)).ffill()
    r0 = np.nanmedian(r.iloc[:3]) if r.iloc[:3].notna().any() else np.nan
    f["r_dynamic_proxy"] = med(r); f["r_degradation_ratio"] = f.r_dynamic_proxy / (r0 + eps)
    f["apparent_power_rms"] = med(x.v_mean * x.i_rms)
    f["voltage_sag_index"] = med(pd.Series(np.where(x.i_rms > 0.01, (4.2 - x.v_mean) / (x.i_rms + eps), 0.0)))
    f["sei_calendar_stress"] = x.high_soc_hours_cumulative * x.hot_hours_cumulative
    f["plating_risk_score"] = x.cold_hours_cumulative * x.high_c_rate_hours_cumulative
    f["thermal_sensitivity_per_amp"] = med(pd.Series(np.where(x.i_rms > 0.01, x.t_delta / (x.i_rms + eps), 0.0)))
    f["coulombic_efficiency_seg"] = med(pd.Series(np.where(x.charge_Ah > 0.01, np.clip(x.discharge_Ah / (x.charge_Ah + eps), 0, 2), 1.0)))
    f["efc_per_day"] = x.EFC / (x.age_days + eps)
    f["harsh_life_fraction"] = (x.hot_hours_cumulative + x.cold_hours_cumulative) / (x.age_days * 24.0 + eps)
    dsq = np.sqrt(c["M"][:, ix["efc_t"]]) - np.sqrt(np.maximum(c["M"][:, ix["E_K"]], 0))
    c["M"] = np.hstack([c["M"], f[NEW].to_numpy(np.float32)[c["o"]], dsq[:, None]]).astype(np.float32)
names += NEW + ["delta_sqrt_to_target"]
P = dict(min_data_in_leaf=10, learning_rate=0.04, n_estimators=300); sd = (0, 1, 2)
base0 = pd.read_pickle(S + "/tune2.pkl")["min10 lr.04 n300"]
def run(tag, **kw):
    m, pr = cv(tag, seeds=sd, params=P, ret=True, **kw); dd = m - base0
    print(f"    vs tuned model (2.693) {dd.mean():+.3f} (se {dd.std() / len(dd) ** .5:.3f})", flush=True); return m
run("+16 pasted features", drop=("delta_sqrt_to_target",))
run("+16 + sqrt horizon to target")
run("only sqrt horizon to target", drop=tuple(NEW))
