"""Corrección estadística del blend usando la historia propia
(pronósticos emitidos vs. lo que midió la estación).

- Con poca historia: sesgo móvil por plazo y hora del día (tipo filtro de Kalman simple).
- Con >= MIN_TRAIN_DAYS días: XGBoost que aprende el error según la situación
  (viento norte, nubosidad, plazo, hora, época del año...). Sólo se usa si en
  los últimos días le gana al sesgo móvil."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

TARGETS = ["t2m", "td2m", "wspd"]
FEATURES = ["raw_t2m", "raw_td2m", "raw_wspd", "raw_tcc", "raw_precip", "raw_mslp",
            "spread_t2m", "lead_h", "h_sin", "h_cos", "d_sin", "d_cos", "wd_sin", "wd_cos"]
LEAD_BINS = [-1, 6, 12, 24, 48, 72, 1000]


def add_time_features(df):
    local = df["valid"].dt.tz_convert(config.TZ)
    h = local.dt.hour + local.dt.minute / 60
    doy = local.dt.dayofyear
    df["h_sin"], df["h_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["d_sin"], df["d_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    wd = np.radians(df.get("raw_wdir", pd.Series(np.nan, index=df.index)))
    df["wd_sin"], df["wd_cos"] = np.sin(wd), np.cos(wd)
    df["lead_bin"] = pd.cut(df["lead_h"], LEAD_BINS, labels=False)
    df["hour_blk"] = (local.dt.hour // 6).astype(int)
    return df


def make_pairs(issued, obs):
    if issued.empty or obs.empty:
        return pd.DataFrame()
    o = obs[["time"] + TARGETS].rename(columns={"time": "valid", **{t: f"obs_{t}" for t in TARGETS}})
    pairs = issued.merge(o, on="valid", how="inner")
    pairs = pairs[pairs["lead_h"] >= 0]
    return add_time_features(pairs)


def _running_bias(pairs, target, now):
    """Error medio ponderado (vida media 3 días) por plazo y bloque horario."""
    p = pairs.dropna(subset=[f"obs_{target}", f"raw_{target}"])
    p = p[p["valid"] >= now - pd.Timedelta(days=10)]
    if p.empty:
        return None
    age_d = (now - p["valid"]).dt.total_seconds() / 86400
    w = 0.5 ** (age_d / 3)
    err = p[f"obs_{target}"] - p[f"raw_{target}"]
    g = pd.DataFrame({"lb": p["lead_bin"], "hb": p["hour_blk"], "we": w * err, "w": w})
    agg = g.groupby(["lb", "hb"]).sum()
    n = g.groupby(["lb", "hb"]).size()
    bias = agg["we"] / agg["w"] * (n / (n + 15))   # se achica si hay pocos datos
    return bias.to_dict()


def _apply_bias(df, table, target):
    if not table:
        return np.zeros(len(df))
    return np.array([table.get((lb, hb), 0.0) for lb, hb in zip(df["lead_bin"], df["hour_blk"])])


def _xgb_fit(X, y):
    import xgboost as xgb
    m = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    m.fit(X, y)
    return m


def correct(hourly, pairs, now):
    """Devuelve (DataFrame corregido, info del método por variable)."""
    hourly = add_time_features(hourly.copy())
    info = {}
    n_days = pairs["valid"].dt.tz_convert(config.TZ).dt.date.nunique() if not pairs.empty else 0
    for t in TARGETS:
        raw = hourly[f"raw_{t}"].values
        if pairs.empty:
            hourly[t] = raw
            info[t] = {"metodo": "sin corrección (juntando historia)", "dias": 0}
            continue
        table = _running_bias(pairs, t, now)
        corr_bias = raw + _apply_bias(hourly, table, t)
        method, chosen = "sesgo móvil", corr_bias
        metrics = {}
        p = pairs.dropna(subset=[f"obs_{t}", f"raw_{t}"])
        if n_days >= config.MIN_TRAIN_DAYS and len(p) > 500:
            try:
                cut = now - pd.Timedelta(days=4)
                tr, te = p[p["valid"] < cut], p[p["valid"] >= cut]
                y_tr = tr[f"obs_{t}"] - tr[f"raw_{t}"]
                m = _xgb_fit(tr[FEATURES], y_tr)
                pred_xgb = te[f"raw_{t}"] + m.predict(te[FEATURES])
                tb = _running_bias(tr, t, cut)
                pred_bias = te[f"raw_{t}"] + _apply_bias(te, tb, t)
                mae = lambda a: float(np.mean(np.abs(te[f"obs_{t}"] - a)))
                metrics = {"mae_crudo": mae(te[f"raw_{t}"]), "mae_sesgo": mae(pred_bias),
                           "mae_xgboost": mae(pred_xgb)}
                if metrics["mae_xgboost"] < metrics["mae_sesgo"]:
                    m = _xgb_fit(p[FEATURES], p[f"obs_{t}"] - p[f"raw_{t}"])
                    chosen = raw + m.predict(hourly[FEATURES])
                    method = "XGBoost"
            except Exception as e:  # nunca romper el pronóstico por el ML
                print(f"[corrector] XGBoost {t} falló: {e}")
        hourly[t] = chosen
        info[t] = {"metodo": method, "dias": int(n_days),
                   **{k: round(v, 2) for k, v in metrics.items()}}
    hourly["wspd"] = hourly["wspd"].clip(lower=0)
    hourly["td2m"] = np.minimum(hourly["td2m"], hourly["t2m"])
    return hourly, info
