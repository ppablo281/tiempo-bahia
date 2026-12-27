"""Motor del pronóstico: mezcla modelos, corrige, asimila la última
observación, calcula probabilidades y arma el JSON para la app."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from . import config, store, sun
from .common import apparent_temp, floor_hour, rh_from_t_td
from .corrector import correct, make_pairs
from . import actividades

DET_MODELS = list(config.PRIOR_WEIGHTS)
BLEND_VARS = ["t2m", "td2m", "wspd", "gust", "precip", "tcc", "cape", "mslp"]

COND = {
    "despejado": ("Despejado", "Despejado"),
    "poco_nuboso": ("Poco nuboso", "Poco nuboso"),
    "parcial": ("Parcialmente nublado", "Parcialmente nublado"),
    "nublado": ("Nublado", "Nublado"),
    "chaparrones": ("Posibles chaparrones", "Posibles chaparrones"),
    "llovizna": ("Lluvia débil", "Lluvia débil"),
    "lluvia": ("Lluvia", "Lluvia"),
    "lluvia_fuerte": ("Lluvia fuerte", "Lluvia fuerte"),
    "tormenta": ("Tormenta", "Tormentas"),
    "nieve": ("Nieve", "Nieve"),
}
SEVERITY = ["despejado", "poco_nuboso", "parcial", "nublado", "chaparrones",
            "llovizna", "lluvia", "lluvia_fuerte", "nieve", "tormenta"]


def wind_name(deg):
    if deg is None or np.isnan(deg):
        return "variable"
    names = ["norte", "noreste", "este", "sudeste", "sur", "sudoeste", "oeste", "noroeste"]
    return names[int((deg + 22.5) // 45) % 8]


# ---------------------------------------------------------------- pesos
def skill_weights(issued, obs, now):
    """Pesos por modelo = 1/ECM de temperatura de los últimos días, mezclado
    con el peso inicial según cuántos datos haya."""
    prior = pd.Series(config.PRIOR_WEIGHTS, dtype=float)
    prior /= prior.sum()
    out = {"pesos": prior.to_dict(), "mae": {}, "n": 0}
    if issued.empty or obs.empty:
        return out
    since = now - pd.Timedelta(days=config.SKILL_WINDOW_DAYS)
    d = issued[(issued["valid"] >= since) & issued["lead_h"].between(1, 72)]
    d = d.merge(obs[["time", "t2m"]].rename(columns={"time": "valid", "t2m": "obs"}), on="valid")
    mse, mae = {}, {}
    for m in DET_MODELS:
        c = f"t2m_{m}"
        if c in d:
            e = (d[c] - d["obs"]).dropna()
            if len(e) >= config.MIN_PAIRS_FOR_SKILL:
                mse[m], mae[m] = float((e ** 2).mean()), float(e.abs().mean())
    if not mse:
        return out
    n = len(d)
    sk = pd.Series({m: 1 / v for m, v in mse.items()})
    sk = sk / sk.sum()
    alpha = n / (n + 300)
    w = prior.copy()
    for m in w.index:
        w[m] = alpha * sk.get(m, 0) + (1 - alpha) * prior[m] if m in sk else (1 - alpha) * prior[m]
    w /= w.sum()
    return {"pesos": w.to_dict(), "mae": mae, "n": int(n)}


# ---------------------------------------------------------------- blend
def blend(models: dict, weights: dict, hours: pd.DatetimeIndex):
    """models: {nombre: DataFrame con 'valid'}. Promedio ponderado por hora,
    ignorando modelos que no cubren esa hora."""
    out = pd.DataFrame({"valid": hours})
    stacks = {}
    for m, df in models.items():
        stacks[m] = df.set_index("valid").reindex(hours)
    for v in BLEND_VARS + ["wdir"]:
        vals = pd.DataFrame({m: s[v].values for m, s in stacks.items() if v in s}, index=hours)
        for m in vals:
            out[f"{v}_{m}"] = vals[m].values
        if v == "wdir":
            continue
        w = pd.Series({m: weights.get(m, 0) for m in vals.columns})
        mask = vals.notna()
        ww = mask.mul(w, axis=1)
        tot = ww.sum(axis=1).replace(0, np.nan)
        out[f"raw_{v}"] = (vals.fillna(0) * ww).sum(axis=1).values / tot.values
    # dirección: promedio vectorial pesado por velocidad
    u = np.zeros(len(hours)); vv = np.zeros(len(hours)); tw = np.zeros(len(hours))
    for m, s in stacks.items():
        if "wdir" not in s:
            continue
        spd, d = s["wspd"].values, np.radians(s["wdir"].values)
        ok = ~(np.isnan(spd) | np.isnan(d))
        wm = weights.get(m, 0)
        u[ok] += wm * spd[ok] * np.sin(d[ok]); vv[ok] += wm * spd[ok] * np.cos(d[ok]); tw[ok] += wm
    with np.errstate(invalid="ignore"):
        out["raw_wdir"] = np.where(tw > 0, (np.degrees(np.arctan2(u, vv)) + 360) % 360, np.nan)
    tcols = [f"t2m_{m}" for m in models if f"t2m_{m}" in out]
    out["spread_t2m"] = out[tcols].std(axis=1, ddof=0) if len(tcols) > 1 else 0.0
    out["n_models"] = out[tcols].notna().sum(axis=1)
    return out


# ---------------------------------------------------------------- asimilación
def nudge(hourly, obs, issue):
    """Arrastra el error actual (obs - pronóstico) y lo hace decaer con el plazo."""
    recent = obs[(obs["time"] <= issue) & (obs["time"] >= issue - timedelta(hours=2))]
    info = {}
    if recent.empty:
        return hourly, info
    last = recent.sort_values("time").iloc[-1]
    row = hourly[hourly["valid"] == last["time"]]
    if row.empty:
        return hourly, info
    dt_h = (hourly["valid"] - last["time"]).dt.total_seconds() / 3600
    for var, tau in config.NUDGE_TAU_H.items():
        o, f = last.get(var), row[var].iloc[0]
        if pd.isna(o) or pd.isna(f):
            continue
        err = float(o - f)
        decay = np.where(dt_h >= 0, np.exp(-dt_h / tau), 0)
        hourly[var] = hourly[var] + err * decay
        info[var] = round(err, 1)
    hourly["wspd"] = hourly["wspd"].clip(lower=0)
    hourly["td2m"] = np.minimum(hourly["td2m"], hourly["t2m"])
    return hourly, info


# ---------------------------------------------------------------- lluvia
def precip_probability(hourly, ens: pd.DataFrame | None, weights):
    thr = config.RAIN_HOURLY_MM
    det_cols = [f"precip_{m}" for m in DET_MODELS if f"precip_{m}" in hourly]
    if det_cols:
        w = np.array([weights.get(c.split("_", 1)[1], 0) for c in det_cols])
        P = hourly[det_cols].values
        ok = ~np.isnan(P)
        wet = (np.nan_to_num(P) >= thr) & ok
        tot = (ok * w).sum(axis=1)
        det = np.where(tot > 0, (wet * w).sum(axis=1) / np.where(tot > 0, tot, 1), np.nan)
    else:
        det = np.full(len(hourly), np.nan)
    det = pd.Series(det).rolling(3, center=True, min_periods=1).max().values
    ensf = np.full(len(hourly), np.nan)
    if ens is not None and not ens.empty:
        e = ens.pivot_table(index="valid", columns="member", values="precip")
        e = e.reindex(hourly["valid"])
        frac = (e >= thr).sum(axis=1) / e.notna().sum(axis=1).replace(0, np.nan)
        ensf = frac.rolling(3, center=True, min_periods=1).max().values
    pop = np.where(np.isnan(ensf), det, np.where(np.isnan(det), ensf, 0.6 * ensf + 0.4 * det))
    return np.round(np.nan_to_num(pop) * 100 / 5) * 5


def condition(r, is_day):
    pop, pr, t = r["pop"], r["precip"], r["t2m"]
    tcc = r["tcc"] if not pd.isna(r["tcc"]) else (85 if pop >= 50 else 40)
    cape = r.get("cape", np.nan)
    if pop >= 50 and pr >= config.RAIN_HOURLY_MM:
        if not pd.isna(cape) and cape >= 800:
            return "tormenta"
        if t <= 1.0:
            return "nieve"
        if pr >= 4:
            return "lluvia_fuerte"
        return "lluvia" if pr >= 1 else "llovizna"
    if pop >= 30:
        return "chaparrones"
    if tcc < 20:
        return "despejado"
    if tcc < 45:
        return "poco_nuboso"
    if tcc < 80:
        return "parcial"
    return "nublado"


# ---------------------------------------------------------------- diario
def daily(hourly, ens, obs, issue, weights, L=None):
    L = L or config.LOCATIONS["bb"]
    hl = hourly.copy()
    hl["date"] = hl["valid"].dt.tz_convert(config.TZ).dt.date
    days = []
    today = issue.astimezone(config.TZ).date()
    ens_day = None
    if ens is not None and not ens.empty:
        e = ens.copy()
        e["date"] = e["valid"].dt.tz_convert(config.TZ).dt.date
        e = e[e["valid"] > issue]
        ens_day = e.groupby(["date", "member"])["precip"].sum().unstack()
    for date, g in hl.groupby("date"):
        if len(g) < 18 and date != today:  # sólo días completos
            continue
        tmax, tmin = g["t2m"].max(), g["t2m"].min()
        if date == today and not obs.empty:  # lo que ya pasó hoy también cuenta
            o = obs[obs["time"].dt.tz_convert(config.TZ).dt.date == date]
            if len(o):
                tmax, tmin = max(tmax, o["t2m"].max()), min(tmin, o["t2m"].min())
        rain = float(g["precip"].sum())
        det_cols = [f"precip_{m}" for m in DET_MODELS if f"precip_{m}" in g]
        det_sums = g[det_cols].sum(min_count=1) if det_cols else pd.Series(dtype=float)
        det_sums = det_sums.dropna()
        det_frac = float(np.mean(det_sums >= config.RAIN_DAILY_MM)) if len(det_sums) else np.nan
        ens_frac, p90 = np.nan, np.nan
        if ens_day is not None and date in ens_day.index:
            row = ens_day.loc[date].dropna()
            if len(row):
                ens_frac = float((row >= config.RAIN_DAILY_MM).mean())
                p90 = float(np.percentile(row, 90))
        if np.isnan(ens_frac):
            pop = det_frac if not np.isnan(det_frac) else g["pop"].max() / 100
        elif np.isnan(det_frac):
            pop = ens_frac
        else:
            pop = 0.6 * ens_frac + 0.4 * det_frac
        pop = int(round(pop * 100 / 5) * 5)
        day_hours = g[g["is_day"]]
        conds = (day_hours if len(day_hours) else g)["cond"]
        worst = max(conds, key=SEVERITY.index)
        if pop >= 50 and SEVERITY.index(worst) >= SEVERITY.index("llovizna"):
            cond = worst
        elif pop >= 30:
            cond = "chaparrones"
        else:
            mean_tcc = (day_hours if len(day_hours) else g)["tcc"].mean()
            cond = condition({"pop": 0, "precip": 0, "t2m": 20,
                              "tcc": mean_tcc if not pd.isna(mean_tcc) else 40}, True)
        imax = g["wspd"].idxmax()
        rise, sset = sun.sunrise_sunset(date, L["lat"], L["lon"])
        days.append({
            "fecha": date.isoformat(), "tmax": round(float(tmax)), "tmin": round(float(tmin)),
            "lluvia_mm": round(rain, 1), "lluvia_p90_mm": None if np.isnan(p90) else round(p90, 1),
            "prob_lluvia": pop, "cond": cond, "cond_txt": COND[cond][0],
            "viento_max": round(float(g["wspd"].max())),
            "rafaga_max": None if g["gust"].isna().all() else round(float(g["gust"].max())),
            "viento_dir": wind_name(g.loc[imax, "wdir"]),
            "sol_sale": rise.astimezone(config.TZ).strftime("%H:%M"),
            "sol_pone": sset.astimezone(config.TZ).strftime("%H:%M"),
            "horas": int(len(g)),
        })
    return days


# ---------------------------------------------------------------- verificación
def add_marine(fut, loc, now):
    """Suma temperatura del agua y olas (sólo localidades con playa)."""
    fut = fut.copy()
    for key, cols in ((f"mar@{loc}", ["sst"]), (f"olas@{loc}", ["olas", "periodo", "dir_olas"])):
        _, df = store.latest_run(key, now, max_age_h=48)
        if df is None:
            continue
        d = df.set_index("valid")[[c for c in cols if c in df]].sort_index()
        d = d[~d.index.duplicated()]
        idx = d.index.union(pd.DatetimeIndex(fut["valid"]))
        d = d.reindex(idx).interpolate(method="time", limit_area="inside")
        for c in d.columns:
            fut[c] = d[c].reindex(pd.DatetimeIndex(fut["valid"])).values
    return fut


BANDAS_PROB = [(0, 10, "0 a 10%"), (10, 30, "10 a 30%"), (30, 50, "30 a 50%"),
               (50, 70, "50 a 70%"), (70, 101, "70% o más")]


def lluvia_horaria(issued, obs, since):
    """Compara, hora por hora, la probabilidad que dije con si llovió o no en esa hora.
    Para no contar la misma hora muchas veces, en cada plazo uso el promedio de lo que dije."""
    if "pop" not in issued:
        return None
    dl = issued[issued["valid"] >= since].merge(
        obs[["time", "rain"]].rename(columns={"time": "valid", "rain": "obs_rain"}), on="valid")
    dl = dl.dropna(subset=["obs_rain", "pop"])
    if dl.empty:
        return None
    res = {"horas": 0, "horas_lluvia": 0, "calibracion": [], "por_plazo": []}
    # calibración: lo dicho entre 1 y 24 h antes
    c = dl[dl["lead_h"].between(1, 24)].groupby("valid").agg(pop=("pop", "mean"), llovio=("obs_rain", "max"))
    res["horas"], res["horas_lluvia"] = int(len(c)), int((c["llovio"] > 0).sum())
    for a, b, nombre in BANDAS_PROB:
        sub = c[(c["pop"] >= a) & (c["pop"] < b)]
        if len(sub) >= 5:
            res["calibracion"].append({"rango": nombre, "horas": int(len(sub)),
                                       "llovio_pct": int(round(100 * (sub["llovio"] > 0).mean()))})
    for a, b, nombre in [(0, 24, "1 día"), (24, 48, "2 días"), (48, 72, "3 días"),
                         (72, 120, "4 y 5 días"), (120, 240, "6 a 10 días")]:
        g = dl[(dl["lead_h"] > a) & (dl["lead_h"] <= b)].groupby("valid").agg(
            pop=("pop", "mean"), llovio=("obs_rain", "max"))
        if len(g) < 48:
            continue
        lluvia = g[g["llovio"] > 0]
        avisos = g[g["pop"] >= 50]
        res["por_plazo"].append({
            "plazo": nombre, "horas": int(len(g)), "horas_lluvia": int(len(lluvia)),
            # de las horas en que llovió, ¿en cuántas había dicho 30% o más?
            "anticipadas": int(round(100 * (lluvia["pop"] >= 30).mean())) if len(lluvia) else None,
            # de las horas en que dije 50% o más, ¿en cuántas llovió?
            "avisos": int(len(avisos)),
            "avisos_ok": int(round(100 * (avisos["llovio"] > 0).mean())) if len(avisos) else None})
    return res


def scoreboard(issued, obs, now):
    out = {"dias": config.SKILL_WINDOW_DAYS, "mae_temp": {}, "n": 0, "ayer": None,
           "por_plazo": [], "lluvia_horas": None}
    if issued.empty or obs.empty:
        return out
    since = now - pd.Timedelta(days=config.SKILL_WINDOW_DAYS)
    d = issued[(issued["valid"] >= since) & issued["lead_h"].between(1, 48)]
    d = d.merge(obs[["time", "t2m", "rain"]].rename(
        columns={"time": "valid", "t2m": "obs", "rain": "obs_rain"}), on="valid")
    if d.empty:
        return out
    out["n"] = int(d["obs"].notna().sum())
    cols = {"mio": "t2m", **{m: f"t2m_{m}" for m in DET_MODELS}}
    for k, c in cols.items():
        if c in d:
            e = (d[c] - d["obs"]).dropna()
            if len(e) >= 24:
                out["mae_temp"][k] = round(float(e.abs().mean()), 2)
    # error por plazo de anticipación: ¿cuánto empeora con los días?
    dp = issued[issued["valid"] >= since].merge(
        obs[["time", "t2m"]].rename(columns={"time": "valid", "t2m": "obs"}), on="valid")
    for a, b, nombre in config.PLAZOS:
        sub = dp[dp["lead_h"].between(a, b)]
        fila = {"plazo": nombre, "n": int(sub["obs"].notna().sum())}
        for k, c in cols.items():
            if c in sub:
                e = (sub[c] - sub["obs"]).dropna()
                fila[k] = round(float(e.abs().mean()), 1) if len(e) >= 12 else None
        if fila["n"] >= 12:
            out["por_plazo"].append(fila)
    # lluvia hora por hora: a tal hora dije X%, ¿llovió a esa hora? (la estación reporta lluvia cada hora)
    out["lluvia_horas"] = lluvia_horaria(issued, obs, since)
    # ayer: lo que dije la noche anterior vs lo que pasó
    yday = (now.astimezone(config.TZ) - timedelta(days=1)).date()
    start = pd.Timestamp(yday, tz=config.TZ).tz_convert("UTC")
    iss = issued[(issued["issued"] <= start - pd.Timedelta(hours=3))]
    if not iss.empty:
        last_iss = iss["issued"].max()
        f = iss[(iss["issued"] == last_iss) &
                (iss["valid"].dt.tz_convert(config.TZ).dt.date == yday)]
        o = obs[obs["time"].dt.tz_convert(config.TZ).dt.date == yday]
        if len(f) >= 18 and len(o) >= 18:
            out["ayer"] = {"fecha": yday.isoformat(),
                           "dije_max": round(float(f["t2m"].max())), "fue_max": round(float(o["t2m"].max())),
                           "dije_min": round(float(f["t2m"].min())), "fue_min": round(float(o["t2m"].min())),
                           "dije_lluvia": int(f["pop"].max()) if "pop" in f else None,
                           "llovio": bool((o["rain"] > 0).any())}
            if "pop" in f:
                fh = f.assign(hl=f["valid"].dt.tz_convert(config.TZ).dt.hour).groupby("hl")["pop"].mean()
                oh = o.dropna(subset=["rain"]).assign(hl=o["time"].dt.tz_convert(config.TZ).dt.hour).groupby("hl")["rain"].max()
                horas = [int(hh) for hh, r in oh.items() if r > 0]
                out["ayer"]["horas_lluvia"] = horas
                out["ayer"]["prob_en_esas_horas"] = (int(round(fh.reindex(horas).mean()))
                                                    if horas and fh.reindex(horas).notna().any() else None)
    return out


# ---------------------------------------------------------------- texto
def discussion(now_block, days, hourly):
    """Un párrafo corto, como lo diría un pronosticador de acá."""
    lines = []
    if days:
        d0 = days[0]
        txt = f"Hoy, máxima de {d0['tmax']}° y mínima de {d0['tmin']}°"
        if d0["prob_lluvia"] >= 50:
            txt += f", con {d0['prob_lluvia']}% de chances de lluvia"
        if d0["viento_max"] >= 35:
            txt += f" y viento del {d0['viento_dir']} fuerte"
            if d0.get("rafaga_max"):
                txt += f" (ráfagas de hasta {d0['rafaga_max']} km/h)"
        lines.append(txt + ".")
    for d in days[1:3]:
        wd = pd.Timestamp(d["fecha"]).day_name(locale=None)
        name = {"Monday": "El lunes", "Tuesday": "El martes", "Wednesday": "El miércoles",
                "Thursday": "El jueves", "Friday": "El viernes", "Saturday": "El sábado",
                "Sunday": "El domingo"}[wd]
        if d is days[1]:
            name = "Mañana"
        bit = f"{name}: {d['cond_txt'].lower()}, entre {d['tmin']}° y {d['tmax']}°"
        if d["prob_lluvia"] >= 30:
            bit += f", lluvia {d['prob_lluvia']}%"
            if d["lluvia_mm"] >= 1:
                hi = d.get("lluvia_p90_mm") or d["lluvia_mm"]
                bit += f" (unos {d['lluvia_mm']:.0f} mm, podría llegar a {max(hi, d['lluvia_mm']):.0f})"
        lines.append(bit + ".")
    sp = hourly["spread_t2m"].head(48).mean()
    if not pd.isna(sp):
        if sp < 1.2:
            lines.append("Los modelos vienen bastante de acuerdo: confianza alta.")
        elif sp > 2.5:
            lines.append("Los modelos no se ponen de acuerdo, así que hay que mirarlo de nuevo en unas horas.")
    return " ".join(lines)


# ---------------------------------------------------------------- principal
def build(now, obs, loc="bb"):
    L = config.LOCATIONS[loc]
    issue = floor_hour(now)
    start = issue - timedelta(hours=3)
    hours = pd.date_range(start, issue + timedelta(hours=config.HORIZON_H), freq="h", tz="UTC")

    models, used = {}, {}
    for m in DET_MODELS:
        init, df = store.latest_run(config.model_key(m, loc), now)
        if df is not None:
            models[m] = df
            used[m] = init.strftime("%Y-%m-%d %HZ")
    if not models:
        raise RuntimeError("No hay ninguna corrida de modelo reciente para pronosticar")
    ens_init, ens = store.latest_run(config.model_key("gefs", loc), now)
    if ens is not None:
        used["gefs"] = ens_init.strftime("%Y-%m-%d %HZ")

    since = now - pd.Timedelta(days=60)
    issued = store.load_issued(since, loc)
    sk = skill_weights(issued, obs, now)
    weights = {m: sk["pesos"].get(m, 0) for m in models}
    tot = sum(weights.values()) or 1
    weights = {m: w / tot for m, w in weights.items()}

    h = blend(models, weights, hours)
    h["lead_h"] = ((h["valid"] - issue).dt.total_seconds() / 3600).astype(int)
    pairs = make_pairs(issued, obs)
    h, corr_info = correct(h, pairs, now)
    h, nudge_info = nudge(h, obs, issue)

    h["precip"] = h["raw_precip"].fillna(0).clip(lower=0)
    h["tcc"], h["cape"], h["mslp"] = h["raw_tcc"], h["raw_cape"], h["raw_mslp"]
    h["wdir"] = h["raw_wdir"]
    ratio = (h["raw_gust"] / h["raw_wspd"].replace(0, np.nan)).clip(1.2, 2.5)
    h["gust"] = np.where(h["raw_gust"].notna(), h["wspd"] * ratio.fillna(1.5), np.nan)
    h["pop"] = precip_probability(h, ens, weights)
    h["rh"] = rh_from_t_td(h["t2m"], h["td2m"]).clip(0, 100)
    h["feels"] = apparent_temp(h["t2m"], h["rh"], h["wspd"])
    base_err = 0.9 + 0.02 * h["lead_h"].clip(lower=0)
    sigma = np.sqrt(h["spread_t2m"].fillna(0) ** 2 + base_err ** 2)
    h["t_lo"], h["t_hi"] = h["t2m"] - 1.28 * sigma, h["t2m"] + 1.28 * sigma
    h["is_day"] = [sun.elevation(t.to_pydatetime(), L["lat"], L["lon"]) > -0.83 for t in h["valid"]]
    h["cond"] = [condition(r, d) for r, d in zip(h.to_dict("records"), h["is_day"])]

    fut = h[(h["valid"] >= issue) & h["t2m"].notna()].reset_index(drop=True)
    store.archive_issued(issue, fut[[c for c in fut.columns
                                     if c not in ("lead_bin", "hour_blk", "is_day", "cond")
                                     and not c.startswith(("h_", "d_", "wd_"))]], loc)

    # observación actual
    last_obs = None
    if not obs.empty:
        o = obs[obs["time"] <= now].sort_values("time")
        if len(o):
            r = o.iloc[-1]
            last_obs = {"hora": r["time"].astimezone(config.TZ).strftime("%H:%M"),
                        "hace_min": int((now - r["time"]).total_seconds() // 60),
                        "temp": None if pd.isna(r["t2m"]) else round(float(r["t2m"]), 1),
                        "hum": None if pd.isna(r["rh"]) else round(float(r["rh"])),
                        "viento": None if pd.isna(r["wspd"]) else round(float(r["wspd"])),
                        "viento_dir": wind_name(r["wdir"]) if not pd.isna(r["wdir"]) else None,
                        "rafaga": None if pd.isna(r.get("gust")) else round(float(r["gust"])),
                        "presion": None if pd.isna(r.get("mslp")) else round(float(r["mslp"])),
                        "fenomeno": r.get("wx") if isinstance(r.get("wx"), str) else "",
                        "fuente": r["source"]}

    days = daily(fut, ens, obs, issue, weights, L)
    # comparación con el clima histórico de la misma época (ERA5 1991-2025)
    try:
        from . import clima
        for k, d in enumerate(days):
            c = clima.comparar(loc, d["fecha"], d.get("tmax"), d.get("tmin"), d.get("viento_max"), d.get("prob_lluvia"))
            if c:
                d["clima"] = c
            d["extendido"] = k >= 5
    except Exception as e:
        print(f"[clima] no pude comparar: {e}", flush=True)
    fut = add_marine(fut, loc, now)
    from .sources import alertas as _alertas, reportes as _reportes
    rep = _reportes.cargar(loc)
    from . import mareas as _mareas
    marea = _mareas.cargar(loc) if L.get("playa") else None
    acts = actividades.build(fut, days, L, loc, rep, marea)
    planes = actividades.build_planes(fut, L)
    avisos = _alertas.cargar().get(loc, [])

    def rnd(x, n=0):
        return None if pd.isna(x) else (round(float(x), n) if n else int(round(float(x))))

    hourly_out = [{
        "t": r["valid"].strftime("%Y-%m-%dT%H:%MZ"),
        "hora": r["valid"].astimezone(config.TZ).strftime("%H"),
        "temp": rnd(r["t2m"], 1), "t_lo": rnd(r["t_lo"], 1), "t_hi": rnd(r["t_hi"], 1),
        "sens": rnd(r["feels"]), "rocio": rnd(r["td2m"]), "hum": rnd(r["rh"]),
        "viento": rnd(r["wspd"]), "rafaga": rnd(r["gust"]), "dir": rnd(r["wdir"]),
        "dir_txt": wind_name(r["wdir"]), "lluvia": rnd(r["precip"], 1), "prob": int(r["pop"]),
        "nubes": rnd(r["tcc"]), "presion": rnd(r["mslp"]),
        "cond": r["cond"], "dia": bool(r["is_day"]),
    } for _, r in fut.iterrows()]

    if marea:   # cuánta playa hay en cada hora (Monte Hermoso)
        from . import actividades as _act
        _act.MAREAS = marea
        for h in hourly_out:
            p = _act.playa_en(pd.Timestamp(h["t"]))
            if p:
                h["playa"] = p
    now_block = hourly_out[0] if hourly_out else None
    sb = scoreboard(issued, obs, now)
    return {
        "lugar": L["nombre"], "loc": loc, "lat": L["lat"], "lon": L["lon"],
        "localidades": [{"id": k, "nombre": v["nombre"], "json": v["json"]} for k, v in config.LOCATIONS.items()],
        "emitido": issue.strftime("%Y-%m-%dT%H:%MZ"),
        "emitido_local": issue.astimezone(config.TZ).strftime("%d/%m %H:%M"),
        "generado": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observacion": last_obs,
        "ahora": now_block,
        "texto": discussion(now_block, days, fut),
        "dias": days,
        "horas": hourly_out,
        "metodo": {
            "modelos": [{"id": m, "nombre": config.MODEL_LABELS[m], "corrida": used[m],
                         "peso": round(weights.get(m, 0), 3) if m in weights else None,
                         "mae_temp": round(sk["mae"][m], 2) if m in sk["mae"] else None}
                        for m in used],
            "correccion": corr_info,
            "asimilacion": nudge_info,
            "pares_verificados": sk["n"],
        },
        "verificacion": sb,
        "actividades": acts,
        "planes": planes,
        "alertas": avisos,
        "mareas_fuente": marea["fuente"] if marea else None,
        "aguavivas_reportes": {"ultimas_24h": sum(1 for r in rep if now - r["hora"] <= timedelta(hours=24))},
        "condiciones": {k: v[0] for k, v in COND.items()},
    }
