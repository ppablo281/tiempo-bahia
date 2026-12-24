"""Utilidades compartidas: lectura de GRIB en un punto, desacumular lluvia,
pasar todo a serie horaria y termodinámica básica."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import config

COLUMNS = ["t2m", "td2m", "rh", "wspd", "gust", "wdir", "precip", "tcc", "cape", "mslp"]
MARINE = ["sst", "olas", "periodo", "dir_olas"]


# ---------------------------------------------------------------- HTTP
_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT


def http_get(url, *, headers=None, retries=3, pause=2.0, ok404=False):
    """GET con reintentos. Devuelve bytes, o None si 404 y ok404."""
    last = None
    for i in range(retries):
        try:
            r = _session.get(url, headers=headers, timeout=config.HTTP_TIMEOUT)
            if r.status_code == 404 and ok404:
                return None
            if r.status_code in (200, 206):
                return r.content
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:  # red caída, timeout...
            last = str(e)
        time.sleep(pause * (i + 1))
    raise RuntimeError(f"No pude bajar {url}: {last}")


# ---------------------------------------------------------------- GRIB
def all_points():
    """Todos los puntos a extraer: {nombre: (lat, lon)}. 'mh_mar' es el mar de Monte Hermoso."""
    pts = {}
    for k, L in config.LOCATIONS.items():
        pts[k] = (L["lat"], L["lon"])
        if L.get("mar"):
            pts[f"{k}_mar"] = L["mar"]
    return pts


def grib_points(path, points):
    """Lee todos los mensajes de un GRIB y devuelve, para cada punto pedido, el
    valor del punto de grilla más cercano con sus metadatos: {punto: [msg, ...]}."""
    import eccodes

    out = {k: [] for k in points}
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                def g(key, default=None):
                    try:
                        return eccodes.codes_get(gid, key)
                    except Exception:
                        return default

                meta = {
                    "shortName": g("shortName"),
                    "typeOfLevel": g("typeOfLevel"),
                    "level": g("level"),
                    "startStep": int(g("startStep", 0) or 0),
                    "endStep": int(g("endStep", 0) or 0),
                    "stepType": g("stepType"),
                    "number": int(g("number", 0) or 0),
                }
                for k, (la, lo) in points.items():
                    near = eccodes.codes_grib_find_nearest(gid, la, lo, npoints=4)
                    # en el mar puede tocar un punto de tierra sin dato: usar el más cercano válido
                    vals = [n for n in sorted(near, key=lambda n: n["distance"])
                            if n["value"] is not None and abs(n["value"]) < 9e20]
                    if vals:
                        out[k].append({**meta, "value": float(vals[0]["value"])})
            finally:
                eccodes.codes_release(gid)
    return out


def grib_point_messages(path, lat=config.LAT, lon=config.LON):
    return grib_points(path, {"p": (lat, lon)})["p"]


# ---------------------------------------------------------------- series
def deaccumulate(records):
    """records: lista de (start, end, valor) de lluvia acumulada en [start, end].
    Funciona tanto si acumula desde 0 (ECMWF) como si usa baldes que se
    reinician (GFS). Devuelve lista de (t0, t1, mm) contiguos."""
    acc = {0: 0.0}
    pending = sorted(records, key=lambda r: (r[1], r[0]))
    progress = True
    while pending and progress:
        progress = False
        rest = []
        for s, e, v in pending:
            if s in acc:
                acc[e] = acc[s] + max(v, 0.0)
                progress = True
            else:
                rest.append((s, e, v))
        pending = rest
    ends = sorted(acc)
    out = []
    for a, b in zip(ends[:-1], ends[1:]):
        out.append((a, b, max(acc[b] - acc[a], 0.0)))
    return out


def to_hourly(init: datetime, inst: dict, precip_intervals, horizon=config.HORIZON_H):
    """inst: {var: {step_h: valor}} instantáneos; precip_intervals: [(t0,t1,mm)].
    Devuelve DataFrame horario indexado por 'valid' (UTC) con lead_h."""
    steps = list(range(0, horizon + 1))
    df = pd.DataFrame(index=steps)
    for var, series in inst.items():
        if not series:
            continue
        s = pd.Series(series).sort_index()
        s = s[~s.index.duplicated()]
        full = s.reindex(sorted(set(s.index) | set(steps))).interpolate(
            method="index", limit_area="inside")
        df[var] = full.reindex(steps)
    if precip_intervals:
        pr = pd.Series(np.nan, index=steps)
        for t0, t1, mm in precip_intervals:
            n = max(t1 - t0, 1)
            for h in range(t0 + 1, t1 + 1):
                if h in pr.index:
                    pr[h] = mm / n
        df["precip"] = pr
    df["lead_h"] = df.index
    df["valid"] = [init + timedelta(hours=int(h)) for h in df.index]
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    extra = [c for c in MARINE if c in df and df[c].notna().any()]
    key = "t2m" if df["t2m"].notna().any() else (extra[0] if extra else "t2m")
    df = df.dropna(subset=[key], how="all")
    return df[["valid", "lead_h"] + COLUMNS + extra].reset_index(drop=True)


def messages_to_frames(msgs, init, tp_to_mm=1.0, horizon=config.HORIZON_H):
    """Convierte mensajes GRIB puntuales en un DataFrame horario por miembro."""
    by_member = defaultdict(list)
    for m in msgs:
        by_member[m["number"]].append(m)
    frames = {}
    for member, ms in by_member.items():
        inst = defaultdict(dict)
        u, v = {}, {}
        tp = []
        for m in ms:
            sn, step, val = m["shortName"], m["endStep"], m["value"]
            if sn == "2t":
                inst["t2m"][step] = val - 273.15
            elif sn == "2d":
                inst["td2m"][step] = val - 273.15
            elif sn == "10u":
                u[step] = val
            elif sn == "10v":
                v[step] = val
            elif sn in ("gust", "i10fg", "10fg"):
                inst["gust"][step] = val * 3.6
            elif sn == "tcc":
                inst["tcc"][step] = val
            elif sn in ("cape", "mucape"):
                inst["cape"][step] = val
            elif sn in ("msl", "prmsl"):
                inst["mslp"][step] = val / 100
            elif sn in ("t", "skt") and m.get("typeOfLevel") == "surface":
                inst["sst"][step] = val - 273.15
            elif sn in ("swh", "htsgw"):
                inst["olas"][step] = val
            elif sn in ("perpw", "mwp", "pp1d"):
                inst["periodo"][step] = val
            elif sn in ("dirpw", "mwd"):
                inst["dir_olas"][step] = val
            elif sn == "tp":
                tp.append((m["startStep"], step, val * tp_to_mm))
        if inst.get("tcc") and max(inst["tcc"].values()) <= 1.0001:
            inst["tcc"] = {k: x * 100 for k, x in inst["tcc"].items()}
        for step in sorted(set(u) & set(v)):
            # interpolamos u y v (no la dirección) para no romper el giro del viento
            inst["u10"][step] = u[step]
            inst["v10"][step] = v[step]
        if not inst.get("t2m") and not inst.get("olas"):
            continue
        df = to_hourly(init, {k: d for k, d in inst.items()}, deaccumulate(tp) if tp else [], horizon)
        # to_hourly sólo conserva COLUMNS: recalculamos viento desde u/v
        uu = pd.Series(inst.get("u10", {})).sort_index()
        vv = pd.Series(inst.get("v10", {})).sort_index()
        if len(uu):
            steps = df["lead_h"].values
            ui = np.interp(steps, uu.index.values, uu.values, left=np.nan, right=np.nan)
            vi = np.interp(steps, vv.index.values, vv.values, left=np.nan, right=np.nan)
            df["wspd"] = np.hypot(ui, vi) * 3.6
            df["wdir"] = (np.degrees(np.arctan2(-ui, -vi)) + 360) % 360
        if df["td2m"].notna().any():
            df["rh"] = rh_from_t_td(df["t2m"], df["td2m"]).clip(0, 100)
        frames[member] = df
    return frames


# ---------------------------------------------------------------- termo
def rh_from_t_td(t, td):
    a, b = 17.625, 243.04
    return 100 * np.exp(a * td / (b + td)) / np.exp(a * t / (b + t))


def td_from_t_rh(t, rh):
    a, b = 17.625, 243.04
    rh = np.clip(rh, 1, 100)
    g = np.log(rh / 100) + a * t / (b + t)
    return b * g / (a - g)


def wind_from_uv(u, v):
    spd = math.hypot(u, v)
    wdir = (math.degrees(math.atan2(-u, -v)) + 360) % 360
    return spd, wdir


def apparent_temp(t, rh, wspd_kmh):
    """Sensación térmica (Steadman, versión del Bureau of Meteorology)."""
    e = rh / 100 * 6.105 * np.exp(17.27 * t / (237.7 + t))
    ws = wspd_kmh / 3.6
    return t + 0.33 * e - 0.70 * ws - 4.00


def utcnow():
    return datetime.now(timezone.utc)


def floor_hour(dt):
    return dt.replace(minute=0, second=0, microsecond=0)
