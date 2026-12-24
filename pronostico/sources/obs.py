"""Observaciones reales de la estación Bahía Blanca Aero.

1) METAR de SAZB (reporte aeronáutico horario, oficial y en tiempo real)
   vía la API pública de aviationweather.gov.
2) Respaldo: archivo horario de datos abiertos del SMN.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .. import config
from ..common import http_get, rh_from_t_td, td_from_t_rh

METAR_URL = "https://aviationweather.gov/api/data/metar?ids={icao}&format=json&hours={hours}"
SMN_URL = "https://ssl.smn.gob.ar/dpd/descarga_opendata.php?file=observaciones/datohorario{d}.txt"
OBS_COLS = ["time", "t2m", "td2m", "rh", "wspd", "gust", "wdir", "mslp", "rain", "wx", "source"]

RAIN_CODES = ("RA", "DZ", "SH", "TS", "SN", "GR", "GS", "PL", "UP")


def fetch_metar(hours=48):
    raw = http_get(METAR_URL.format(icao=config.STATION_ICAO, hours=hours))
    rows = []
    for m in json.loads(raw):
        t = datetime.fromtimestamp(m["obsTime"], tz=timezone.utc)
        temp, dew = m.get("temp"), m.get("dewp")
        wx = (m.get("wxString") or "").strip()
        kt = m.get("wspd")
        rows.append({
            "time": (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0),
            "t2m": temp, "td2m": dew,
            "rh": float(rh_from_t_td(temp, dew)) if temp is not None and dew is not None else np.nan,
            "wspd": kt * 1.852 if isinstance(kt, (int, float)) else np.nan,
            "gust": m["wgst"] * 1.852 if m.get("wgst") else np.nan,
            "wdir": m["wdir"] if isinstance(m.get("wdir"), (int, float)) else np.nan,
            "mslp": m.get("slp") or m.get("altim"),
            "rain": 1.0 if any(c in wx for c in RAIN_CODES) else 0.0,
            "wx": wx, "source": "METAR",
        })
    return pd.DataFrame(rows, columns=OBS_COLS)


def parse_smn_hourly(text, station=config.SMN_STATION_NAME):
    """Formato: FECHA HORA TEMP HUM PNM DD FF NOMBRE (ancho fijo, latin-1)."""
    rows = []
    for line in text.splitlines():
        if station not in line.upper():
            continue
        p = line.split()
        try:
            fecha, hora = p[0], int(p[1])
            temp, hum, pnm, dd, ff = (float(x) if x not in ("", "-") else np.nan for x in p[2:7])
        except (ValueError, IndexError):
            continue
        local = datetime.strptime(fecha, "%d%m%Y").replace(tzinfo=config.TZ) + timedelta(hours=hora)
        rows.append({"time": local.astimezone(timezone.utc), "t2m": temp, "rh": hum,
                     "td2m": float(td_from_t_rh(temp, hum)), "mslp": pnm, "wdir": dd,
                     "wspd": ff, "gust": np.nan, "rain": np.nan, "wx": "", "source": "SMN"})
    return pd.DataFrame(rows, columns=OBS_COLS)


def fetch_smn(days=2):
    frames = []
    today = datetime.now(config.TZ).date()
    for i in range(days):
        d = (today - timedelta(days=i)).strftime("%Y%m%d")
        raw = http_get(SMN_URL.format(d=d), ok404=True)
        if raw:
            frames.append(parse_smn_hourly(raw.decode("latin-1", "replace")))
    return pd.concat(frames) if frames else pd.DataFrame(columns=OBS_COLS)


def update_obs_store():
    """Agrega las observaciones nuevas a data/obs.csv (METAR tiene prioridad)."""
    new = []
    for fn in (fetch_metar, fetch_smn):
        try:
            new.append(fn())
        except Exception as e:
            print(f"[obs] {fn.__name__} falló: {e}")
    old = load_obs()
    allobs = pd.concat([old] + new, ignore_index=True) if new else old
    if allobs.empty:
        return allobs
    allobs["time"] = pd.to_datetime(allobs["time"], utc=True)
    allobs["prio"] = allobs["source"].map({"METAR": 0, "SMN": 1}).fillna(2)
    allobs = (allobs.sort_values(["time", "prio"]).drop_duplicates("time")
              .drop(columns="prio").sort_values("time"))
    config.OBS_CSV.parent.mkdir(parents=True, exist_ok=True)
    allobs.to_csv(config.OBS_CSV, index=False)
    return allobs


def load_obs():
    if not config.OBS_CSV.exists():
        return pd.DataFrame(columns=OBS_COLS)
    df = pd.read_csv(config.OBS_CSV)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def empty():
    df = pd.DataFrame(columns=OBS_COLS)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df
