"""Clima histórico (reanálisis ERA5 de Copernicus/ECMWF, 1991-2025) para comparar
cada día del pronóstico con lo que pasó en esa misma época del año.

Se baja una sola vez por lugar (vía el archivo histórico de Open-Meteo, que sirve
ERA5 sin necesidad de cuenta) y se guarda en data/clima_{lugar}.json.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import requests

from . import config

URL = "https://archive-api.open-meteo.com/v1/archive"
DESDE, HASTA = "1991-01-01", "2025-12-31"
VENTANA = 7          # días antes y después de la fecha que se comparan
VARS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max"]


def _ruta(loc):
    return config.DATA / f"clima_{loc}.json"


def hace_falta(loc):
    return not _ruta(loc).exists()


def bajar(loc):
    L = config.LOCATIONS[loc]
    r = requests.get(URL, params={
        "latitude": L["lat"], "longitude": L["lon"], "start_date": DESDE, "end_date": HASTA,
        "daily": ",".join(VARS), "timezone": "America/Argentina/Buenos_Aires",
        "wind_speed_unit": "kmh"}, timeout=180)
    r.raise_for_status()
    d = r.json()["daily"]
    out = {"fuente": "ERA5 (Copernicus/ECMWF) vía Open-Meteo", "desde": DESDE, "hasta": HASTA,
           "fecha": d["time"], "tmax": d["temperature_2m_max"], "tmin": d["temperature_2m_min"],
           "lluvia": d["precipitation_sum"], "viento": d["wind_speed_10m_max"]}
    _ruta(loc).write_text(json.dumps(out, separators=(",", ":")))
    print(f"[clima] {loc}: {len(out['fecha'])} días históricos", flush=True)


_CACHE = {}


def _datos(loc):
    if loc in _CACHE:
        return _CACHE[loc]
    p = _ruta(loc)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    f = np.array([date.fromisoformat(x) for x in d["fecha"]])
    doy = np.array([x.timetuple().tm_yday for x in f])
    arr = {k: np.array([np.nan if v is None else v for v in d[k]], dtype=float)
           for k in ("tmax", "tmin", "lluvia", "viento")}
    _CACHE[loc] = (doy, arr)
    return _CACHE[loc]


def _ventana(doy_all, doy):
    dif = np.abs(doy_all - doy)
    dif = np.minimum(dif, 366 - dif)
    return dif <= VENTANA


def _pct(hist, v):
    hist = hist[~np.isnan(hist)]
    if not len(hist) or v is None:
        return None
    return round(100.0 * float((hist < v).mean() + 0.5 * (hist == v).mean()))


def _frecuencia(k, como):
    """k = cuántos días así hay por año en estas dos semanas del calendario."""
    if k >= 1.5:
        return f"En estas dos semanas del año suele haber sólo {round(k)} días {como}"
    if k >= 0.75:
        return f"En estas dos semanas del año suele haber un solo día {como}"
    return f"En estas dos semanas del año, un día {como} toca uno cada {round(1 / k)} años"


def comparar(loc, fecha: str, tmax, tmin, viento, prob_lluvia):
    """Cómo es este día comparado con la misma época de 1991-2025."""
    D = _datos(loc)
    if D is None:
        return None
    doy_all, A = D
    m = _ventana(doy_all, date.fromisoformat(fecha).timetuple().tm_yday)
    tx, tn, vv, ll = A["tmax"][m], A["tmin"][m], A["viento"][m], A["lluvia"][m]
    p_tmax, p_tmin, p_v = _pct(tx, tmax), _pct(tn, tmin), _pct(vv, viento)
    out = {"tmax_pct": p_tmax, "tmin_pct": p_tmin, "viento_pct": p_v,
           "tmax_normal": round(float(np.nanmedian(tx))), "tmin_normal": round(float(np.nanmedian(tn))),
           "viento_normal": round(float(np.nanmedian(vv))), "anios": "1991-2025"}
    # frase sobre la temperatura, en días por año (más fácil de imaginar que "1 de cada N")
    dias_v = 2 * VENTANA + 1
    tn_txt = out["tmax_normal"]
    if p_tmax is not None:
        base = f"Máxima de {round(tmax)}°, cuando lo normal es {tn_txt}°"
        if p_tmax >= 95:
            k = float(np.nanmean(tx >= tmax - 0.5)) * dias_v
            out["txt"] = f"Calor excepcional. {base}. {_frecuencia(k, 'así de caluroso')}"
        elif p_tmax >= 80:
            out["txt"] = f"Más caluroso que lo normal. {base}"
        elif p_tmax <= 5:
            k = float(np.nanmean(tx <= tmax + 0.5)) * dias_v
            out["txt"] = f"Fresco excepcional. {base}. {_frecuencia(k, 'así de fresco')}"
        elif p_tmax <= 20:
            out["txt"] = f"Más fresco que lo normal. {base}"
        else:
            out["txt"] = f"Normal para la fecha. {base}"
    # ¿día espectacular? lindo y raro: cálido, poco viento y sin lluvia, como pocos días de esta época
    if (tmax is not None and viento is not None and 25 <= tmax <= 34 and viento <= 25
            and (prob_lluvia or 0) <= 20):
        parecidos = (tx >= tmax - 1) & (tx <= 35) & (vv <= viento + 2) & (ll < 0.5)
        frac = float(np.nanmean(parecidos))
        if frac <= 0.12:
            out["espectacular"] = ("Día espectacular: calor lindo, poco viento y sin lluvia. "
                                   + _frecuencia(max(frac, 1 / 60) * dias_v, "así"))
    return out
