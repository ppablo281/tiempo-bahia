"""Mareas a partir de las tablas oficiales del Servicio de Hidrografía Naval (SHN).

1. Donde hay tabla del SHN (los años publicados), se usan sus pleamares y bajamares
   tal cual, y las alturas entre medio se calculan con la regla del coseno (la misma
   interpolación que usan las tablas).
2. Con esos años se hace un análisis armónico (UTide: decenas de componentes de marea
   propias de Monte Hermoso). Con esas constantes se predice cualquier fecha futura,
   aunque el SHN todavía no la haya publicado.

Los datos van en pronostico/mareas_shn/{CODIGO}_{AÑO}.json como
[["2026-01-01T02:34-03:00", 3.28], ...] (altura sobre el plano de reducción del SHN).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path(__file__).parent / "mareas_shn"


def archivos(codigo):
    return sorted(CARPETA.glob(f"{codigo}_*.json"))


def hay_datos(codigo):
    return bool(archivos(codigo))


def extremos_shn(codigo):
    """Serie de pleamares/bajamares oficiales (índice UTC, altura en m sobre el cero del SHN)."""
    filas = []
    for p in archivos(codigo):
        filas += json.loads(p.read_text())
    if not filas:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(t).tz_convert("UTC"): float(h) for t, h in filas}).sort_index()
    return s[~s.index.duplicated()]


def curva_coseno(ext: pd.Series, tiempos: pd.DatetimeIndex) -> np.ndarray:
    """Altura en cada tiempo interpolando entre pleamar y bajamar con medio coseno."""
    te = ext.index.view("int64") / 1e9
    he = ext.values
    t = tiempos.view("int64") / 1e9
    out = np.full(len(t), np.nan)
    i = np.searchsorted(te, t, side="right") - 1
    ok = (i >= 0) & (i < len(te) - 1)
    i0 = i[ok]
    frac = (t[ok] - te[i0]) / (te[i0 + 1] - te[i0])
    out[ok] = he[i0] + (he[i0 + 1] - he[i0]) * (1 - np.cos(np.pi * frac)) / 2
    return out


def ajustar(codigo, lat):
    """Constantes armónicas a partir de las tablas del SHN (curva horaria por coseno)."""
    import utide
    ext = extremos_shn(codigo)
    t = pd.date_range(ext.index[0].ceil("h"), ext.index[-1].floor("h"), freq="1h")
    h = curva_coseno(ext, t)
    ok = ~np.isnan(h)
    coef = utide.solve(t[ok].tz_convert(None).to_pydatetime(), h[ok], lat=lat,
                       method="ols", conf_int="none", trend=False, nodal=True, verbose=False)
    return coef, ext


def predecir(coef, tiempos: pd.DatetimeIndex) -> np.ndarray:
    import utide
    r = utide.reconstruct(tiempos.tz_convert(None).to_pydatetime(), coef, verbose=False)
    return np.asarray(r.h, dtype=float)


def serie(codigo, lat, tiempos: pd.DatetimeIndex):
    """Altura (m sobre el cero del SHN) en cada tiempo: tabla oficial donde la hay,
    predicción armónica donde no. Devuelve (alturas, extremos_oficiales, constantes)."""
    coef, ext = ajustar(codigo, lat)
    h = predecir(coef, tiempos)
    dentro = (tiempos >= ext.index[0]) & (tiempos <= ext.index[-1])
    if dentro.any():
        h[dentro] = curva_coseno(ext, tiempos[dentro])
    return h, ext, coef
