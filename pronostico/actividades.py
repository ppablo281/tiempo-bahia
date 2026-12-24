"""¿Qué se puede hacer? Para cada actividad y cada día, unos cuadros (una
variable cada uno) con ok / justo / no, y un veredicto.

Todos los umbrales están en config.ACTIVIDADES para ajustarlos fácil."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

A = config.ACTIVIDADES

VEREDICTOS = {
    "patio": ("Noche de patio", "Patio con reparos", "Mejor adentro"),
    "mar": ("Día de mar", "Mar con reparos", "No es día de mar"),
    "tejo": ("Tejo sí", "Tejo con reparos", "Mejor otro día"),
    "amanecer": ("Buen amanecer", "Amanecer incierto", "Amanecer tapado"),
    "atardecer": ("Buen atardecer", "Atardecer incierto", "Atardecer tapado"),
}
NOMBRES = {
    "patio": ("Comer afuera", "a la noche, de 20 a 24 h"),
    "mar": ("Meterse al mar", "a la tarde, de 13 a 19 h"),
    "tejo": ("Jugar al tejo", "de 17 a 20 h"),
    "amanecer": ("Ver el amanecer", "a la salida del sol"),
    "atardecer": ("Ver el atardecer", "a la puesta del sol"),
}


def _dir_txt(deg):
    if deg is None or pd.isna(deg):
        return "variable"
    names = ["norte", "noreste", "este", "sudeste", "sur", "sudoeste", "oeste", "noroeste"]
    return names[int((deg + 22.5) // 45) % 8]


def _lvl(x, ok, justo, mayor_es_mejor=True):
    """Nivel según dos umbrales. mayor_es_mejor=False para viento, olas, lluvia."""
    if x is None or pd.isna(x):
        return "info"
    if mayor_es_mejor:
        return "ok" if x >= ok else ("justo" if x >= justo else "no")
    return "ok" if x <= ok else ("justo" if x <= justo else "no")


def _cuadro(id_, label, val, det, nivel, blando=False):
    return {"id": id_, "label": label, "val": val, "det": det, "nivel": nivel, "blando": blando}


def _veredicto(act, cuadros):
    niveles = ["justo" if (c["blando"] and c["nivel"] == "no") else c["nivel"]
               for c in cuadros if c["nivel"] != "info"]
    ok, justo, no = VEREDICTOS[act]
    if "no" in niveles:
        return no, "no"
    if all(n == "ok" for n in niveles):
        return ok, "ok"
    return justo, "justo"


def _lluvia(w, prob_ok, prob_justo):
    prob = int(w["pop"].max())
    mm = float(w["precip"].sum())
    tormenta = (w["cond"] == "tormenta").any()
    nivel = "no" if tormenta else _lvl(prob, prob_ok, prob_justo, False)
    if nivel == "ok" and mm >= 0.5:
        nivel = "justo"
    val = "Tormenta" if tormenta else ("Seco" if prob <= 5 else f"{prob}%")
    det = f"{mm:.1f} mm esperados" if mm >= 0.1 else "sin lluvia esperada"
    return _cuadro("lluvia", "Lluvia", val, det, nivel)


def _viento(w, ok, justo, rafaga_max=None):
    v = float(w["wspd"].max())
    r = float(w["gust"].max()) if w["gust"].notna().any() else v * 1.5
    d = _dir_txt(w.loc[w["wspd"].idxmax(), "wdir"])
    nivel = _lvl(v, ok, justo, False)
    if rafaga_max and r > rafaga_max and nivel == "ok":
        nivel = "justo"
    return _cuadro("viento", "Viento", f"{round(v)} km/h", f"del {d}, ráfagas de {round(r)}", nivel)


# ---------------------------------------------------------------- actividades
def patio(g, prev):
    P = config.PATIO
    if 21 not in g.index or 23 not in g.index:
        return None
    w = g.loc[[x for x in (20, 21, 22, 23) if x in g.index]]
    t21, t23 = float(g.loc[21, "t2m"]), float(g.loc[23, "t2m"])
    falta = max(P["t21_min"] - t21, P["t23_min"] - t23)
    nt = "ok" if falta <= 0 else ("justo" if falta <= P["margen_t"] else "no")
    return [
        _cuadro("temp", "Temperatura", f"{round(t21)}°", f"a las 21 h, {round(t23)}° a las 23 h", nt),
        _lluvia(w, P["prob_max"], P["prob_max"] + 20),
        _viento(w, P["viento_max"], P["viento_max"] + P["margen_v"], P["rafaga_max"]),
    ]


def mar(g, prev):
    M = A["mar"]
    hrs = [x for x in range(13, 20) if x in g.index]
    if len(hrs) < 4:
        return None
    w = g.loc[hrs]
    tmax = float(w["t2m"].max())
    sens = float(w["feels"].max())
    cuadros = [_cuadro("aire", "Calor", f"{round(tmax)}°", f"máxima de la tarde, sensación {round(sens)}°",
                       _lvl(round(tmax), M["aire_ok"], M["aire_justo"]))]
    sst = float(w["sst"].mean()) if "sst" in w and w["sst"].notna().any() else np.nan
    cuadros.append(_cuadro("agua", "Agua", "sin dato" if np.isnan(sst) else f"{sst:.0f}°",
                           "temperatura del mar", _lvl(np.nan if np.isnan(sst) else round(sst),
                                                       M["agua_ok"], M["agua_justo"])))
    if "olas" in w and w["olas"].notna().any():
        hs = float(w["olas"].max())
        per = float(w["periodo"].mean()) if "periodo" in w and w["periodo"].notna().any() else np.nan
        dol = np.nan
        if "dir_olas" in w and w["dir_olas"].notna().any():  # promedio circular de ángulos
            r = np.radians(w["dir_olas"].dropna())
            dol = (np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) + 360) % 360
        det = f"vienen del {_dir_txt(dol)}" + ("" if np.isnan(per) else f", cada {per:.0f} s")
        cuadros.append(_cuadro("olas", "Olas", f"{hs:.1f} m", det, _lvl(hs, M["olas_ok"], M["olas_justo"], False)))
    else:
        cuadros.append(_cuadro("olas", "Olas", "sin dato", "altura de las olas", "info"))
    vw = _viento(w, M["viento_ok"], M["viento_justo"])
    dmax = w.loc[w["wspd"].idxmax(), "wdir"]
    if not pd.isna(dmax) and M["mar_desde"] <= dmax <= M["mar_hasta"]:
        vw["det"] += " (viene del mar)"
    cuadros += [vw, _lluvia(w, M["prob_ok"], M["prob_justo"])]
    # aguavivas: no hay pronóstico; estimamos el riesgo con agua cálida +
    # viento del mar sostenido en las 24 h previas, que las acerca a la costa
    if np.isnan(sst):
        cuadros.append(_cuadro("aguavivas", "Aguavivas", "sin dato", "estimación", "info", True))
    else:
        p = prev.tail(24)
        desde_mar = ((p["wdir"].between(M["mar_desde"], M["mar_hasta"])) & (p["wspd"] >= 12)).sum()
        frac = desde_mar / max(len(p), 1)
        if sst >= M["aguaviva_sst_alto"] and frac >= 0.5:
            r, nivel = "alto", "no"
        elif (sst >= M["aguaviva_sst_medio"] and frac >= 0.3) or sst >= M["aguaviva_sst_alto"] + 1:
            r, nivel = "medio", "justo"
        else:
            r, nivel = "bajo", "ok"
        cuadros.append(_cuadro("aguavivas", "Aguavivas", f"Riesgo {r}",
                               f"estimado: {int(desde_mar)} h de viento del mar en el último día", nivel, True))
    return cuadros


def tejo(g, prev):
    T = A["tejo"]
    hrs = [x for x in range(17, 21) if x in g.index]
    if len(hrs) < 3:
        return None
    w = g.loc[hrs]
    sens = float(w["feels"].max())
    t = float(w["t2m"].max())
    if T["calor_min"] <= sens <= T["calor_max"]:
        nc = "ok"
    elif T["calor_min"] - 3 <= sens <= T["calor_max"] + 4:
        nc = "justo"
    else:
        nc = "no"
    ll = _lluvia(w, T["prob_ok"], T["prob_justo"])
    antes = float(prev.tail(6)["precip"].sum()) if len(prev) else 0.0
    if antes >= 1 and ll["nivel"] == "ok":
        ll["nivel"], ll["det"] = "justo", "la arena puede estar mojada"
    return [
        _viento(w, T["viento_ok"], T["viento_justo"]),
        ll,
        _cuadro("calor", "Temperatura", f"{round(t)}°", f"sensación {round(sens)}°", nc),
    ]


def _sol(g, hora_txt, act):
    S = A["sol"]
    hh, mm = map(int, hora_txt.split(":"))
    h0 = hh + (1 if mm >= 30 else 0)
    hrs = [x for x in (h0 - 1, h0, h0 + 1) if x in g.index]
    if h0 not in g.index:
        return None
    w = g.loc[hrs]
    tcc = float(w["tcc"].mean()) if w["tcc"].notna().any() else np.nan
    if np.isnan(tcc):
        cielo = _cuadro("cielo", "Cielo", "sin dato", "nubosidad", "info")
    elif tcc < S["despejado"]:
        cielo = _cuadro("cielo", "Cielo", "Despejado", f"{round(tcc)}% de nubes: sol limpio", "ok")
    elif tcc <= S["colores"]:
        cielo = _cuadro("cielo", "Cielo", "Algunas nubes", f"{round(tcc)}%: pueden dar colores lindos", "ok")
    elif tcc <= S["tapado"]:
        cielo = _cuadro("cielo", "Cielo", "Bastante nublado", f"{round(tcc)}% de nubes", "justo")
    else:
        cielo = _cuadro("cielo", "Cielo", "Cubierto", f"{round(tcc)}% de nubes", "no")
    return [
        cielo,
        _lluvia(w, S["prob_ok"], S["prob_justo"]),
        {**_viento(w, S["viento_ok"], S["viento_justo"]), "blando": True},
        _cuadro("hora", "Hora", f"{hora_txt} h", "salida del sol" if act == "amanecer" else "puesta del sol", "info"),
    ]


def build(fut, days, L, loc):
    h = fut.copy()
    loc_t = h["valid"].dt.tz_convert(config.TZ)
    h["date"], h["hl"] = loc_t.dt.date, loc_t.dt.hour
    lista = (["mar"] if L.get("playa") else []) + ["patio", "tejo", "amanecer", "atardecer"]
    sol = {d["fecha"]: (d["sol_sale"], d["sol_pone"]) for d in days}
    out = []
    for act in lista:
        dias = []
        for date, g in h.groupby("date"):
            gi = g.set_index("hl")
            prev = h[h["valid"] < g["valid"].iloc[0] + pd.Timedelta(hours=13)]
            f = date.isoformat()
            if act == "patio":
                c = patio(gi, prev)
            elif act == "mar":
                c = mar(gi, prev)
            elif act == "tejo":
                c = tejo(gi, h[h["valid"] < g["valid"].iloc[0] + pd.Timedelta(hours=17)])
            else:
                if f not in sol:
                    continue
                c = _sol(gi, sol[f][0] if act == "amanecer" else sol[f][1], act)
            if not c:
                continue
            txt, nivel = _veredicto(act, c)
            dias.append({"fecha": f, "veredicto": txt, "nivel": nivel, "cuadros": c})
        if dias:
            nombre, franja = NOMBRES[act]
            out.append({"id": act, "nombre": nombre, "franja": franja, "dias": dias[:5]})
    return out
