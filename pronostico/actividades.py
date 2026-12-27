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
    "mar": ("Buen momento para meterse", "Se puede, con reparos", "No es momento para meterse"),
    "tejo": ("Buen momento para el tejo", "Tejo con reparos", "Mejor otro momento"),
    "mates": ("Buen momento para unos mates", "Mates con reparos", "Mejor otro momento"),
    "pile": ("Día de pile", "Pile con reparos", "Mejor otro día"),
    "caminata": ("Lindo para caminar", "Caminata con reparos", "Mejor no caminar ahora"),
    "amanecer": ("Buen amanecer", "Amanecer incierto", "Amanecer tapado"),
    "atardecer": ("Buen atardecer", "Atardecer incierto", "Atardecer tapado"),
}
NOMBRES = {
    "patio": ("Cenar al aire libre", "de 20 a 24 h"),
    "pile": ("Tarde de pile", "hora por hora, de 13 a 20 h"),
    "mar": ("Bañarse en el mar", "hora por hora, de 9 a 19 h"),
    "tejo": ("Jugar al tejo", "hora por hora, de 9 a 20 h"),
    "mates": ("Mates en el parque", "hora por hora, de 9 a 21 h"),
    "caminata": ("Caminar por la playa", "hora por hora, de 7 a 21 h"),
    "amanecer": ("Ver el amanecer", "a la salida del sol"),
    "atardecer": ("Ver el atardecer", "a la puesta del sol"),
}


def _dir_txt(deg):
    if deg is None or pd.isna(deg):
        return "variable"
    names = ["norte", "noreste", "este", "sudeste", "sur", "sudoeste", "oeste", "noroeste"]
    return names[int((deg + 22.5) // 45) % 8]


class Nivel(str):
    """'ok' / 'justo' / 'no' que además lleva un puntaje continuo de 0 a 1
    (cuán lejos está del umbral), para desempatar horas parecidas."""
    def __new__(cls, nivel, sc=None):
        o = super().__new__(cls, nivel)
        o.sc = sc if sc is not None else {"ok": 1.0, "justo": 0.5, "no": 0.0}.get(nivel)
        return o


def _lvl(x, ok, justo, mayor_es_mejor=True):
    """Nivel según dos umbrales. mayor_es_mejor=False para viento, olas, lluvia."""
    if x is None or pd.isna(x):
        return Nivel("info")
    d = abs(ok - justo) or 1.0
    m = (x - justo) / d if mayor_es_mejor else (justo - x) / d   # 0 en "justo", 1 en "ok"
    # pasado el umbral "ok" el puntaje sigue subiendo despacio: 1 sólo si sobra mucho margen
    sc = float(np.clip(0.5 + 0.5 * m, 0, 1)) if m < 1 else float(0.94 + 0.06 * min((m - 1) / 2, 1))
    # tolerante: a partir del 80% del camino entre "justo" y "ok" ya cuenta como ok,
    # así 0,81 m de ola no da un veredicto distinto que 0,80 m
    return Nivel("ok" if m >= 0.8 else ("justo" if m >= 0 else "no"), sc)


def _banda(x, lo, hi, tol_lo=4.0, tol_hi=4.0):
    """Nivel para una temperatura cómoda entre lo y hi. Sólo el centro de la banda
    vale 1 (lo ideal); los bordes valen menos, así "de lo mejor del año" es raro."""
    if lo <= x <= hi:
        ancho = hi - lo
        centro_lo, centro_hi = lo + 0.3 * ancho, hi - 0.3 * ancho
        if centro_lo <= x <= centro_hi:
            return Nivel("ok", 1.0)
        dist = (centro_lo - x) if x < centro_lo else (x - centro_hi)
        return Nivel("ok", round(1.0 - 0.15 * dist / (0.3 * ancho), 3))
    if lo - tol_lo <= x < lo:
        return Nivel("justo", round(0.5 + 0.3 * (x - (lo - tol_lo)) / tol_lo, 3))
    if hi < x <= hi + tol_hi:
        return Nivel("justo", round(0.5 + 0.3 * ((hi + tol_hi) - x) / tol_hi, 3))
    lejos = (lo - tol_lo - x) if x < lo else (x - hi - tol_hi)
    return Nivel("no", round(max(0.0, 0.4 - 0.08 * lejos), 3))


def _cuadro(id_, label, val, det, nivel, blando=False):
    sc = getattr(nivel, "sc", None)
    if sc is None:
        sc = {"ok": 1.0, "justo": 0.5, "no": 0.0}.get(str(nivel))
    return {"id": id_, "label": label, "val": val, "det": det, "nivel": str(nivel), "blando": blando, "sc": sc}


def _veredicto(act, cuadros):
    niveles = ["justo" if (c["blando"] and c["nivel"] == "no") else c["nivel"]
               for c in cuadros if c["nivel"] != "info"]
    ok, justo, no = VEREDICTOS[act]
    if "no" in niveles:
        return no, "no"
    if all(n == "ok" for n in niveles):
        return ok, "ok"
    return justo, "justo"


# Escala para la gente: de "de lo mejor del año" a "imposible". La nota mezcla el
# promedio de los cuadros con el peor (un solo cuadro malo arruina el plan).
ESCALA = [  # (nota mínima, id, texto, frase, nivel para los colores de borde)
    (88, "exc", "Excelente", "Está para disfrutarlo de punta a punta.", "ok"),
    (75, "mb", "Muy bueno", "Muy lindo, con algún detalle menor.", "ok"),
    (60, "bueno", "Bueno", "Se puede, aunque algo no está perfecto.", "justo"),
    (45, "regular", "Regular", "Se puede, pero hay cosas en contra.", "justo"),
    (25, "malo", "Malo", "Mejor esperar otro momento.", "no"),
    (0, "imposible", "Imposible", "Las condiciones no dan.", "no"),
]


def _escala(cuadros):
    sc = [max(c["sc"], 0.5) if c["blando"] else c["sc"]
          for c in cuadros if c["nivel"] != "info" and c.get("sc") is not None]
    nota = round(100 * (0.4 * sum(sc) / len(sc) + 0.6 * min(sc))) if sc else 0
    for minimo, id_, txt, frase, nivel in ESCALA:
        if nota >= minimo:
            return {"id": id_, "txt": txt, "frase": frase, "nota": nota}, nivel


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
        nivel = Nivel("justo", 0.65)
    return _cuadro("viento", "Viento", f"{round(v)} km/h", f"del {d}, ráfagas de {round(r)}", nivel)


# ---------------------------------------------------------------- actividades
def patio_h(w, prev):
    """Comer al aire libre, una hora. Manda la SENSACIÓN térmica (con aire seco y
    viento, 25° de termómetro se sienten como 20°): ni frío ni demasiado calor."""
    P = config.PATIO
    t, sens = float(w["t2m"].iloc[0]), float(w["feels"].iloc[0])
    falta = max(P["s_min"] - sens, sens - P["s_max"])
    if falta <= 0:   # dentro de lo cómodo: más margen, mejor nota
        nt = Nivel("ok", round(0.94 + 0.06 * min(-falta / 3, 1), 3))
    elif falta <= P["margen_t"]:
        nt = Nivel("justo", round(0.75 - 0.15 * falta, 3))
    else:
        nt = Nivel("no", round(max(0.0, 0.15 - 0.05 * (falta - P["margen_t"])), 3))
    det = "hace calor" if sens > P["s_max"] else "sensación térmica"
    return [
        _cuadro("temp", "Sensación", f"{round(sens)}°", f"{det} (termómetro {round(t)}°)", nt),
        _lluvia(w, P["prob_max"], P["prob_max"] + 20),
        _viento(w, P["viento_max"], P["viento_max"] + P["margen_v"], P["rafaga_max"]),
    ]


HORARIOS = {"patio": range(20, 24), "pile": range(13, 20), "mar": range(9, 20), "tejo": range(9, 21), "caminata": range(7, 22), "mates": range(9, 22)}


REPORTES = []  # reportes de la gente; los carga build()
MAREAS = None   # extremos de marea (pleamar/bajamar); los carga build()


def _marea(hora):
    if not MAREAS:
        return None
    ext = MAREAS["extremos"]
    prox = next((e for e in ext if e["t"] > hora), None)
    prev = next((e for e in reversed(ext) if e["t"] <= hora), None)
    if not prox:
        return None
    hm = lambda e: e["t"].tz_convert(config.TZ).strftime("%H:%M")
    cerca = min([e for e in (prev, prox) if e], key=lambda e: abs((e["t"] - hora).total_seconds()))
    if abs((cerca["t"] - hora).total_seconds()) <= 45 * 60:
        val = "Marea alta" if cerca["tipo"] == "pleamar" else "Marea baja"
        det = f"{cerca['tipo']} a las {hm(cerca)} ({cerca['h']:.1f} m)"
    elif prox["tipo"] == "pleamar":
        val, det = "Subiendo", f"pleamar a las {hm(prox)} ({prox['h']:.1f} m)"
    else:
        val, det = "Bajando", f"bajamar a las {hm(prox)} ({prox['h']:.1f} m)"
    return _cuadro("marea", "Marea", val, det, "info")


def playa_en(hora):
    """Cuánta playa hay a esa hora según la marea: dict o None (si no hay mareas)."""
    if not MAREAS or "horaria" not in MAREAS:
        return None
    H = MAREAS["horaria"]
    hora = pd.Timestamp(hora).floor("h")
    if hora not in H.index:
        return None
    h = float(H[hora])
    sig = H.get(hora + pd.Timedelta(hours=1))
    sube = sig is not None and float(sig) > h
    P = A["playa"]
    if h >= P["nada"]:
        c, txt = "nada", "Casi sin playa"
    elif h >= P["poca"]:
        c, txt = "poca", "Poca playa"
    elif h >= P["media"]:
        c, txt = "media", "Playa media"
    else:
        c, txt = "mucha", "Mucha playa"
    return {"c": c, "txt": txt, "h": round(h, 1), "sube": bool(sube),
            "marea": ("marea alta" if c == "nada" else "marea casi alta" if c == "poca"
                      else "marea baja" if c == "mucha" else "media marea") + (", subiendo" if sube else ", bajando")}


# cómo afecta la playa disponible a cada actividad: (nivel, puntaje, comentario)
EFECTO_PLAYA = {
    # para el tejo la marea no cuenta en la nota: en el centro puede no haber lugar,
    # pero en las playas más anchas se juega igual. Sólo se avisa.
    "tejo": {"nada": ("info", None, "en el centro no queda lugar; buscá una playa más ancha"),
             "poca": ("info", None, "en el centro queda poco lugar; en playas más anchas se juega bien"),
             "media": ("info", None, "hay lugar para jugar"), "mucha": ("info", None, "lugar de sobra para jugar")},
    "mar": {"nada": ("justo", 0.62, "todos apretados en la arena"), "poca": ("justo", 0.75, "poca arena para la sombrilla"),
            "media": ("ok", 0.95, "lugar para todos"), "mucha": ("ok", 1.0, "lugar de sobra")},
    "caminata": {"nada": ("justo", 0.55, "se camina por la arena blanda"), "poca": ("justo", 0.75, "franja de arena firme angosta"),
                 "media": ("ok", 0.95, "buena franja para caminar"), "mucha": ("ok", 1.0, "arena firme de sobra")},
}


def _playa(hora, act):
    p = playa_en(hora)
    if not p:
        return None
    nivel, sc, com = EFECTO_PLAYA[act][p["c"]]
    return _cuadro("playa", "Marea", p["txt"], f"{p['marea']} ({p['h']:.1f} m): {com}".replace(".", ","),
                   "info" if nivel == "info" else Nivel(nivel, sc), blando=True)


def _aguavivas(prev, sst, hora=None):
    """Por ahora no cuenta para el veredicto: se va a basar en los reportes de la gente."""
    return _cuadro("aguavivas", "Aguavivas", "Próximamente", "con los reportes de la gente", "info", True)


def mar_h(w, prev):
    """Una hora para meterse al mar. w: DataFrame de una fila."""
    M = A["mar"]
    t, sens = float(w["t2m"].iloc[0]), float(w["feels"].iloc[0])
    cuadros = [_cuadro("aire", "Calor", f"{round(t)}°", f"sensación {round(sens)}°",
                       _lvl(round(t), M["aire_ok"], M["aire_justo"]))]
    sst = float(w["sst"].iloc[0]) if "sst" in w and not pd.isna(w["sst"].iloc[0]) else np.nan
    cuadros.append(_cuadro("agua", "Agua", "sin dato" if np.isnan(sst) else f"{sst:.0f}°",
                           "temperatura del mar", _lvl(np.nan if np.isnan(sst) else round(sst),
                                                       M["agua_ok"], M["agua_justo"])))
    if "olas" in w and not pd.isna(w["olas"].iloc[0]):
        hs = float(w["olas"].iloc[0])
        estado = ("Oleaje fuerte" if hs >= M["olas_fuerte"] else
                  "Mar movido" if hs >= M["olas_movido"] else "Mar tranquilo")
        cuadros.append(_cuadro("olas", "Olas", estado,
                               f"{hs:.1f} m mar adentro, del {_dir_txt(w['dir_olas'].iloc[0])}".replace(".", ","),
                               "info"))
    else:
        cuadros.append(_cuadro("olas", "Olas", "sin dato", "altura de las olas", "info"))
    vw = _viento(w, M["viento_ok"], M["viento_justo"])
    d = w["wdir"].iloc[0]
    if not pd.isna(d) and M["mar_desde"] <= d <= M["mar_hasta"]:
        vw["det"] += ", viene del mar"
    cuadros += [vw, _lluvia(w, M["prob_ok"], M["prob_justo"]),
                _aguavivas(prev, sst, w["valid"].iloc[0])]
    pl = _playa(w["valid"].iloc[0], "mar")
    if pl:
        cuadros.append(pl)
    else:
        m = _marea(w["valid"].iloc[0])
        if m:
            cuadros.append(m)
    return cuadros


def tejo_h(w, prev):
    T = A["tejo"]
    sens, t = float(w["feels"].iloc[0]), float(w["t2m"].iloc[0])
    nc = _banda(sens, T["calor_min"], T["calor_max"], 3, 4)
    ll = _lluvia(w, T["prob_ok"], T["prob_justo"])
    antes = float(prev.tail(6)["precip"].sum()) if len(prev) else 0.0
    if antes >= 1 and ll["nivel"] == "ok":
        ll["nivel"], ll["det"] = "justo", "la arena puede estar mojada"
    cs = [_viento(w, T["viento_ok"], T["viento_justo"]), ll,
          _cuadro("calor", "Temperatura", f"{round(t)}°", f"sensación {round(sens)}°", nc)]
    pl = _playa(w["valid"].iloc[0], "tejo")
    return cs + ([pl] if pl else [])


def mates_h(w, prev):
    C = A["mates"]
    sens, t = float(w["feels"].iloc[0]), float(w["t2m"].iloc[0])
    nc = _banda(sens, C["sens_min"], C["sens_max"])
    ll = _lluvia(w, C["prob_ok"], C["prob_justo"])
    antes = float(prev.tail(6)["precip"].sum()) if len(prev) else 0.0
    if antes >= 1 and ll["nivel"] == "ok":
        ll["nivel"], ll["sc"], ll["det"] = "justo", 0.6, "el pasto puede estar mojado"
    return [_cuadro("calor", "Temperatura", f"{round(t)}°", f"sensación {round(sens)}°", nc),
            _viento(w, C["viento_ok"], C["viento_justo"]), ll]


def pile_h(w, prev):
    """Tarde de pile: calor de verdad, poco viento (mojado da frío), sol y sin lluvia."""
    C = A["pile"]
    t, sens = float(w["t2m"].iloc[0]), float(w["feels"].iloc[0])
    nc = _lvl(round(t), C["calor_ok"], C["calor_justo"])
    if t > C["calor_max"]:
        nc = Nivel("justo", 0.7)
    tcc = float(w["tcc"].iloc[0]) if "tcc" in w and not pd.isna(w["tcc"].iloc[0]) else np.nan
    if np.isnan(tcc):
        sol = _cuadro("sol", "Sol", "sin dato", "nubosidad", "info")
    else:
        val = "Pleno sol" if tcc < 25 else "Algo nublado" if tcc < 60 else "Nublado"
        sol = _cuadro("sol", "Sol", val, f"{round(tcc)}% de nubes", _lvl(tcc, C["nubes_ok"], C["nubes_justo"], False))
    return [_cuadro("calor", "Calor", f"{round(t)}°", f"sensación {round(sens)}°", nc), sol,
            _viento(w, C["viento_ok"], C["viento_justo"]), _lluvia(w, C["prob_ok"], C["prob_justo"])]


def caminata_h(w, prev):
    C = A["caminata"]
    sens, t = float(w["feels"].iloc[0]), float(w["t2m"].iloc[0])
    nc = _banda(sens, C["sens_min"], C["sens_max"])
    cs = [_cuadro("calor", "Temperatura", f"{round(t)}°", f"sensación {round(sens)}°", nc),
          _viento(w, C["viento_ok"], C["viento_justo"]),
          _lluvia(w, C["prob_ok"], C["prob_justo"])]
    pl = _playa(w["valid"].iloc[0], "caminata")
    return cs + ([pl] if pl else [])


POR_HORA = {"pile": pile_h, "patio": patio_h, "mar": mar_h, "tejo": tejo_h, "caminata": caminata_h, "mates": mates_h}
RANGO = {"ok": 2, "justo": 1, "no": 0}


def _puntaje(cuadros):
    v = [c["sc"] for c in cuadros if c["nivel"] != "info" and c.get("sc") is not None]
    return round(100 * sum(v) / len(v)) if v else 0


def _mejores(horas):
    """'de 15 a 18 h': el tramo más largo de horas empatadas (±3 puntos) con la mejor nota."""
    if not horas:
        return None, "no", []
    top = max(h["escala"]["nota"] for h in horas)
    if top < 45:
        return None, "no", []
    buenas = [h["hora"] for h in horas if h["escala"]["nota"] >= top - 3]
    tramos, actual = [], []
    for hh in buenas:
        if actual and hh == actual[-1] + 1:
            actual.append(hh)
        else:
            if actual:
                tramos.append(actual)
            actual = [hh]
    tramos.append(actual)
    t = max(tramos, key=lambda tr: (len(tr), -tr[0]))
    txt = f"a las {t[0]} h" if len(t) == 1 else f"de {t[0]} a {t[-1] + 1} h"
    return txt, None, t


def por_hora(act, h, date, g):
    horas = []
    for hh in HORARIOS[act]:
        fila = g[g["hl"] == hh]
        if fila.empty:
            continue
        prev = h[h["valid"] < fila["valid"].iloc[0]]
        c = POR_HORA[act](fila, prev)
        esc, nivel = _escala(c)
        r = fila.iloc[0]
        extra = {}
        if act == "mar":
            ola = next((x for x in c if x["id"] == "olas"), None)
            if ola and ola["val"] == "Oleaje fuerte":
                extra["aviso"] = "Oleaje fuerte: peligroso para bañarse"
        if act == "tejo":
            pl = next((x for x in c if x["id"] == "playa"), None)
            if pl and pl["val"] in ("Poca playa", "Casi sin playa"):
                extra["nota"] = "Poca playa en el centro" if pl["val"] == "Poca playa" else "Sin playa en el centro"
        horas.append({"hora": hh, "veredicto": esc["txt"], "nivel": nivel, "escala": esc, **extra,
                      "puntaje": esc["nota"],
                      "t": None if pd.isna(r["t2m"]) else round(float(r["t2m"])),
                      "v": None if pd.isna(r["wspd"]) else round(float(r["wspd"])),
                      "cond": r.get("cond"), "dia": bool(r.get("is_day", True)), "cuadros": c})
    if not horas:
        return None
    mejor, _, mejores_h = _mejores(horas)
    for x in horas:
        x["mejor"] = x["hora"] in mejores_h
    best = max(horas, key=lambda x: x["escala"]["nota"])
    out = {"fecha": date.isoformat(), "nivel": best["nivel"], "escala": best["escala"],
           "mejor": mejor, "horas": horas}
    notas = [x["hora"] for x in horas if x.get("nota")]
    if notas:
        out["nota"] = (f"Marea alta de {notas[0]} a {notas[-1] + 1} h: en el centro queda poca playa, "
                       "en las playas más anchas se juega igual")
    avisos = [x["hora"] for x in horas if x.get("aviso")]
    if avisos:
        out["aviso"] = (f"Oleaje fuerte de {avisos[0]} a {avisos[-1] + 1} h: peligroso para bañarse"
                        if len(avisos) > 1 else f"Oleaje fuerte a las {avisos[0]} h: peligroso para bañarse")
    if MAREAS and act in ("mar", "caminata"):
        out["mareas"] = [{"hora": e["t"].tz_convert(config.TZ).strftime("%H:%M"), "tipo": e["tipo"],
                          "h": e["h"]} for e in MAREAS["extremos"]
                         if e["t"].tz_convert(config.TZ).date() == date]
    return out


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
        cielo = _cuadro("cielo", "Cielo", "Despejado", f"{round(tcc)}% de nubes: sol limpio", Nivel("ok", 0.93))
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


def build(fut, days, L, loc, reportes=None, mareas=None):
    global REPORTES, MAREAS
    REPORTES = [{**r, "hora": pd.Timestamp(r["hora"])} for r in (reportes or [])]
    MAREAS = mareas
    h = fut.copy()
    loc_t = h["valid"].dt.tz_convert(config.TZ)
    h["date"], h["hl"] = loc_t.dt.date, loc_t.dt.hour
    lista = (["mar", "caminata", "tejo"] if L.get("playa") else ["pile", "mates"]) + ["patio", "amanecer", "atardecer"]
    sol = {d["fecha"]: (d["sol_sale"], d["sol_pone"]) for d in days}
    out = []
    for act in lista:
        dias = []
        for date, g in h.groupby("date"):
            gi = g.set_index("hl")
            prev = h[h["valid"] < g["valid"].iloc[0] + pd.Timedelta(hours=13)]
            f = date.isoformat()
            if act in POR_HORA:
                d = por_hora(act, h, date, g)
                if d:
                    dias.append(d)
                continue
            if f not in sol:
                continue
            c = _sol(gi, sol[f][0] if act == "amanecer" else sol[f][1], act)
            if not c:
                continue
            esc, nivel = _escala(c)
            dias.append({"fecha": f, "veredicto": esc["txt"], "nivel": nivel, "escala": esc, "cuadros": c})
        if dias:
            nombre, franja = NOMBRES[act]
            out.append({"id": act, "nombre": nombre, "franja": franja, "por_hora": act in POR_HORA,
                        "dias": dias[:10]})
    return out


# ---------------------------------------------------------------- más planes (pestaña "Planes")
# Cada plan se evalúa hora por hora con el pronóstico real. Umbrales: (ok, justo).
PLANES = {
    "cuatro":    {"nombre": "4×4 en los médanos", "horas": range(9, 21), "tipo": "pago",
                  "viento": (25, 40), "lluvia": (20, 40), "sens": (16, 30)},
    "kayak":     {"nombre": "Kayak", "horas": range(8, 20), "tipo": "pago",
                  "viento": (12, 20), "olas": (0.6, 1.0), "lluvia": (10, 30), "sens": (19, 30)},
    "banana":    {"nombre": "Banana en el mar", "horas": range(10, 20), "tipo": "pago",
                  "viento": (15, 25), "olas": (0.8, 1.3), "lluvia": (10, 30), "calor": (25, 21), "agua": (19, 16)},
    "cabalgata": {"nombre": "Cabalgata por la playa", "horas": range(8, 21), "tipo": "pago",
                  "viento": (20, 35), "lluvia": (15, 35), "sens": (15, 28)},
    "estrellas": {"nombre": "Mirar las estrellas en el observatorio", "horas": range(21, 24), "tipo": "pago",
                  "nubes": (20, 50), "lluvia": (10, 30), "viento": (20, 35), "sens": (13, 26), "luna": True},
    "pesca":     {"nombre": "Pesca de costa", "horas": range(6, 22), "tipo": "gratis",
                  "viento": (18, 30), "olas": (1.0, 1.6), "lluvia": (20, 40)},
    "bici":      {"nombre": "Bici por la costa", "horas": range(7, 22), "tipo": "gratis",
                  "viento": (15, 25), "lluvia": (10, 30), "sens": (16, 28)},
}


def _luna(hora):
    """Fracción iluminada de la luna (0 = luna nueva, 1 = llena)."""
    dias = (pd.Timestamp(hora).tz_convert("UTC") - pd.Timestamp("2000-01-06 18:14", tz="UTC")).total_seconds() / 86400
    edad = dias % 29.530589
    return (1 - np.cos(2 * np.pi * edad / 29.530589)) / 2, edad


def _plan_h(act):
    P = PLANES[act]

    def f(w, prev):
        t, sens = float(w["t2m"].iloc[0]), float(w["feels"].iloc[0])
        cs = []
        if "calor" in P:
            cs.append(_cuadro("calor", "Calor", f"{round(t)}°", f"sensación {round(sens)}°", _lvl(round(t), *P["calor"])))
        if "sens" in P:
            cs.append(_cuadro("calor", "Temperatura", f"{round(t)}°", f"sensación {round(sens)}°",
                              _banda(sens, P["sens"][0], P["sens"][1]), blando=act == "estrellas"))
        if "agua" in P:
            sst = float(w["sst"].iloc[0]) if "sst" in w and not pd.isna(w["sst"].iloc[0]) else np.nan
            cs.append(_cuadro("agua", "Agua", "sin dato" if np.isnan(sst) else f"{sst:.0f}°", "temperatura del mar",
                              _lvl(np.nan if np.isnan(sst) else round(sst), *P["agua"])))
        if "olas" in P:
            hs = float(w["olas"].iloc[0]) if "olas" in w and not pd.isna(w["olas"].iloc[0]) else np.nan
            cs.append(_cuadro("olas", "Olas", "sin dato" if np.isnan(hs) else
                              ("Mar tranquilo" if hs < P["olas"][0] else "Mar movido" if hs < P["olas"][1] else "Mucho oleaje"),
                              "" if np.isnan(hs) else f"{hs:.1f} m mar adentro".replace(".", ","),
                              _lvl(np.nan if np.isnan(hs) else hs, *P["olas"], False)))
        if "nubes" in P:
            tcc = float(w["tcc"].iloc[0]) if "tcc" in w and not pd.isna(w["tcc"].iloc[0]) else np.nan
            cs.append(_cuadro("cielo", "Cielo", "sin dato" if np.isnan(tcc) else
                              ("Despejado" if tcc < 20 else "Algunas nubes" if tcc < 50 else "Nublado"),
                              "" if np.isnan(tcc) else f"{round(tcc)}% de nubes",
                              _lvl(np.nan if np.isnan(tcc) else tcc, *P["nubes"], False)))
        if P.get("luna"):
            ilum, edad = _luna(w["valid"].iloc[0])
            val = ("Luna nueva" if ilum < 0.1 else "Luna llena" if ilum > 0.9 else
                   ("Luna creciente" if edad < 14.77 else "Luna menguante"))
            cs.append(_cuadro("luna", "Luna", val, f"{round(ilum * 100)}% iluminada: "
                              + ("cielo bien oscuro" if ilum < 0.3 else "algo de luz" if ilum < 0.7 else "la luna opaca las estrellas débiles"),
                              Nivel("ok", 1.0) if ilum < 0.3 else Nivel("ok", 0.85) if ilum < 0.7 else Nivel("justo", 0.65), blando=True))
        if "viento" in P:
            cs.append(_viento(w, *P["viento"]))
        cs.append(_lluvia(w, *P["lluvia"]))
        return cs
    return f


for _k, _p in PLANES.items():
    POR_HORA[_k] = _plan_h(_k)
    HORARIOS[_k] = _p["horas"]


def build_planes(fut, L):
    """Planes extra de la pestaña Planes (por ahora, Monte Hermoso)."""
    if not L.get("playa"):
        return []
    h = fut.copy()
    loc_t = h["valid"].dt.tz_convert(config.TZ)
    h["date"], h["hl"] = loc_t.dt.date, loc_t.dt.hour
    out = []
    for act, P in PLANES.items():
        dias = [d for date, g in h.groupby("date") if (d := por_hora(act, h, date, g))]
        if dias:
            hs = list(P["horas"])
            out.append({"id": act, "nombre": P["nombre"], "tipo": P["tipo"], "por_hora": True,
                        "franja": f"hora por hora, de {hs[0]} a {hs[-1] + 1 if hs[-1] < 23 else 24} h", "dias": dias[:10]})
    return out
