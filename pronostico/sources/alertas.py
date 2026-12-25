"""Alertas oficiales del SMN (Sistema de Alerta Temprana), desde su feed CAP
público registrado ante la OMM: https://ssl.smn.gob.ar/CAP/AR.php (CC BY 4.0).

El feed es un RSS cuyos ítems enlazan a mensajes CAP (XML). Cada mensaje trae
el fenómeno, el nivel, la vigencia y el área (polígonos y/o nombres de
departamentos). Nos quedamos con los que tocan cada localidad."""
from __future__ import annotations

import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from .. import config
from ..common import http_get

FEED = "https://ssl.smn.gob.ar/CAP/AR.php"
CACHE = config.DATA / "cap_cache.json"

# nombres de departamento/partido que cubren cada localidad
AREAS = {
    "bb": ["bahia blanca"],
    "mh": ["monte hermoso", "coronel rosales"],
}
NIVELES = {"rojo": 3, "naranja": 2, "amarillo": 1}


def _norm(t):
    t = unicodedata.normalize("NFD", t or "").encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", t.lower()).strip()


def _local(tag):
    return tag.split("}", 1)[-1]


def _find_all(el, name):
    return [e for e in el.iter() if _local(e.tag) == name]


def _text(el, name):
    for e in el.iter():
        if _local(e.tag) == name and e.text:
            return e.text.strip()
    return ""


def _in_polygon(lat, lon, poly):
    """poly: 'lat,lon lat,lon ...' (formato CAP)."""
    pts = []
    for p in poly.split():
        try:
            a, b = p.split(",")[:2]
            pts.append((float(a), float(b)))
        except ValueError:
            continue
    inside = False
    for (y1, x1), (y2, x2) in zip(pts, pts[1:] + pts[:1]):
        if (y1 > lat) != (y2 > lat):
            x = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x:
                inside = not inside
    return inside


def _nivel(info):
    txt = _norm(" ".join([_text(info, "event"), _text(info, "headline"),
                          _text(info, "description")] +
                         [(_text(p, "valueName") + " " + _text(p, "value"))
                          for p in _find_all(info, "parameter")]))
    for color in ("rojo", "naranja", "amarillo"):
        if color in txt:
            return color
    sev = _text(info, "severity").lower()
    return {"extreme": "rojo", "severe": "naranja"}.get(sev, "amarillo")


def _parse_time(t):
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def parse_cap(xml_bytes):
    """Devuelve una lista de avisos {evento, titulo, descripcion, nivel, desde,
    hasta, areas[], poligonos[]} de un mensaje CAP."""
    root = ET.fromstring(xml_bytes)
    enviado = _text(root, "sent")
    out = []
    for info in _find_all(root, "info"):
        if _text(info, "language") and not _text(info, "language").lower().startswith("es"):
            continue
        areas, polys = [], []
        for a in _find_all(info, "area"):
            areas.append(_text(a, "areaDesc"))
            polys += [p.text.strip() for p in _find_all(a, "polygon") if p.text]
        out.append({
            "evento": _text(info, "event"),
            "titulo": _text(info, "headline") or _text(info, "event"),
            "descripcion": _text(info, "description")[:500],
            "nivel": _nivel(info),
            "desde": _text(info, "onset") or _text(info, "effective") or enviado,
            "hasta": _text(info, "expires"),
            "areas": areas,
            "poligonos": polys,
        })
    return out


def toca(aviso, loc):
    L = config.LOCATIONS[loc]
    if any(_in_polygon(L["lat"], L["lon"], p) for p in aviso["poligonos"]):
        return True
    texto = _norm(" ".join(aviso["areas"] + [aviso["descripcion"]]))
    return any(n in texto for n in AREAS.get(loc, []))


def fetch(now=None, budget_s=70):
    """Baja el feed y los mensajes CAP nuevos (los ya leídos quedan en caché).
    Si se acaba el tiempo, usa lo que alcanzó a bajar. Devuelve {loc: [avisos vigentes]}."""
    import time
    from concurrent.futures import ThreadPoolExecutor, wait
    t0 = time.time()
    now = now or datetime.now(timezone.utc)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rss = ET.fromstring(http_get(FEED))
    links = [(_text(it, "link") or _text(it, "guid")) for it in _find_all(rss, "item")]
    links = [l for l in links if l]
    nuevo = {u: cache[u] for u in links if u in cache}
    faltan = [u for u in links if u not in cache]
    errores = []

    def bajar(u):
        try:
            return u, parse_cap(http_get(u, retries=1))
        except Exception as e:
            errores.append(f"{u}: {e}")
            return u, None

    ex = ThreadPoolExecutor(8)
    futs = [ex.submit(bajar, u) for u in faltan]
    done, _ = wait(futs, timeout=max(5, budget_s - (time.time() - t0)))
    ex.shutdown(wait=False, cancel_futures=True)
    for f in done:
        u, avisos = f.result()
        if avisos is not None:
            nuevo[u] = avisos
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(nuevo, ensure_ascii=False))
    print(f"[alertas] {len(links)} mensajes en el feed, {len(nuevo)} leídos "
          f"({len(faltan) - len(done)} quedan para la próxima)", flush=True)
    if errores:
        print(f"[alertas] {len(errores)} con error, por ejemplo: {errores[0][:200]}", flush=True)
    return filtrar(nuevo, now)


def filtrar(mensajes, now):
    res = {k: [] for k in config.LOCATIONS}
    vistos = set()
    for url, avisos in mensajes.items():
        for a in avisos:
            a = {**a, "tipo": "corto" if "cortoplazo" in url else "alerta"}
            if not a.get("desde"):   # mensajes viejos de la caché: la hora sale del nombre del archivo
                import re
                m = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})(\d{2})", url)
                if m:
                    y, mo, d, hh, mi = m.groups()
                    a["desde"] = f"{y}-{mo}-{d}T{hh}:{mi}:00+00:00"
            hasta = _parse_time(a["hasta"])
            if hasta and hasta < now:
                continue
            for loc in res:
                clave = (loc, a["titulo"], a["nivel"], a["hasta"])
                if clave not in vistos and toca(a, loc):
                    vistos.add(clave)
                    res[loc].append({k: a[k] for k in ("evento", "titulo", "descripcion", "nivel", "desde", "hasta", "tipo")})
    for loc in res:
        res[loc].sort(key=lambda a: -NIVELES.get(a["nivel"], 0))
    return res


def guardar(res):
    (config.DATA / "alertas.json").write_text(json.dumps(res, ensure_ascii=False))


def cargar():
    p = config.DATA / "alertas.json"
    return json.loads(p.read_text()) if p.exists() else {}
