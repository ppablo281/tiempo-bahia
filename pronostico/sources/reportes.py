"""Reportes de aguavivas que manda la gente desde el botón "Vi aguavivas".

El botón completa un formulario de Google; las respuestas caen en una planilla
publicada como CSV (Archivo > Compartir > Publicar en la web > CSV). La URL de
ese CSV va en config.AGUAVIVAS_CSV. Columnas: marca temporal, lugar, cantidad."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone

from .. import config
from ..common import http_get

ARCHIVO = config.DATA / "reportes_aguavivas.json"


def _fecha(txt):
    txt = txt.strip()
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(txt, fmt).replace(tzinfo=config.TZ)
        except ValueError:
            continue
    return None


def parse(csv_text, now):
    filas = list(csv.reader(io.StringIO(csv_text)))
    out = []
    for f in filas[1:]:
        if len(f) < 3:
            continue
        t = _fecha(f[0])
        if not t or now - t > timedelta(days=3):
            continue
        lugar = f[1].strip().lower()
        loc = "mh" if "monte" in lugar else ("bb" if "bah" in lugar else None)
        if not loc:
            continue
        cant = "muchas" if "much" in f[2].lower() else "pocas"
        out.append({"loc": loc, "hora": t.astimezone(timezone.utc).isoformat(), "cantidad": cant})
    return out


def fetch(now=None):
    now = now or datetime.now(timezone.utc)
    if not config.AGUAVIVAS_CSV:
        return []
    texto = http_get(config.AGUAVIVAS_CSV).decode("utf-8", "replace")
    res = parse(texto, now)
    ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVO.write_text(json.dumps(res))
    return res


def cargar(loc):
    if not ARCHIVO.exists():
        return []
    out = []
    for r in json.loads(ARCHIVO.read_text()):
        if r["loc"] == loc:
            r = dict(r)
            r["hora"] = datetime.fromisoformat(r["hora"])
            out.append(r)
    return out
