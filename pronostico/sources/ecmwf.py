"""ECMWF open data (licencia CC-BY-4.0): modelo físico IFS y modelo de IA AIFS.
Se usa el paquete oficial ecmwf-opendata, que baja sólo los campos pedidos."""
from __future__ import annotations

import tempfile
from datetime import timedelta

from .. import config
from ..common import grib_points, messages_to_frames

PARAMS = ["2t", "2d", "10u", "10v", "tp", "tcc", "msl"]
PARAMS_MIN = ["2t", "2d", "10u", "10v", "tp", "msl"]

MODELS = {
    # modelo propio -> (modelo ecmwf-opendata, paso en horas, demora aprox.)
    "ecmwf_ifs": ("ifs", 3, 7.5),
    "ecmwf_aifs": ("aifs-single", 6, 5.0),
}
# el IFS da la lluvia en metros; el AIFS ya viene en mm (kg/m²)
TP_TO_MM = {"ecmwf_ifs": 1000.0, "ecmwf_aifs": 1.0}


def _steps(model, init):
    _, step, _ = MODELS[model]
    max_h = config.HORIZON_H
    if model == "ecmwf_ifs" and init.hour in (6, 18):
        max_h = min(max_h, 90)
    # el IFS va cada 3 h hasta 144 h y después cada 6 h
    return [h for h in range(0, max_h + 1, step) if h <= 144 or h % 6 == 0]


SOURCES = ["ecmwf", "azure", "aws"]  # servidor oficial primero; AWS a veces devuelve 503
_source_ok = {}


def _client(model, source=None):
    from ecmwf.opendata import Client
    return Client(source=source or _source_ok.get(model, SOURCES[0]),
                  model=MODELS[model][0], resol="0p25")


def candidate_inits(model, now):
    delay = MODELS[model][2]
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(4)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=delay)]


def is_available(model, init):
    for src in SOURCES:
        try:
            c = _client(model, src)
            latest = c.latest(type="fc", step=_steps(model, init)[-1], param="2t")
            _source_ok[model] = src
            print(f"[{model}] usando servidor {src}", flush=True)
            return latest.replace(tzinfo=init.tzinfo) >= init
        except Exception as e:
            print(f"[{model}] servidor {src} no responde: {e}", flush=True)
    return False


def fetch(model, init):
    c = _client(model)
    with tempfile.TemporaryDirectory() as tmp:
        target = f"{tmp}/{model}.grib2"
        req = dict(date=init.strftime("%Y%m%d"), time=init.hour, type="fc",
                   step=_steps(model, init), target=target)
        try:
            c.retrieve(param=PARAMS, **req)
        except Exception:
            # algunos parámetros (ej. nubosidad en AIFS) pueden no estar
            c.retrieve(param=PARAMS_MIN, **req)
        pts = {k: (L["lat"], L["lon"]) for k, L in config.LOCATIONS.items()}
        res = grib_points(target, pts)
    out = {}
    for k, ms in res.items():
        fr = messages_to_frames(ms, init, tp_to_mm=TP_TO_MM[model]).get(0)
        if fr is not None:
            out[k] = fr
    return out
