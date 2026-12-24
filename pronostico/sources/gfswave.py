"""Olas: NOAA GFS-Wave (WAVEWATCH III) global 0.25°, recortado frente a
Monte Hermoso con el filtro de NOMADS. Altura significativa, período y dirección."""
from __future__ import annotations

import tempfile
import time
from datetime import timedelta
from urllib.parse import urlencode

from .. import config
from ..common import http_get, grib_points, messages_to_frames

BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfswave.pl"
VARS = ["HTSGW", "PERPW", "DIRPW"]
CYCLE_DELAY_H = 5
STEP_H = 3
STEP_PAUSE_S = 0.7


def _points():
    return {f"{k}_mar": L["mar"] for k, L in config.LOCATIONS.items() if L.get("mar")}


def _url(init, fh):
    d, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    pts = list(_points().values())
    lats, lons = [p[0] for p in pts], [p[1] % 360 for p in pts]
    q = {"dir": f"/gfs.{d}/{hh}/wave/gridded", "file": f"gfswave.t{hh}z.global.0p25.f{fh:03d}.grib2",
         "lev_surface": "on", "subregion": "", "toplat": max(lats) + 1, "bottomlat": min(lats) - 1,
         "leftlon": min(lons) - 1, "rightlon": max(lons) + 1}
    for v in VARS:
        q[f"var_{v}"] = "on"
    return BASE + "?" + urlencode(q)


def candidate_inits(now):
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(4)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=CYCLE_DELAY_H)]


def is_available(init):
    last = config.HORIZON_H - config.HORIZON_H % STEP_H
    return http_get(_url(init, last), ok404=True) is not None


def fetch(init):
    """Devuelve {'mh_mar': DataFrame con olas, periodo y dir_olas}."""
    pts = _points()
    msgs = {k: [] for k in pts}
    with tempfile.TemporaryDirectory() as tmp:
        for fh in range(0, config.HORIZON_H + 1, STEP_H):
            data = http_get(_url(init, fh), ok404=True)
            if data is None:
                continue
            p = f"{tmp}/f{fh:03d}.grb2"
            with open(p, "wb") as f:
                f.write(data)
            for k, ms in grib_points(p, pts).items():
                msgs[k] += ms
            time.sleep(STEP_PAUSE_S)
    out = {}
    for k, ms in msgs.items():
        fr = messages_to_frames(ms, init).get(0)
        if fr is not None:
            out[k] = fr
    return out
