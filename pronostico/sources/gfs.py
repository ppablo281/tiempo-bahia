"""NOAA GFS 0.25° hora por hora, recortado alrededor de Bahía Blanca con el
filtro de NOMADS (baja sólo unos KB por hora de pronóstico)."""
from __future__ import annotations

import tempfile
import time
from datetime import timedelta
from urllib.parse import urlencode

from .. import config
from ..common import http_get, grib_points, messages_to_frames, all_points

BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25_1hr.pl"
BASE_3H = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"   # después de 120 h, cada 3 h
VARS = ["TMP", "DPT", "UGRD", "VGRD", "GUST", "APCP", "TCDC", "CAPE", "PRMSL"]
LEVELS = ["2_m_above_ground", "10_m_above_ground", "surface",
          "entire_atmosphere", "mean_sea_level"]
CYCLE_DELAY_H = 4.5   # el GFS completa ~4.5 h después de la hora de inicio
STEP_PAUSE_S = 0.7    # NOMADS bloquea si superás ~120 pedidos por minuto


def _url(init, fh):
    d, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    pts = all_points().values()
    lats, lons = [p[0] for p in pts], [p[1] % 360 for p in pts]
    q = {"dir": f"/gfs.{d}/{hh}/atmos", "file": f"gfs.t{hh}z.pgrb2.0p25.f{fh:03d}",
         "subregion": "", "toplat": max(lats) + 0.75, "bottomlat": min(lats) - 0.75,
         "leftlon": min(lons) - 0.75, "rightlon": max(lons) + 0.75}
    for v in VARS:
        q[f"var_{v}"] = "on"
    for lv in LEVELS:
        q[f"lev_{lv}"] = "on"
    return (BASE if fh <= config.HORARIO_H else BASE_3H) + "?" + urlencode(q)


def candidate_inits(now):
    """Corridas posibles, de la más nueva a la más vieja."""
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(4)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=CYCLE_DELAY_H)]


def is_available(init):
    return http_get(_url(init, config.HORARIO_H), ok404=True) is not None


def fetch(init):
    """Devuelve {punto: DataFrame}: 'bb', 'mh' y 'mh_mar' (con temperatura del agua)."""
    pts = all_points()
    msgs = {k: [] for k in pts}
    with tempfile.TemporaryDirectory() as tmp:
        for fh in list(range(0, config.HORARIO_H + 1)) + list(range(config.HORARIO_H + 3, config.HORIZON_H + 1, 3)):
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
        fr = messages_to_frames(ms, init, tp_to_mm=1.0).get(0)
        if fr is not None:
            out[k] = fr
    return out
