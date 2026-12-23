"""NOAA GFS 0.25° hora por hora, recortado alrededor de Bahía Blanca con el
filtro de NOMADS (baja sólo unos KB por hora de pronóstico)."""
from __future__ import annotations

import tempfile
import time
from datetime import timedelta
from urllib.parse import urlencode

from .. import config
from ..common import http_get, grib_point_messages, messages_to_frames

BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25_1hr.pl"
VARS = ["TMP", "DPT", "UGRD", "VGRD", "GUST", "APCP", "TCDC", "CAPE", "PRMSL"]
LEVELS = ["2_m_above_ground", "10_m_above_ground", "surface",
          "entire_atmosphere", "mean_sea_level"]
CYCLE_DELAY_H = 4.5   # el GFS completa ~4.5 h después de la hora de inicio
STEP_PAUSE_S = 0.7    # NOMADS bloquea si superás ~120 pedidos por minuto


def _url(init, fh):
    d, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    lon0 = (config.LON - 1.0) % 360
    q = {"dir": f"/gfs.{d}/{hh}/atmos", "file": f"gfs.t{hh}z.pgrb2.0p25.f{fh:03d}",
         "subregion": "", "toplat": config.LAT + 1, "bottomlat": config.LAT - 1,
         "leftlon": lon0, "rightlon": lon0 + 2}
    for v in VARS:
        q[f"var_{v}"] = "on"
    for lv in LEVELS:
        q[f"lev_{lv}"] = "on"
    return BASE + "?" + urlencode(q)


def candidate_inits(now):
    """Corridas posibles, de la más nueva a la más vieja."""
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(4)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=CYCLE_DELAY_H)]


def is_available(init):
    return http_get(_url(init, config.HORIZON_H), ok404=True) is not None


def fetch(init):
    msgs = []
    with tempfile.TemporaryDirectory() as tmp:
        for fh in range(0, config.HORIZON_H + 1):
            data = http_get(_url(init, fh), ok404=True)
            if data is None:
                continue
            p = f"{tmp}/f{fh:03d}.grb2"
            with open(p, "wb") as f:
                f.write(data)
            msgs += grib_point_messages(p)
            time.sleep(STEP_PAUSE_S)
    frames = messages_to_frames(msgs, init, tp_to_mm=1.0)
    return frames.get(0)
