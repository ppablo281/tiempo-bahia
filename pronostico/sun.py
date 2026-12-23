"""Posición del sol (algoritmo simplificado de NOAA) para día/noche y
salida/puesta del sol."""
import math
from datetime import datetime, timedelta, timezone


def _decl_eqtime(dt):
    doy = dt.timetuple().tm_yday
    g = 2 * math.pi / 365 * (doy - 1 + (dt.hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    return decl, eqtime


def elevation(dt_utc, lat, lon):
    decl, eqtime = _decl_eqtime(dt_utc)
    minutes = dt_utc.hour * 60 + dt_utc.minute + eqtime + 4 * lon
    ha = math.radians(minutes / 4 - 180)
    la = math.radians(lat)
    cosz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1, min(1, cosz))))


def sunrise_sunset(day, lat, lon):
    """day: date local. Devuelve (salida, puesta) en UTC."""
    noon = datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc)
    decl, eqtime = _decl_eqtime(noon)
    la = math.radians(lat)
    cos_ha = (math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(decl))
              - math.tan(la) * math.tan(decl))
    ha = math.degrees(math.acos(max(-1, min(1, cos_ha))))
    rise = 720 - 4 * (lon + ha) - eqtime
    sset = 720 - 4 * (lon - ha) - eqtime
    base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return base + timedelta(minutes=rise), base + timedelta(minutes=sset)
