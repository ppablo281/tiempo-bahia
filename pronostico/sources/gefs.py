"""NOAA GEFS (ensamble de 31 escenarios) desde el bucket público de AWS.
Se bajan sólo los bytes de lluvia y temperatura de cada archivo usando el
índice .idx (pedidos por rango), así no hace falta bajar el archivo entero."""
from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from .. import config
from ..common import http_get, grib_points, messages_to_frames

BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
WANTED = [("APCP", "surface"), ("TMP", "2 m above ground")]
CYCLE_DELAY_H = 6


def _path(init, member, fh):
    d, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    name = "gec00" if member == 0 else f"gep{member:02d}"
    return f"{BASE}/gefs.{d}/{hh}/atmos/pgrb2ap5/{name}.t{hh}z.pgrb2a.0p50.f{fh:03d}"


def _ranges(idx_text):
    lines = [l.split(":") for l in idx_text.strip().splitlines()]
    out = []
    for i, p in enumerate(lines):
        if len(p) < 5:
            continue
        var, level = p[3], p[4]
        if (var, level) in WANTED:
            start = int(p[1])
            end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else ""
            out.append((start, end))
    return out


def _fetch_one(args):
    init, member, fh, tmp = args
    url = _path(init, member, fh)
    idx = http_get(url + ".idx", ok404=True)
    if idx is None:
        return {}
    chunks = []
    for a, b in _ranges(idx.decode()):
        chunks.append(http_get(url, headers={"Range": f"bytes={a}-{b}"}))
    p = f"{tmp}/m{member:02d}_f{fh:03d}.grb2"
    with open(p, "wb") as f:
        f.write(b"".join(chunks))
    pts = {k: (L["lat"], L["lon"]) for k, L in config.LOCATIONS.items()}
    res = grib_points(p, pts)
    for ms in res.values():
        for m in ms:
            m["number"] = member
    return res


def candidate_inits(now):
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(4)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=CYCLE_DELAY_H)]


def is_available(init):
    last = config.HORIZON_H - config.HORIZON_H % 6
    member = config.GEFS_MEMBERS - 1
    return http_get(_path(init, member, last) + ".idx", ok404=True) is not None


def fetch(init):
    """Devuelve {localidad: {miembro: DataFrame horario}}."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(init, m, fh, tmp)
                for m in range(config.GEFS_MEMBERS)
                for fh in range(config.GEFS_STEP_H, config.HORIZON_H + 1, config.GEFS_STEP_H)
                if fh <= config.HORARIO_H or fh % 6 == 0]   # después de 5 días, cada 6 h
        msgs = {k: [] for k in config.LOCATIONS}
        with ThreadPoolExecutor(12) as ex:
            for r in ex.map(_fetch_one, jobs):
                for k, ms in (r or {}).items():
                    msgs[k] += ms
    return {k: messages_to_frames(ms, init, tp_to_mm=1.0) for k, ms in msgs.items() if ms}
