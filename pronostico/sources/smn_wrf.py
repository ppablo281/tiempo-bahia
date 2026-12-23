"""WRF determinístico del SMN (4 km) desde el bucket público s3://smn-ar-wrf
(licencia CC BY 2.5 Argentina). Cada hora de pronóstico es un NetCDF de toda
Argentina; se lee sólo el punto de grilla de Bahía Blanca."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd

from .. import config
from ..common import td_from_t_rh, COLUMNS

BUCKET = "smn-ar-wrf"
HTTP = "https://smn-ar-wrf.s3.us-west-2.amazonaws.com"
MAX_LEAD = 72
CYCLE_DELAY_H = 5
INDEX_CACHE = config.DATA / "smn_wrf_index.json"


def _key(init, lead):
    d = init.strftime("%Y%m%d")
    return (f"DATA/WRF/DET/{init:%Y}/{init:%m}/{init:%d}/{init:%H}/"
            f"WRFDETAR_01H_{d}_{init:%H}_{lead:03d}.nc")


def _grid_index(ds):
    """Busca el punto de la grilla Lambert más cercano a la estación y lo cachea."""
    if INDEX_CACHE.exists():
        c = json.loads(INDEX_CACHE.read_text())
        return c["iy"], c["ix"]
    lat = np.asarray(ds["lat"]).squeeze()
    lon = np.asarray(ds["lon"]).squeeze()
    d2 = (lat - config.LAT) ** 2 + ((lon - config.LON) * np.cos(np.radians(config.LAT))) ** 2
    iy, ix = np.unravel_index(np.nanargmin(d2), d2.shape)
    INDEX_CACHE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_CACHE.write_text(json.dumps({"iy": int(iy), "ix": int(ix),
                                       "lat": float(lat[iy, ix]), "lon": float(lon[iy, ix])}))
    return int(iy), int(ix)


_first_error = []


def _download(key, dest):
    """Baja un archivo del bucket por HTTPS (unos 35 MB por hora de pronóstico)."""
    import requests
    with requests.get(f"{HTTP}/{key}", stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def _read_lead(args):
    fs, init, lead = args
    import os
    import tempfile
    import xarray as xr
    fd, tmp = tempfile.mkstemp(suffix=".nc")
    os.close(fd)
    try:
        _download(_key(init, lead), tmp)
        with xr.open_dataset(tmp, engine="netcdf4") as ds:
            if lead == 0:
                print(f"[smn_wrf] variables: {sorted(ds.data_vars)[:25]}", flush=True)
            iy, ix = _grid_index(ds)

            def val(name):
                if name not in ds:
                    return np.nan
                a = ds[name]
                return float(a.isel({a.dims[-2]: iy, a.dims[-1]: ix}).values.squeeze())

            row = {"lead_h": lead, "t2m": val("T2"), "rh": val("HR2"), "precip": val("PP"),
                   "wspd": val("magViento10") * 3.6, "wdir": val("dirViento10"),
                   "psfc": val("PSFC")}
        return row
    except Exception as e:
        if not _first_error:
            _first_error.append(f"lead {lead}: {type(e).__name__}: {e}")
        return None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def candidate_inits(now):
    base = now.replace(minute=0, second=0, microsecond=0)
    base = base.replace(hour=base.hour - base.hour % 6)
    return [base - timedelta(hours=6 * i) for i in range(5)
            if base - timedelta(hours=6 * i) <= now - timedelta(hours=CYCLE_DELAY_H)]


def is_available(init):
    import requests
    try:
        return requests.head(f"{HTTP}/{_key(init, MAX_LEAD)}", timeout=30).status_code == 200
    except requests.RequestException:
        return False


def fetch(init):
    _first_error.clear()
    first = _read_lead((None, init, 0))   # calcula y guarda el índice de grilla
    with ThreadPoolExecutor(6) as ex:
        rows = [first] + list(ex.map(_read_lead, [(None, init, l) for l in range(1, MAX_LEAD + 1)]))
    rows = [r for r in rows if r]
    print(f"[smn_wrf] {len(rows)} horas leídas", flush=True)
    if _first_error:
        print(f"[smn_wrf] primer error: {_first_error[0]}", flush=True)
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("lead_h")
    df["td2m"] = td_from_t_rh(df["t2m"], df["rh"])
    if df["psfc"].median() > 2000:  # viene en Pa
        df["psfc"] = df["psfc"] / 100
    # presión al nivel del mar aproximada (estación a ~75 m)
    df["mslp"] = df["psfc"] * np.exp(75 / (29.3 * (df["t2m"] + 273.15)))
    df["valid"] = [init + timedelta(hours=int(h)) for h in df["lead_h"]]
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    return df[["valid", "lead_h"] + COLUMNS].reset_index(drop=True)
