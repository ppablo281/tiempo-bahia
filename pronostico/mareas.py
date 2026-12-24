"""Mareas astronómicas con el modelo global EOT20 (DGFI-TUM, CC BY 4.0,
https://doi.org/10.17882/79489), calculadas con pyTMD.

EOT20 se baja una sola vez (un zip de ~2 GB desde SEANOE). Con él se calcula la
marea de los próximos ~400 días en el punto de cada playa y se guarda un archivo
chico en data/. Mientras ese archivo cubra el próximo mes, no se vuelve a bajar
nada. Las alturas son respecto del nivel medio del mar (no del cero de las
tablas del SHN), así que lo que importa son los horarios y la diferencia."""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

EOT20_ZIP = "https://www.seanoe.org/data/00683/79489/data/85762.zip"
DIAS = 400
PASO_MIN = 10


def archivo(loc):
    return config.DATA / f"mareas_{loc}.json"


def _descargar_eot20(destino: Path):
    """Baja el zip de EOT20 y deja sólo los archivos de marea oceánica en
    destino/EOT20/ocean_tides/, que es donde los busca pyTMD."""
    import requests
    out = destino / "EOT20" / "ocean_tides"
    out.mkdir(parents=True, exist_ok=True)
    zpath = destino / "eot20.zip"
    print("[mareas] bajando EOT20 (~2 GB, una sola vez)...", flush=True)
    with requests.get(EOT20_ZIP, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)

    def extraer(zf):
        nombres = zf.namelist()
        n = 0
        for name in nombres:
            low = name.lower()
            if low.endswith(".zip") and ("ocean" in low or len(nombres) < 6):
                with zf.open(name) as inner, tempfile.TemporaryFile() as tmp:
                    shutil.copyfileobj(inner, tmp)
                    tmp.seek(0)
                    n += extraer(zipfile.ZipFile(tmp))
            elif "ocean_tides" in low and low.endswith((".nc", ".nc.gz")):
                with zf.open(name) as src, open(out / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
        if n == 0:
            print(f"[mareas] contenido del zip: {nombres[:20]}", flush=True)
        return n

    with zipfile.ZipFile(zpath) as zf:
        n = extraer(zf)
    zpath.unlink()
    print(f"[mareas] {n} componentes de marea extraídos", flush=True)
    return n


def _extremos(t, h):
    """Pleamares y bajamares: máximos y mínimos locales de la serie."""
    ext = []
    for i in range(1, len(h) - 1):
        if h[i] >= h[i - 1] and h[i] > h[i + 1]:
            ext.append((t[i], "pleamar", h[i]))
        elif h[i] <= h[i - 1] and h[i] < h[i + 1]:
            ext.append((t[i], "bajamar", h[i]))
    return ext


def calcular(now=None, directorio=None):
    """Calcula y guarda la marea de cada playa. Devuelve las localidades hechas."""
    import pyTMD.compute
    now = now or datetime.now(timezone.utc)
    t0 = now.replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
    tiempos = pd.date_range(t0, t0 + timedelta(days=DIAS), freq=f"{PASO_MIN}min", tz="UTC")
    hechas = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(directorio) if directorio else Path(tmp)
        if not (base / "EOT20" / "ocean_tides").exists():
            if _descargar_eot20(base) == 0:
                raise RuntimeError("el zip de EOT20 no trajo archivos de marea oceánica")
        for loc, L in config.LOCATIONS.items():
            if not L.get("playa"):
                continue
            dt = tiempos.tz_convert(None).values.astype("datetime64[ns]")
            h = pyTMD.compute.tide_elevations(
                np.array([L["lon"]]), np.array([L["lat"]]), dt,
                directory=base, model="EOT20", type="time series",
                standard="datetime", extrapolate=True, cutoff=30.0)
            h = np.asarray(h).squeeze().astype(float)  # pyTMD ya devuelve metros
            if np.isnan(h).all():
                raise RuntimeError(f"EOT20 no tiene datos cerca de {L['nombre']}")
            ext = _extremos(tiempos, h)
            horarias = pd.Series(h, index=tiempos).resample("1h").mean()
            data = {
                "fuente": "EOT20 (DGFI-TUM), calculado con pyTMD",
                "generado": now.isoformat(),
                "hasta": tiempos[-1].isoformat(),
                "horaria": {t.strftime("%Y-%m-%dT%H:%MZ"): round(float(v), 2) for t, v in horarias.items()},
                "extremos": [{"t": t.strftime("%Y-%m-%dT%H:%MZ"), "tipo": tipo, "h": round(float(v), 2)}
                             for t, tipo, v in ext],
            }
            archivo(loc).parent.mkdir(parents=True, exist_ok=True)
            archivo(loc).write_text(json.dumps(data))
            hechas.append(loc)
            print(f"[mareas] {L['nombre']}: {len(ext)} pleamares/bajamares hasta {tiempos[-1]:%d/%m/%Y}", flush=True)
    return hechas


def hace_falta(now):
    for loc, L in config.LOCATIONS.items():
        if not L.get("playa"):
            continue
        p = archivo(loc)
        if not p.exists():
            return True
        hasta = datetime.fromisoformat(json.loads(p.read_text())["hasta"])
        if hasta - now < timedelta(days=30):
            return True
    return False


def cargar(loc):
    p = archivo(loc)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    # pasar al mismo cero que las tablas del SHN
    z0 = config.LOCATIONS[loc].get("marea_nivel_medio", 0.0)
    d["extremos"] = [{**e, "t": pd.Timestamp(e["t"]), "h": round(e["h"] + z0, 1)} for e in d["extremos"]]
    d["horaria"] = pd.Series({pd.Timestamp(k): v + z0 for k, v in d["horaria"].items()})
    return d
