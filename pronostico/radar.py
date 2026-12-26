"""Radar satelital: nubes y lluvia estimada del GOES-19 cada 10 minutos, con
pronóstico de las próximas 2 horas por extrapolación con flujo óptico (OpenCV).

Fuentes (NOAA, bucket público s3://noaa-goes19):
  - ABI-L2-RRQPEF: lluvia estimada (mm/h), disco completo cada 10 min, 2 km.
  - ABI-L2-CMIPF banda 13 (10,3 µm): temperatura de brillo de las nubes, de día
    y de noche. Se usa para dibujar las nubes y para calcular el movimiento.

Corre en un ciclo: cada 10 minutos busca la imagen nueva, recalcula y publica
las imágenes en la rama "radar" del repo (la app las lee de ahí).

    python -m pronostico.radar --minutos 330
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

BUCKET = "https://noaa-goes19.s3.amazonaws.com"
# zona: Bahía Blanca, Monte Hermoso y lo que viene desde el oeste y el sudoeste
SUR, NORTE, OESTE, ESTE = -40.6, -37.0, -64.6, -59.4
ANCHO = 420                     # píxeles de las imágenes (el alto sale de la proyección)
PASADO = 9                      # cuadros observados (1 h 30 min)
FUTURO = 12                     # cuadros de pronóstico de 10 min (2 h)
SALIDA = Path("radar_out")
RAYOS_MIN = 90                  # minutos de rayos que se guardan (lo mismo que se ve del pasado)
RAYOS_CERCA_MIN = 30            # para el aviso "tormenta eléctrica cerca"
RAYOS_POR_CUADRO = 350          # tope de rayos por cuadro de 10 min (para que el mapa no se trabe)
PUNTOS = {"bb": (-38.725, -62.1693), "mh": (-38.985, -61.295)}
RADIO_KM = 12                   # "lluvia sobre la ciudad": dentro de este radio
MEMORIA = Path("radar_cache")   # cuadros ya procesados (para no rebajarlos)

_s = requests.Session()
_s.headers["User-Agent"] = "pronostico-bahia-blanca/1.0"


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------- grilla
def grilla():
    """Grilla regular en Mercator (para que calce con el mapa web)."""
    def merc(lat):
        return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))

    lons = np.linspace(OESTE, ESTE, ANCHO)
    y0, y1 = merc(SUR), merc(NORTE)
    alto = int(round(ANCHO * (y1 - y0) / np.radians(ESTE - OESTE)))
    ys = np.linspace(y1, y0, alto)                       # de norte a sur
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - np.pi / 2)
    return np.meshgrid(lons, lats)


def latlon_a_goes(lon, lat, proj):
    """Fórmula de la grilla fija del GOES (PUG vol. 3): lat/lon -> ángulos x, y (rad)."""
    req, rpol = proj["semi_major_axis"], proj["semi_minor_axis"]
    H = proj["perspective_point_height"] + req
    lon0 = np.radians(proj["longitude_of_projection_origin"])
    lat, lon = np.radians(lat), np.radians(lon)
    e2 = (req ** 2 - rpol ** 2) / req ** 2
    phic = np.arctan((rpol ** 2 / req ** 2) * np.tan(lat))
    rc = rpol / np.sqrt(1 - e2 * np.cos(phic) ** 2)
    sx = H - rc * np.cos(phic) * np.cos(lon - lon0)
    sy = -rc * np.cos(phic) * np.sin(lon - lon0)
    sz = rc * np.sin(phic)
    y = np.arctan(sz / sx)
    x = np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2))
    return x, y


def recortar(path, var):
    """Lee un archivo del GOES y devuelve la variable en nuestra grilla."""
    import xarray as xr
    with xr.open_dataset(path) as ds:
        p = ds["goes_imager_projection"].attrs
        proj = {k: float(np.atleast_1d(p[k])[0]) for k in
                ("semi_major_axis", "semi_minor_axis", "perspective_point_height",
                 "longitude_of_projection_origin")}
        LON, LAT = grilla()
        gx, gy = latlon_a_goes(LON, LAT, proj)
        xs, ys = ds["x"].values, ds["y"].values        # radianes; x crece, y decrece
        fc = (gx - xs[0]) / (xs[1] - xs[0])               # índices (con decimales) de cada punto
        fr = (gy - ys[0]) / (ys[1] - ys[0])
        c0, c1 = int(max(np.floor(np.nanmin(fc)) - 2, 0)), int(min(np.ceil(np.nanmax(fc)) + 3, len(xs)))
        r0, r1 = int(max(np.floor(np.nanmin(fr)) - 2, 0)), int(min(np.ceil(np.nanmax(fr)) + 3, len(ys)))
        # sólo leemos ese rectángulo, no el disco entero
        sub = ds[var].isel(x=slice(c0, c1), y=slice(r0, r1)).values.astype("float32")
    ci = np.clip(np.round(fc - c0).astype(int), 0, sub.shape[1] - 1)
    ri = np.clip(np.round(fr - r0).astype(int), 0, sub.shape[0] - 1)
    return sub[ri, ci]


# ---------------------------------------------------------------- archivos
_RE_T = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})")


def _hora_archivo(nombre):
    m = _RE_T.search(nombre)
    y, doy, hh, mm = map(int, m.groups())
    return datetime(y, 1, 1, hh, mm, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def listar(producto, desde, banda=None):
    """Archivos del producto desde una hora dada: [(hora, clave)]."""
    out = []
    t = desde.replace(minute=0, second=0, microsecond=0)
    while t <= datetime.now(timezone.utc):
        prefijo = f"{producto}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/"
        r = _s.get(f"{BUCKET}/?list-type=2&prefix={prefijo}", timeout=30)
        for key in re.findall(r"<Key>([^<]+)</Key>", r.text):
            if banda and f"M6C{banda:02d}_" not in key and f"C{banda:02d}_G" not in key:
                continue
            ht = _hora_archivo(key)
            if ht >= desde:
                out.append((ht, key))
        t += timedelta(hours=1)
    return sorted(out)


def bajar(key, dest):
    with _s.get(f"{BUCKET}/{key}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for c in r.iter_content(1 << 20):
                f.write(c)


def cuadro(hora, keys):
    """Devuelve (nubes_K, lluvia_mmh) en la grilla para una hora; usa la memoria."""
    MEMORIA.mkdir(exist_ok=True)
    cache = MEMORIA / f"{hora:%Y%m%d%H%M}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["nubes"], z["lluvia"]
    nubes = lluvia = None
    with tempfile.TemporaryDirectory() as tmp:
        if keys.get("ir"):
            p = f"{tmp}/ir.nc"
            bajar(keys["ir"], p)
            nubes = recortar(p, "CMI")
        if keys.get("rr"):
            p = f"{tmp}/rr.nc"
            bajar(keys["rr"], p)
            lluvia = recortar(p, "RRQPE")
    shape = (nubes if nubes is not None else lluvia).shape
    nubes = nubes if nubes is not None else np.full(shape, np.nan, "float32")
    lluvia = lluvia if lluvia is not None else np.full(shape, np.nan, "float32")
    np.savez_compressed(cache, nubes=nubes, lluvia=lluvia)
    return nubes, lluvia


def lluvia_ir(nubes_k):
    """Lluvia estimada con la temperatura de brillo de las nubes (Auto-Estimator de
    NOAA/NESDIS, Vicente et al. 1998): R = 1.1183e11 · exp(-3.6382e-2 · T^1.2) mm/h.
    El método solo exagera con los mantos de nubes altas (cirros, yunques viejos), que
    son fríos pero parejos y no llueven. Por eso sólo cuenta los núcleos: zonas más frías
    que su entorno y bajo 225 K (nubes que crecen) o muy frías (< 212 K, tormenta profunda)."""
    import cv2
    t = np.nan_to_num(nubes_k, nan=300.0).astype("float32")
    r = 1.1183e11 * np.exp(-3.6382e-2 * np.power(t.astype("float64"), 1.2))
    entorno = cv2.GaussianBlur(t, (0, 0), 8)
    nucleo = (t < 212.0) | ((t < 225.0) & (t < entorno - 4.0))
    r[~nucleo] = 0.0
    return np.clip(r, 0, 100).astype("float32")


# ---------------------------------------------------------------- rayos (GLM)
_RE_GLM = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def _glm_hora(key):
    y, doy, hh, mm, ss = map(int, _RE_GLM.search(key).groups())
    return datetime(y, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def _glm_bajar(key):
    """Baja un archivo GLM (en paralelo: sólo red, nada de netCDF)."""
    c = MEMORIA / "glm" / (Path(key).name + ".json")
    if c.exists():
        return key, None
    r = _s.get(f"{BUCKET}/{key}", timeout=60)
    r.raise_for_status()
    return key, r.content


def _glm_leer(key, contenido):
    """Rayos (flashes) de un archivo GLM de 20 s, sólo los de nuestra zona. Usa la memoria.
    Se llama de a uno: la librería netCDF/HDF5 no se banca varios hilos a la vez."""
    import netCDF4
    d = MEMORIA / "glm"
    c = d / (Path(key).name + ".json")
    if contenido is None:
        return json.loads(c.read_text())
    with netCDF4.Dataset("glm", memory=contenido) as ds:
        lat = np.asarray(ds["flash_lat"][:], dtype="float64")
        lon = np.asarray(ds["flash_lon"][:], dtype="float64")
    m = (lat >= SUR - 0.5) & (lat <= NORTE + 0.5) & (lon >= OESTE - 0.5) & (lon <= ESTE + 0.5)
    t = _glm_hora(key).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = [[t, round(float(a), 3), round(float(b), 3)] for a, b in zip(lat[m], lon[m])]
    c.write_text(json.dumps(out))
    return out


def rayos():
    """Rayos de los últimos RAYOS_MIN minutos en la zona: [[hora, lat, lon], ...]."""
    from concurrent.futures import ThreadPoolExecutor
    desde = datetime.now(timezone.utc) - timedelta(minutes=RAYOS_MIN)
    keys = [k for _, k in listar("GLM-L2-LCFA", desde - timedelta(minutes=1))
            if _glm_hora(k) >= desde]
    (MEMORIA / "glm").mkdir(parents=True, exist_ok=True)
    out = []
    with ThreadPoolExecutor(8) as ex:
        bajados = list(ex.map(lambda k: _ok(_glm_bajar, k), keys))
    for b in bajados:
        if b:
            out += _ok(_glm_leer, *b) or []
    # limpiar memoria vieja
    for p in (MEMORIA / "glm").glob("*.json") if (MEMORIA / "glm").exists() else []:
        if p.stat().st_mtime < time.time() - 3600:
            p.unlink()
    log(f"[rayos] {len(keys)} archivos GLM, {len(out)} rayos en la zona")
    return out, len(keys)


def _ok(f, *a):
    try:
        return f(*a)
    except Exception as e:
        log(f"[rayos] {type(e).__name__}: {e}")
        return None


def _km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def resumen_puntos(lluvia_obs, lluvia_pron, ult, ray, ahora, nubes_obs=None):
    """Para cada ciudad: ¿llueve ahora?, ¿cuándo llega la lluvia?, ¿hay rayos cerca?"""
    LON, LAT = grilla()
    lluvia_obs = np.nan_to_num(lluvia_obs)
    lluvia_pron = [np.nan_to_num(l) for l in lluvia_pron]
    out = {}
    for loc, (la, lo) in PUNTOS.items():
        d = _km(la, lo, LAT, LON)
        cerca, zona = d <= RADIO_KM, d <= 40
        ahora_mm = float(np.nanmax(np.where(cerca, lluvia_obs, 0)))
        cerca_mm = float(np.nanmax(np.where(zona, lluvia_obs, 0)))
        llega = None
        maxi = 0.0
        for i, l in enumerate(lluvia_pron):
            v = float(np.nanmax(np.where(cerca, l, 0)))
            maxi = max(maxi, v)
            if llega is None and v >= 0.5:
                llega = 10 * (i + 1) - int((ahora - ult).total_seconds() // 60)
        rd = []
        for t, a, b in ray:
            if (ahora - datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() > RAYOS_CERCA_MIN * 60:
                continue
            km = float(_km(la, lo, a, b))
            mins = (ahora - datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() / 60
            rd.append((km, mins))
        r25 = [x for x in rd if x[0] <= 25]
        # ¿qué tan creíble es la lluvia del satélite? alta si hay rayos en la zona o
        # topes de tormenta profunda (< 212 K) cerca; si no, puede ser sólo nube alta
        rayos_zona = sum(1 for x in rd if x[0] <= 60)
        tmin = float(np.nanmin(np.where(d <= 40, nubes_obs, 400))) if nubes_obs is not None else None
        confianza = "alta" if (rayos_zona > 0 or (tmin is not None and tmin < 212)) else "baja"
        out[loc] = {
            "confianza": confianza,
            "tmin_k": None if tmin is None or tmin >= 400 else round(tmin, 1),
            "llueve_mmh": round(ahora_mm, 1),
            "lluvia_cerca_mmh": round(cerca_mm, 1),
            "llega_min": None if ahora_mm >= 0.5 else (max(llega, 5) if llega is not None else None),
            "max_2h_mmh": round(maxi, 1),
            "rayo_km": round(min(x[0] for x in rd), 1) if rd else None,
            "rayo_hace_min": round(min(x[1] for x in rd if x[0] == min(y[0] for y in rd))) if rd else None,
            "rayos_25km": len(r25),
            "rayo_ultimo_min": round(min(x[1] for x in r25)) if r25 else None,
        }
    return out


# ---------------------------------------------------------------- pronóstico
def movimiento(nubes_hist):
    """Campo de movimiento (píxeles cada 10 min) con flujo óptico denso (DIS, OpenCV)
    sobre las nubes de las últimas imágenes, promediado y suavizado."""
    import cv2

    def a8(t):  # nubes frías = brillantes
        return np.clip(np.nan_to_num(300.0 - t, nan=0.0) * 3, 0, 255).astype("uint8")

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flujos = [dis.calc(a8(a), a8(b), None) for a, b in zip(nubes_hist[-4:-1], nubes_hist[-3:])]
    V = np.median(np.stack(flujos), axis=0)
    k = max(31, (min(V.shape[:2]) // 6) | 1)              # suavizado fuerte: el viento es parejo
    V[..., 0] = cv2.GaussianBlur(V[..., 0], (k, k), 0)
    V[..., 1] = cv2.GaussianBlur(V[..., 1], (k, k), 0)
    return V


def extrapolar(nubes_hist, lluvia_hist, pasos):
    """Extrapolación semi-lagrangiana: cada punto futuro se toma de donde venía
    el aire según el campo de movimiento."""
    import cv2
    V = movimiento(nubes_hist)
    h, w = V.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype="float32"), np.arange(h, dtype="float32"))
    nub0 = np.nan_to_num(nubes_hist[-1], nan=300.0).astype("float32")
    ll0 = np.nan_to_num(lluvia_hist[-1], nan=0.0).astype("float32")
    nub_f, ll_f = [], []
    for k in range(1, pasos + 1):
        mx, my = gx - k * V[..., 0], gy - k * V[..., 1]
        nub_f.append(cv2.remap(nub0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=300.0))
        ll_f.append(cv2.remap(ll0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0))
    vel = float(np.hypot(V[..., 0], V[..., 1]).mean())
    log(f"[radar] movimiento medio: {vel:.1f} px cada 10 min")
    return nub_f, ll_f


# ---------------------------------------------------------------- imágenes
ESCALA = [  # mm/h -> color (celeste, verde, amarillo, naranja, rojo, magenta)
    (0.2, (120, 200, 255)), (1, (40, 150, 255)), (3, (40, 200, 90)),
    (6, (250, 220, 40)), (12, (250, 140, 30)), (25, (230, 40, 40)), (50, (200, 40, 200)),
]


# paleta tipo radar: (mm/h, color); entre puntos el color se interpola (degradé suave)
PALETA = [(0.3, (90, 200, 255)), (1, (30, 140, 255)), (2.5, (20, 200, 80)), (5, (250, 230, 40)),
          (10, (255, 150, 20)), (20, (235, 30, 30)), (40, (200, 30, 200)), (80, (255, 220, 255))]
ESCALA_PNG = 2   # las imágenes salen al doble de resolución, suavizadas


def png(nubes, lluvia):
    import cv2
    from PIL import Image
    h, w = nubes.shape
    W, H = w * ESCALA_PNG, h * ESCALA_PNG
    t = cv2.resize(np.nan_to_num(nubes, nan=300.0).astype("float32"), (W, H), interpolation=cv2.INTER_LINEAR)
    ll = np.nan_to_num(lluvia, nan=0.0).astype("float32")
    ll = cv2.GaussianBlur(ll, (0, 0), 0.9)
    ll = cv2.resize(ll, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, None)
    rgba = np.zeros((H, W, 4), "float32")
    # nubes: velo blanco, más opaco cuanto más alta y fría la nube
    a = np.clip((280.0 - t) / (280.0 - 220.0), 0, 1)
    rgba[..., :3] = 255
    rgba[..., 3] = a * 110
    # lluvia: degradé continuo de colores y transparencia que sube de a poco
    xs = np.log([p[0] for p in PALETA])
    lv = np.log(np.maximum(ll, 1e-3))
    for c in range(3):
        rgba[..., c] = np.where(ll >= PALETA[0][0], np.interp(lv, xs, [p[1][c] for p in PALETA]), rgba[..., c])
    al = np.clip((ll - 0.15) / 0.6, 0, 1) * 225
    rgba[..., 3] = np.where(ll >= 0.15, np.maximum(al, rgba[..., 3]), rgba[..., 3])
    buf = io.BytesIO()
    Image.fromarray(rgba.clip(0, 255).astype("uint8"), "RGBA").save(buf, "PNG")
    return buf.getvalue()


def rayos_por_cuadro(ray, ult):
    """[[minutos antes de la última imagen, lat, lon]], con tope por cuadro de 10 min."""
    import random
    cubos = {}
    for t, a, b in ray:
        m = (ult - datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() / 60
        cubos.setdefault(int(m // 10), []).append([round(m, 1), round(a, 2), round(b, 2)])
    out = []
    rnd = random.Random(0)
    for k, v in cubos.items():
        out += v if len(v) <= RAYOS_POR_CUADRO else rnd.sample(v, RAYOS_POR_CUADRO)
    return sorted(out)


# ---------------------------------------------------------------- ciclo
def una_vez():
    ahora = datetime.now(timezone.utc)
    desde = ahora - timedelta(minutes=10 * (PASADO + 2))
    ir = {t.replace(second=0): k for t, k in listar("ABI-L2-CMIPF", desde, banda=13)}
    rr = {t.replace(second=0): k for t, k in listar("ABI-L2-RRQPEF", desde)}
    horas = sorted(set(ir) | set(rr))[-PASADO:]
    if len(horas) < 3:
        log(f"[radar] pocas imágenes ({len(horas)}): ir={len(ir)} lluvia={len(rr)}")
        return False
    obs = [(h, *cuadro(h, {"ir": ir.get(h), "rr": rr.get(h)})) for h in horas]
    # si el producto de lluvia del satélite no está, la estimamos con las nubes
    obs = [(h, n, l if np.isfinite(l).any() else lluvia_ir(n)) for h, n, l in obs]
    nubes_hist = [o[1] for o in obs]
    lluvia_hist = [o[2] for o in obs]
    try:
        nub_f, ll_f = extrapolar(nubes_hist, lluvia_hist, FUTURO)
    except Exception:
        log(f"[radar] no pude pronosticar:\n{traceback.format_exc()}")
        nub_f, ll_f = [], []

    if SALIDA.exists():
        shutil.rmtree(SALIDA)
    SALIDA.mkdir()
    frames = []
    for h, n, l in obs:
        nombre = f"o_{h:%Y%m%d%H%M}.png"
        (SALIDA / nombre).write_bytes(png(n, l))
        frames.append({"t": h.strftime("%Y-%m-%dT%H:%MZ"), "tipo": "obs", "img": nombre})
    ult = horas[-1]
    for i in range(len(nub_f)):
        h = ult + timedelta(minutes=10 * (i + 1))
        nombre = f"p_{ult:%Y%m%d%H%M}_{i + 1:02d}.png"
        (SALIDA / nombre).write_bytes(png(nub_f[i], ll_f[i]))
        frames.append({"t": h.strftime("%Y-%m-%dT%H:%MZ"), "tipo": "pron", "img": nombre})
    hay_lluvia = "rrqpe" if rr else "ir"
    try:
        ray, n_glm = rayos()
    except Exception:
        log(f"[rayos] falló:\n{traceback.format_exc()}")
        ray, n_glm = [], 0
    try:
        puntos = resumen_puntos(lluvia_hist[-1], ll_f, ult, ray, ahora, nubes_hist[-1])
    except Exception:
        log(f"[radar] no pude resumir las ciudades:\n{traceback.format_exc()}")
        puntos = {}
    # alertas del SMN cada 10 minutos (los avisos a corto plazo duran pocas horas)
    try:
        from .sources import alertas as AL
        AL.CACHE = MEMORIA / "cap_cache.json"
        alertas = AL.fetch(budget_s=45)
    except Exception:
        log(f"[alertas] falló:\n{traceback.format_exc()}")
        alertas = None
    (SALIDA / "index.json").write_text(json.dumps({
        "generado": ahora.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ultima_imagen": ult.strftime("%Y-%m-%dT%H:%MZ"),
        "bounds": [[SUR, OESTE], [NORTE, ESTE]],
        "lluvia": hay_lluvia,
        "frames": frames,
        "rayos": rayos_por_cuadro(ray, ult),   # [minutos antes de ultima_imagen, lat, lon]
        "rayos_min": RAYOS_MIN,
        "rayos_ok": n_glm > 0,
        "puntos": puntos,
        "alertas": alertas,
        "fuente": "NOAA GOES-19 banda 13 (nubes); lluvia estimada; pronóstico por flujo óptico",
    }))
    # limpiar memoria vieja
    for p in MEMORIA.glob("*.npz"):
        if p.stem < (ahora - timedelta(hours=3)).strftime("%Y%m%d%H%M"):
            p.unlink()
    log(f"[radar] última imagen {ult:%H:%M}Z, {len(obs)} observadas + {len(nub_f)} pronosticadas"
        f" (lluvia: {'producto RRQPE' if rr else 'estimada con la temperatura de las nubes'}); "
        f"ciudades: {json.dumps(puntos)}")
    return True


def publicar():
    """Sube radar_out/ a la rama 'radar' (un solo commit, sin historial)."""
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        log("[radar] sin GITHUB_TOKEN: no publico (prueba local)")
        return
    cmds = [
        ["git", "init", "-q", "-b", "radar"],
        ["git", "add", "-A"],
        ["git", "-c", "user.name=radar-bot", "-c", "user.email=bot@users.noreply.github.com",
         "commit", "-qm", "radar"],
        ["git", "push", "-qf", f"https://x-access-token:{token}@github.com/{repo}", "radar"],
    ]
    shutil.rmtree(SALIDA / ".git", ignore_errors=True)
    for c in cmds:
        subprocess.run(c, cwd=SALIDA, check=True)


def hay_codigo_nuevo():
    """True si alguien subió cambios al repo desde que arrancó esta corrida."""
    sha, repo = os.environ.get("GITHUB_SHA"), os.environ.get("GITHUB_REPOSITORY")
    if not sha or not repo:
        return False
    try:
        r = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}", "refs/heads/main"],
                           capture_output=True, text=True, timeout=30)
        actual = r.stdout.split()[0] if r.stdout else sha
        return actual != sha
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutos", type=int, default=0, help="cuánto tiempo seguir en el ciclo")
    a = ap.parse_args()
    fin = time.time() + a.minutos * 60
    ultima = None
    while True:
        t0 = time.time()
        try:
            if una_vez():
                idx = json.loads((SALIDA / "index.json").read_text())
                if idx["ultima_imagen"] != ultima:
                    publicar()
                    ultima = idx["ultima_imagen"]
        except Exception:
            log(f"[radar] error:\n{traceback.format_exc()}")
        if time.time() + 120 > fin:
            break
        if hay_codigo_nuevo():
            log("[radar] hay código nuevo en el repo: termino para que arranque la versión nueva")
            break
        # la imagen nueva del GOES aparece unos minutos después de cada múltiplo de 10
        espera = max(60, 600 - (time.time() - t0))
        time.sleep(min(espera, max(0, fin - time.time() - 60)))


if __name__ == "__main__":
    main()
