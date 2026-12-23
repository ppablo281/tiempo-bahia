"""Configuración general del pronosticador de Bahía Blanca."""
from pathlib import Path
from datetime import timedelta, timezone

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = DATA / "runs"            # salidas crudas de cada modelo, una por corrida
ISSUED = DATA / "issued"        # pronósticos que emitimos (para verificar y entrenar)
OBS_CSV = DATA / "obs.csv"      # observaciones horarias de la estación
STATE = DATA / "state.json"     # qué corridas ya se procesaron, etc.
OUT_JSON = ROOT / "docs" / "forecast.json"

# Punto de pronóstico: estación Bahía Blanca Aero (SAZB). Pronosticamos donde
# medimos, así la corrección contra observaciones es coherente.
LAT, LON = -38.7250, -62.1693
PLACE = "Bahía Blanca"
STATION_ICAO = "SAZB"
SMN_STATION_NAME = "BAHIA BLANCA AERO"

TZ = timezone(timedelta(hours=-3))  # Argentina, sin horario de verano
HORIZON_H = 120                     # 5 días hora por hora

# Pesos iniciales de cada modelo (se reemplazan por pesos según acierto
# cuando hay suficiente historia verificada).
PRIOR_WEIGHTS = {
    "smn_wrf": 1.0,   # WRF del SMN, 4 km, regional
    "ecmwf_ifs": 1.3, # ECMWF físico, 0.25°/0.1°
    "ecmwf_aifs": 1.2,# ECMWF de IA
    "gfs": 0.8,       # NOAA GFS 0.25°
}
MODEL_LABELS = {
    "smn_wrf": "SMN WRF 4 km",
    "ecmwf_ifs": "ECMWF IFS",
    "ecmwf_aifs": "ECMWF AIFS (IA)",
    "gfs": "NOAA GFS",
    "gefs": "NOAA GEFS (ensamble)",
}

# Ventana de verificación y entrenamiento
SKILL_WINDOW_DAYS = 14
MIN_PAIRS_FOR_SKILL = 48
MIN_TRAIN_DAYS = 21           # días con pares pronóstico-observación para usar XGBoost
ISSUE_ARCHIVE_EVERY_H = 3     # guardamos el pronóstico emitido cada 3 h

# Asimilación de la última observación: el error actual se arrastra y decae
NUDGE_TAU_H = {"t2m": 4.0, "td2m": 5.0, "wspd": 3.0}

# Ensamble GEFS
GEFS_MEMBERS = 21              # control + 20 perturbados
GEFS_STEP_H = 3

RAIN_HOURLY_MM = 0.1           # umbral de "llueve" en una hora
RAIN_DAILY_MM = 1.0            # umbral de día lluvioso

HTTP_TIMEOUT = 60
USER_AGENT = "pronostico-bahia-blanca/1.0 (proyecto personal)"
