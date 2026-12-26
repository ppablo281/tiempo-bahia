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

# Localidades. "bb" usa las observaciones del aeropuerto; "mh" (Monte Hermoso)
# no tiene estación con datos abiertos en tiempo real: va sólo con modelos.
LOCATIONS = {
    "bb": {"nombre": "Bahía Blanca", "lat": LAT, "lon": LON, "obs": True,
           "json": "forecast.json", "playa": False},
    "mh": {"nombre": "Monte Hermoso", "lat": -38.985, "lon": -61.295, "obs": False,
           "json": "forecast-mh.json", "playa": True,
           # punto en el mar, frente a la playa, para olas y temperatura del agua
           "mar": (-39.25, -61.25),
           # nivel medio sobre el plano de reducción de las tablas del SHN (puerto Monte Hermoso)
           "marea_nivel_medio": 1.94, "marea_shn": "MHER"},
}


def model_key(model, loc):
    """Nombre de carpeta para las corridas de cada modelo en cada localidad."""
    return model if loc == "bb" else f"{model}@{loc}"


def issued_dir(loc):
    return ISSUED if loc == "bb" else DATA / f"issued_{loc}"


TZ = timezone(timedelta(hours=-3))  # Argentina, sin horario de verano
HORIZON_H = 240                     # 10 días (después de los 5 días, con pasos de 3 a 6 h interpolados)
HORARIO_H = 120                     # hasta acá hay datos hora por hora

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

# "¿Patio esta noche?" — umbrales para comer afuera (ajustables)
PATIO = {
    "s_min": 22.0,         # SENSACIÓN térmica mínima cómoda
    "s_max": 30.0,         # SENSACIÓN térmica máxima cómoda (al mediodía, el calor)
    "prob_max": 20,        # % máximo de probabilidad de lluvia en esa hora
    "viento_max": 20.0,    # km/h de viento sostenido máximo en esa hora
    "rafaga_max": 30.0,    # km/h de ráfaga máxima en esa hora
    "margen_t": 4.0,       # hasta 4° por debajo cuenta como "justo" (cada grado baja la nota)
    "margen_v": 8.0,       # hasta 8 km/h por encima cuenta como "justo"
}

# Resto de las actividades — umbrales (primer valor = "ok", segundo = "justo")
ACTIVIDADES = {
    "mar": {
        "aire_ok": 26.0, "aire_justo": 23.0,     # °C máxima de la tarde
        "agua_ok": 20.0, "agua_justo": 17.0,     # °C del mar
        # las olas no cuentan para el veredicto: sólo avisan si el mar está peligroso
        "olas_movido": 1.0, "olas_fuerte": 1.5,  # metros de altura significativa (mar adentro)
        "viento_ok": 22.0, "viento_justo": 32.0, # km/h
        "prob_ok": 20, "prob_justo": 40,         # % de lluvia
        # en Monte Hermoso el mar está al sur: viento del sudeste al sudoeste viene del mar
        "mar_desde": 113, "mar_hasta": 247,
        "aguaviva_sst_medio": 18.0, "aguaviva_sst_alto": 20.0,
    },
    "tejo": {
        "viento_ok": 20.0, "viento_justo": 30.0,
        "prob_ok": 20, "prob_justo": 40,
        "calor_min": 18.0, "calor_max": 30.0,    # sensación térmica cómoda
    },
    # cuánta playa queda según la altura de la marea (m, mismo cero que las tablas del SHN),
    # pensado para las playas del centro de Monte Hermoso
    "playa": {"nada": 2.6, "poca": 2.1, "media": 1.4},
    "pile": {    # tarde de pile (Bahía Blanca)
        "calor_ok": 28, "calor_justo": 25, "calor_max": 38,   # °C de aire
        "nubes_ok": 40, "nubes_justo": 75,                    # % de nubes
        "viento_ok": 18, "viento_justo": 28,
        "prob_ok": 20, "prob_justo": 40,
    },
    "mates": {   # mates en el parque (Bahía Blanca)
        "sens_min": 16.0, "sens_max": 28.0,      # sensación térmica cómoda a la sombra
        "viento_ok": 15.0, "viento_justo": 25.0, # el viento enfría el mate y levanta tierra
        "prob_ok": 20, "prob_justo": 40,
    },
    "caminata": {
        "sens_min": 12.0, "sens_max": 28.0,      # sensación térmica cómoda para caminar
        "viento_ok": 25.0, "viento_justo": 35.0,
        "prob_ok": 20, "prob_justo": 40,
    },
    "sol": {  # amanecer y atardecer
        "despejado": 20, "colores": 70, "tapado": 90,  # % de nubes
        "prob_ok": 20, "prob_justo": 40,
        "viento_ok": 25.0, "viento_justo": 35.0,
    },
}

# Reportes de aguavivas: URL del CSV publicado de la planilla del formulario de
# Google (vacío = botón apagado). Ver README, sección "Botón Vi aguavivas".
AGUAVIVAS_CSV = ""

# Plazos para "Cómo me viene yendo" (horas de anticipación)
PLAZOS = [(1, 6, "6 h"), (7, 24, "1 día"), (25, 48, "2 días"), (49, 72, "3 días"), (73, 120, "4 y 5 días"), (121, 240, "6 a 10 días")]
