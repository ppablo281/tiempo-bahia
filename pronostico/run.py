"""Punto de entrada. Se corre cada hora:

    python -m pronostico.run            # todo: observaciones, modelos nuevos, pronóstico
    python -m pronostico.run --solo-pronostico   # sin bajar modelos (para probar)

Cada fuente tiene un tiempo máximo: si se cuelga, se saltea y el
pronóstico sale igual con las demás.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

from . import config, engine, mareas, store
from .common import utcnow
from .sources import alertas, ecmwf, gefs, gfs, gfswave, obs, reportes, smn_wrf

TOTAL_BUDGET_S = 36 * 60      # tiempo total para bajar modelos
SOURCE_BUDGET_S = {           # máximo por fuente
    "gfs": 8 * 60, "ecmwf_ifs": 8 * 60, "ecmwf_aifs": 6 * 60,
    "gefs": 8 * 60, "smn_wrf": 8 * 60, "gfswave": 4 * 60,
}
_pool = ThreadPoolExecutor(1)
_t_start = time.time()


def log(msg):
    print(msg, flush=True)


def _with_timeout(fn, seconds, *args):
    """Corre fn en otro hilo; si tarda más de 'seconds' sigue de largo."""
    global _pool
    fut = _pool.submit(fn, *args)
    try:
        return fut.result(timeout=seconds)
    except FutTimeout:
        _pool = ThreadPoolExecutor(1)  # el hilo colgado queda abandonado
        raise TimeoutError(f"pasaron {seconds:.0f} s")


def _try_model(st, key, candidates, available, fetch, save):
    """Busca la corrida más nueva disponible que todavía no procesamos."""
    done = set(st["done"].get(key, []))
    left = TOTAL_BUDGET_S - (time.time() - _t_start)
    budget = min(SOURCE_BUDGET_S[key], left)
    if budget < 60:
        log(f"[{key}] salteado: no queda tiempo en esta corrida")
        return
    t0 = time.time()
    for init in candidates:
        tag = init.strftime("%Y%m%d%H")
        if tag in done:
            log(f"[{key}] al día (última corrida {tag})")
            return
        remaining = budget - (time.time() - t0)
        if remaining < 30:
            log(f"[{key}] se terminó su tiempo")
            return
        try:
            if not _with_timeout(available, min(60, remaining), init):
                log(f"[{key}] corrida {tag} todavía no está publicada")
                continue
            log(f"[{key}] bajando corrida {tag}...")
            data = _with_timeout(fetch, budget - (time.time() - t0), init)
            if data is None or (hasattr(data, "empty") and data.empty) or (isinstance(data, dict) and not data):
                log(f"[{key}] corrida {tag} vino vacía")
                continue
            save(init, data)
            st["done"][key] = sorted(done | {tag})[-20:]
            log(f"[{key}] ok en {time.time() - t0:.0f} s")
            return
        except TimeoutError as e:
            log(f"[{key}] SALTEADO por tiempo ({e})")
            return
        except Exception:
            log(f"[{key}] error con {tag}:\n{traceback.format_exc()}")


def _save_points(model):
    """Guarda {punto: DataFrame}: 'bb', 'mh' y los puntos de mar ('mh_mar')."""
    def save(init, data):
        for k, df in data.items():
            if k.endswith("_mar"):
                loc = k[:-4]
                if "sst" in df:
                    store.save_run(f"mar@{loc}", init, df)
            else:
                store.save_run(config.model_key(model, k), init, df)
    return save


def _save_gefs(init, data):
    for loc, frames in data.items():
        store.save_ensemble(config.model_key("gefs", loc), init, frames)


def _save_waves(init, data):
    for k, df in data.items():
        store.save_run(f"olas@{k[:-4]}", init, df)


def update_models(now, st):
    # primero lo liviano y confiable, el WRF (archivos pesados) al final
    _try_model(st, "gfs", gfs.candidate_inits(now), gfs.is_available, gfs.fetch, _save_points("gfs"))
    for m in ("ecmwf_ifs", "ecmwf_aifs"):
        _try_model(st, m, ecmwf.candidate_inits(m, now),
                   lambda i, m=m: ecmwf.is_available(m, i),
                   lambda i, m=m: ecmwf.fetch(m, i), _save_points(m))
    _try_model(st, "gefs", gefs.candidate_inits(now), gefs.is_available, gefs.fetch, _save_gefs)
    _try_model(st, "gfswave", gfswave.candidate_inits(now), gfswave.is_available,
               gfswave.fetch, _save_waves)
    _try_model(st, "smn_wrf", smn_wrf.candidate_inits(now), smn_wrf.is_available,
               smn_wrf.fetch, _save_points("smn_wrf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-pronostico", action="store_true")
    ap.add_argument("--ahora", help="fecha UTC ISO para simular (pruebas)")
    a = ap.parse_args()

    from datetime import datetime, timezone
    now = (datetime.fromisoformat(a.ahora).replace(tzinfo=timezone.utc) if a.ahora else utcnow())
    st = store.load_state()
    if st.get("version", 1) < 3:
        # v3 suma Monte Hermoso y el mar: rehacer las últimas corridas de todo
        st["done"] = {}
        st["version"] = 3

    if a.solo_pronostico:
        o = obs.load_obs()
    else:
        try:
            o = _with_timeout(obs.update_obs_store, 120)
            log(f"[obs] {len(o)} observaciones guardadas")
        except Exception as e:
            log(f"[obs] falló: {e}")
            o = obs.load_obs()
        try:
            res = _with_timeout(alertas.fetch, 100, now)
            alertas.guardar(res)
            log(f"[alertas] " + ", ".join(f"{k}: {len(v)}" for k, v in res.items()))
        except Exception as e:
            log(f"[alertas] falló: {type(e).__name__}: {e}")
        try:
            r = _with_timeout(reportes.fetch, 30, now)
            log(f"[aguavivas] {len(r)} reportes recientes")
        except Exception as e:
            log(f"[aguavivas] falló: {e}")
        from . import clima
        for loc in config.LOCATIONS:
            if clima.hace_falta(loc):
                try:
                    _with_timeout(clima.bajar, 200, loc)
                except Exception as e:
                    log(f"[clima] falló {loc}: {type(e).__name__}: {e}")
        if mareas.hace_falta(now):
            try:
                _with_timeout(mareas.calcular, 600, now)
            except Exception as e:
                log(f"[mareas] falló: {type(e).__name__}: {e}")
        update_models(now, st)
        store.prune_runs()
        store.save_state(st)

    config.OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    for loc, L in config.LOCATIONS.items():
        try:
            out = engine.build(now, o if L["obs"] else obs.empty(), loc)
        except Exception:
            log(f"[{loc}] no pude armar el pronóstico:\n{traceback.format_exc()}")
            if loc == "bb":
                raise
            continue
        (config.OUT_JSON.parent / L["json"]).write_text(
            json.dumps(out, ensure_ascii=False, separators=(",", ":")))
        log(f"[{loc}] pronóstico emitido {out['emitido_local']} con "
            f"{', '.join(x['id'] for x in out['metodo']['modelos'])}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)  # no esperar hilos colgados
