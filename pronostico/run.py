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

from . import config, engine, store
from .common import utcnow
from .sources import ecmwf, gefs, gfs, obs, smn_wrf

TOTAL_BUDGET_S = 28 * 60      # tiempo total para bajar modelos
SOURCE_BUDGET_S = {           # máximo por fuente
    "gfs": 8 * 60, "ecmwf_ifs": 8 * 60, "ecmwf_aifs": 6 * 60,
    "gefs": 8 * 60, "smn_wrf": 8 * 60,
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


def update_models(now, st):
    # primero lo liviano y confiable, el WRF (archivos pesados) al final
    _try_model(st, "gfs", gfs.candidate_inits(now), gfs.is_available,
               gfs.fetch, lambda i, d: store.save_run("gfs", i, d))
    for m in ("ecmwf_ifs", "ecmwf_aifs"):
        _try_model(st, m, ecmwf.candidate_inits(m, now),
                   lambda i, m=m: ecmwf.is_available(m, i),
                   lambda i, m=m: ecmwf.fetch(m, i),
                   lambda i, d, m=m: store.save_run(m, i, d))
    _try_model(st, "gefs", gefs.candidate_inits(now), gefs.is_available,
               gefs.fetch, lambda i, d: store.save_ensemble("gefs", i, d))
    _try_model(st, "smn_wrf", smn_wrf.candidate_inits(now), smn_wrf.is_available,
               smn_wrf.fetch, lambda i, d: store.save_run("smn_wrf", i, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-pronostico", action="store_true")
    ap.add_argument("--ahora", help="fecha UTC ISO para simular (pruebas)")
    a = ap.parse_args()

    from datetime import datetime, timezone
    now = (datetime.fromisoformat(a.ahora).replace(tzinfo=timezone.utc) if a.ahora else utcnow())
    st = store.load_state()
    if st.get("version", 1) < 2:
        # v2 corrige las unidades de lluvia del AIFS: rehacer esa corrida
        st["done"].pop("ecmwf_aifs", None)
        st["version"] = 2

    if a.solo_pronostico:
        o = obs.load_obs()
    else:
        try:
            o = _with_timeout(obs.update_obs_store, 120)
            log(f"[obs] {len(o)} observaciones guardadas")
        except Exception as e:
            log(f"[obs] falló: {e}")
            o = obs.load_obs()
        update_models(now, st)
        store.prune_runs()
        store.save_state(st)

    out = engine.build(now, o)
    config.OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    log(f"Pronóstico emitido {out['emitido_local']} con "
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
