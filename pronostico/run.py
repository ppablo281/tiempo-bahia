"""Punto de entrada. Se corre cada hora:

    python -m pronostico.run            # todo: observaciones, modelos nuevos, pronóstico
    python -m pronostico.run --solo-pronostico   # sin bajar modelos (para probar)
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

from . import config, engine, store
from .common import utcnow
from .sources import ecmwf, gefs, gfs, obs, smn_wrf


def _try_model(st, key, candidates, available, fetch, save):
    """Busca la corrida más nueva disponible que todavía no procesamos."""
    done = set(st["done"].get(key, []))
    for init in candidates:
        tag = init.strftime("%Y%m%d%H")
        if tag in done:
            return  # la más nueva ya está
        t0 = time.time()
        try:
            if not available(init):
                continue
            print(f"[{key}] bajando corrida {tag}...")
            data = fetch(init)
            if data is None or (hasattr(data, "empty") and data.empty) or (isinstance(data, dict) and not data):
                print(f"[{key}] corrida {tag} vacía")
                continue
            save(init, data)
            st["done"][key] = sorted(done | {tag})[-20:]
            print(f"[{key}] ok en {time.time() - t0:.0f} s")
            return
        except Exception:
            print(f"[{key}] error con {tag}:\n{traceback.format_exc()}")


def update_models(now, st):
    _try_model(st, "smn_wrf", smn_wrf.candidate_inits(now), smn_wrf.is_available,
               smn_wrf.fetch, lambda i, d: store.save_run("smn_wrf", i, d))
    for m in ("ecmwf_ifs", "ecmwf_aifs"):
        _try_model(st, m, ecmwf.candidate_inits(m, now),
                   lambda i, m=m: ecmwf.is_available(m, i),
                   lambda i, m=m: ecmwf.fetch(m, i),
                   lambda i, d, m=m: store.save_run(m, i, d))
    _try_model(st, "gfs", gfs.candidate_inits(now), gfs.is_available,
               gfs.fetch, lambda i, d: store.save_run("gfs", i, d))
    _try_model(st, "gefs", gefs.candidate_inits(now), gefs.is_available,
               gefs.fetch, lambda i, d: store.save_ensemble("gefs", i, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-pronostico", action="store_true")
    ap.add_argument("--ahora", help="fecha UTC ISO para simular (pruebas)")
    a = ap.parse_args()

    from datetime import datetime, timezone
    now = (datetime.fromisoformat(a.ahora).replace(tzinfo=timezone.utc) if a.ahora else utcnow())
    st = store.load_state()

    if a.solo_pronostico:
        o = obs.load_obs()
    else:
        o = obs.update_obs_store()
        update_models(now, st)
        store.prune_runs()
        store.save_state(st)

    out = engine.build(now, o)
    config.OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"Pronóstico emitido {out['emitido_local']} con "
          f"{', '.join(x['id'] for x in out['metodo']['modelos'])}")


if __name__ == "__main__":
    main()
