"""Genera datos SINTÉTICOS para probar todo sin internet: una "realidad"
inventada, corridas de cada modelo con sus sesgos y observaciones.
Simula N días de funcionamiento hora a hora (cada 3 h) para llenar el
archivo de verificación y que la corrección aprenda.

    python tools/demo_data.py --dias 30
"""
import argparse
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pronostico import config, engine, store  # noqa: E402
from pronostico.common import rh_from_t_td  # noqa: E402

rng = np.random.default_rng(7)
BIAS = {"smn_wrf": (0.8, 1.2), "ecmwf_ifs": (-0.3, 0.9), "ecmwf_aifs": (-0.6, 1.0), "gfs": (1.2, 1.4)}


def truth(hours):
    t = np.arange(len(hours))
    local_h = np.array([(h.hour - 3) % 24 for h in hours])
    synoptic = 4 * np.sin(2 * np.pi * t / (24 * 5.3)) + 2 * np.sin(2 * np.pi * t / (24 * 2.1) + 1)
    temp = 22 + synoptic + 7 * np.sin(2 * np.pi * (local_h - 9) / 24)
    td = 10 + 0.6 * synoptic + rng.normal(0, 0.6, len(t))
    wspd = np.clip(18 + 10 * np.sin(2 * np.pi * t / (24 * 3.7)) + 6 * np.sin(2 * np.pi * (local_h - 12) / 24), 2, None)
    wdir = (300 + 80 * np.sin(2 * np.pi * t / (24 * 4.2))) % 360
    rain = np.zeros(len(t))
    for c in rng.choice(len(t), size=len(t) // 70, replace=False):
        n = rng.integers(2, 8)
        rain[c:c + n] += rng.gamma(1.2, 1.5, size=len(rain[c:c + n]))
    tcc = np.clip(30 + 25 * np.sin(2 * np.pi * t / 61) + 60 * (rain > 0), 0, 100)
    return pd.DataFrame({"valid": hours, "t2m": temp, "td2m": np.minimum(td, temp - 0.5),
                         "wspd": wspd, "wdir": wdir, "precip": rain, "tcc": tcc})


def model_run(T, init, name, horizon):
    b, s = BIAS[name]
    d = T[(T["valid"] >= init) & (T["valid"] <= init + timedelta(hours=horizon))].copy()
    lead = ((d["valid"] - init).dt.total_seconds() / 3600).values
    grow = 1 + lead / 48
    local_h = d["valid"].dt.hour.values
    diurnal_bias = 0.8 * np.sin(2 * np.pi * (local_h - 18) / 24) if name == "gfs" else 0
    d["t2m"] += b + diurnal_bias + rng.normal(0, s, len(d)) * grow
    d["td2m"] += b * 0.5 + rng.normal(0, s, len(d)) * grow
    d["wspd"] = np.clip(d["wspd"] * (1.15 if name == "gfs" else 0.95) + rng.normal(0, 3, len(d)) * grow, 0, None)
    shift = int(rng.integers(-3, 4))
    d["precip"] = np.roll(d["precip"].values, shift) * rng.uniform(0.5, 1.5)
    d["lead_h"] = lead.astype(int)
    d["rh"] = rh_from_t_td(d["t2m"], d["td2m"])
    d["gust"] = d["wspd"] * 1.6 if name in ("gfs", "ecmwf_ifs") else np.nan
    d["tcc"] = d["tcc"] if name != "smn_wrf" else np.nan
    d["cape"] = np.where(d["precip"] > 2, 1200, 50) if name == "gfs" else np.nan
    d["mslp"] = 1012 + rng.normal(0, 1, len(d))
    return d[["valid", "lead_h", "t2m", "td2m", "rh", "wspd", "gust", "wdir", "precip", "tcc", "cape", "mslp"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", type=int, default=30)
    ap.add_argument("--hasta", default=None)
    a = ap.parse_args()
    for p in (config.RUNS, config.ISSUED, config.issued_dir("mh")):
        shutil.rmtree(p, ignore_errors=True)
    config.OBS_CSV.unlink(missing_ok=True)

    end = (datetime.fromisoformat(a.hasta).replace(tzinfo=timezone.utc) if a.hasta
           else datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=a.dias)
    start -= timedelta(hours=start.hour % config.ISSUE_ARCHIVE_EVERY_H)
    hours = pd.date_range(start - timedelta(days=1), end + timedelta(days=6), freq="h", tz="UTC")
    T = truth(hours)
    TM = T.copy()  # Monte Hermoso: un poco más fresco y ventoso
    TM["t2m"] -= 2.5
    TM["td2m"] = np.minimum(TM["td2m"] + 2, TM["t2m"] - 0.5)
    TM["wspd"] *= 1.15

    obs = T[T["valid"] <= end].rename(columns={"valid": "time"}).copy()
    obs["t2m"] += rng.normal(0, 0.3, len(obs))
    obs["rh"] = rh_from_t_td(obs["t2m"], obs["td2m"])
    obs["gust"] = obs["wspd"] * 1.5
    obs["mslp"] = 1012.0
    obs["rain"] = (obs["precip"] > 0.1).astype(float)
    obs["wx"] = np.where(obs["rain"] > 0, "RA", "")
    obs["source"] = "DEMO"
    obs = obs[["time", "t2m", "td2m", "rh", "wspd", "gust", "wdir", "mslp", "rain", "wx", "source"]]

    # corridas cada 6 h (WRF hasta 72 h, el resto 120 h)
    init = start - timedelta(hours=12)
    while init <= end:
        for loc, TT in (("bb", T), ("mh", TM)):
            for m in config.PRIOR_WEIGHTS:
                hz = 72 if m == "smn_wrf" else 120
                store.save_run(config.model_key(m, loc), init, model_run(TT, init, m, hz))
            members = {}
            for k in range(config.GEFS_MEMBERS):
                r = model_run(TT, init, "gfs", 120)
                r["precip"] = np.roll(r["precip"].values, int(rng.integers(-6, 7))) * rng.uniform(0.3, 1.7)
                members[k] = r
            store.save_ensemble(config.model_key("gefs", loc), init, members)
        mr = model_run(TM, init, "gfs", 120)
        mr["sst"] = 19.5 + 0.03 * mr["lead_h"] + rng.normal(0, 0.1, len(mr))
        store.save_run("mar@mh", init, mr)
        ol = mr[["valid", "lead_h"]].copy()
        ol["olas"] = np.clip(0.6 + 0.04 * mr["wspd"] + rng.normal(0, 0.1, len(mr)), 0.2, None)
        ol["periodo"] = 7 + rng.normal(0, 0.5, len(mr))
        ol["dir_olas"] = 170 + rng.normal(0, 10, len(mr))
        store.save_run("olas@mh", init, ol)
        init += timedelta(hours=6)

    # simulamos la emisión cada 3 h (la verificación y la corrección aprenden)
    t = start
    while t <= end:
        o = obs[obs["time"] <= t]
        out = engine.build(t + timedelta(minutes=20), o)
        out_mh = engine.build(t + timedelta(minutes=20), obs.iloc[0:0], "mh")
        t += timedelta(hours=3)
    o = obs.copy()
    o.to_csv(config.OBS_CSV, index=False)
    import json
    config.OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    (config.OUT_JSON.parent / "forecast-mh.json").write_text(json.dumps(out_mh, ensure_ascii=False, separators=(",", ":")))
    print("Demo lista:", out["emitido_local"], "| corrección:",
          {k: v["metodo"] for k, v in out["metodo"]["correccion"].items()},
          "| MAE:", out["verificacion"]["mae_temp"])


if __name__ == "__main__":
    main()
