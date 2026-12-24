"""Archivo de corridas de modelos y de pronósticos emitidos (CSV en data/)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config


def run_path(model, init, member=None):
    name = init.strftime("%Y%m%d%H") + (f"_m{member:02d}" if member is not None else "")
    return config.RUNS / model / f"{name}.csv"


def save_run(model, init, df, member=None):
    p = run_path(model, init, member)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["valid"] = pd.to_datetime(out["valid"], utc=True).dt.strftime("%Y-%m-%dT%H:%MZ")
    out.round(2).to_csv(p, index=False)


def save_ensemble(model, init, frames):
    """Los miembros del ensamble van juntos en un CSV con columna 'member'."""
    rows = []
    for m, df in frames.items():
        d = df[["valid", "lead_h", "t2m", "precip"]].copy()
        d["member"] = m
        rows.append(d)
    if rows:
        save_run(model, init, pd.concat(rows, ignore_index=True))


def _read(p):
    df = pd.read_csv(p)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    return df


def list_runs(model):
    d = config.RUNS / model
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.csv")):
        try:
            init = datetime.strptime(p.stem[:10], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        out.append((init, p))
    return out


def latest_run(model, now, max_age_h=36):
    runs = [r for r in list_runs(model)
            if timedelta(hours=4) <= now - r[0] <= timedelta(hours=max_age_h)]
    if not runs:
        return None, None
    init, p = runs[-1]
    return init, _read(p)


def runs_since(model, since):
    return [(init, _read(p)) for init, p in list_runs(model) if init >= since]


def prune_runs(keep_days=3):
    """Borra corridas crudas viejas: sólo se usa la última de cada modelo
    (la verificación sale del archivo de pronósticos emitidos)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
    for model_dir in config.RUNS.glob("*"):
        for init, p in list_runs(model_dir.name):
            if init < cutoff:
                p.unlink()


# ---------------------------------------------------------------- estado
def load_state():
    if config.STATE.exists():
        return json.loads(config.STATE.read_text())
    return {"done": {}}


def save_state(st):
    config.STATE.parent.mkdir(parents=True, exist_ok=True)
    config.STATE.write_text(json.dumps(st, indent=1, sort_keys=True))


# ---------------------------------------------------------------- emitidos
def archive_issued(issued_at, hourly: pd.DataFrame, loc="bb"):
    """Guarda el pronóstico emitido (crudo del blend + final + cada modelo)
    en un CSV mensual. Sirve para verificar y para entrenar la corrección."""
    if issued_at.hour % config.ISSUE_ARCHIVE_EVERY_H:
        return
    p = config.issued_dir(loc) / f"{issued_at:%Y-%m}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    d = hourly.copy()
    d.insert(0, "issued", issued_at.strftime("%Y-%m-%dT%H:%MZ"))
    d["valid"] = pd.to_datetime(d["valid"], utc=True).dt.strftime("%Y-%m-%dT%H:%MZ")
    if p.exists():
        old = pd.read_csv(p)
        old = old[old["issued"] != d["issued"].iloc[0]]
        d = pd.concat([old, d], ignore_index=True)
    d.round(2).to_csv(p, index=False)


def load_issued(since, loc="bb"):
    frames = []
    d = config.issued_dir(loc)
    for p in sorted(d.glob("*.csv")) if d.exists() else []:
        df = pd.read_csv(p)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["issued"] = pd.to_datetime(df["issued"], utc=True)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    return df[df["issued"] >= since]
