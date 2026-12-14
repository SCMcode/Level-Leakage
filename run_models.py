"""
Runs all forecasts of the paper and caches them in mk/ as dicts of named data frames:

  mk_ridge_{zone}_{design}.pkl   hour-by-hour ridge and temporal hierarchies, one file per design
  mk_lear_{zone}.pkl             LEAR
  mk_boosting_{zone}.pkl         gradient boosting
  mk_pooled_{zone}.pkl           pooled ridge and the daily-mean model of the level-deviation benchmark
  mk_pool_{zone}_{model}_{w}.pkl forecast pool of Table 3, model ridge or boosting, window w days

There are 11 forecast sets per market. The 44 tasks of the four markets are independent and run in
parallel, one process with one thread each and by default one process per CPU core. A finished task is
skipped when the script is run again, and an interrupted task leaves no file, so delete mk/ after a
change of data or settings.

Usage: python run_models.py [ZONE ...] [--jobs N]
"""
import os

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")  # one thread per process, parallelism across tasks

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import data
import models


def tasks(zone):
    """Cache name and description of the 11 forecast sets of one market, longest first."""
    out = [(f"mk_pool_{zone}_boosting_{w}", ("pool", "boosting", w)) for w in [730, 365]]
    out += [(f"mk_lear_{zone}", ("lear",)), (f"mk_boosting_{zone}", ("class", "boosting"))]
    out += [(f"mk_ridge_{zone}_{data.DESIGNS[d][0]}", ("ridge", d)) for d in data.DESIGNS]
    out += [(f"mk_pooled_{zone}", ("class", "pooled"))]
    out += [(f"mk_pool_{zone}_ridge_{w}", ("pool", "ridge", w)) for w in [730, 365]]
    return out


def run_task(zone, name, task):
    panel = data.build_panel(zone)
    if task[0] == "ridge":
        res = models.ridge_forecasts(data.model_frame(panel), task[1])
    elif task[0] == "lear":
        res = models.lear_forecasts(panel)
    elif task[0] == "class":
        res = models.class_forecasts(task[1], data.model_frame(panel))
    else:
        res = models.pool_forecasts(data.features(panel), task[1], task[2])
    path = os.path.join(data.MK, f"{name}.pkl")
    pd.to_pickle(res, path + ".tmp")
    os.replace(path + ".tmp", path)  # an interrupted task leaves no cache file
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zones", nargs="*", default=data.ZONES)
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(data.MK, exist_ok=True)
    todo = [(z, n, t) for z in a.zones for n, t in tasks(z) if not os.path.exists(os.path.join(data.MK, f"{n}.pkl"))]
    print(f"{len(todo)} tasks to run", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs or os.cpu_count()) as ex:
        for f in as_completed([ex.submit(run_task, *job) for job in todo]):
            print("done", f.result(), flush=True)


if __name__ == "__main__":
    main()
