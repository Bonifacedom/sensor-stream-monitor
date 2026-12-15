"""How the engine behaves when the network is bad or the process dies."""

import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np

from .data import Run
from .detectors import ControlChart
from .engine import Engine
from .evaluate import WARMUP, confusion, metrics
from .network import transmit

SMOOTHING, LIMIT = 0.05, 3.0


def make_chart() -> ControlChart:
    return ControlChart(SMOOTHING, multivariate=True, warmup=WARMUP)


class Killed(RuntimeError):
    pass


def run_with_crashes(path: str, log, crashes: int, seed: int, **options) -> list[tuple]:
    """Process `log`, killing the engine at random moments around its commits."""
    rng = np.random.default_rng(seed)
    remaining = crashes
    while True:
        engine = Engine(path, make_chart, LIMIT, **options)
        if remaining:
            commit, countdown = engine._commit, int(rng.integers(1, 6))
            before = bool(rng.random() < 0.5)

            def flaky(rows, offset, commit=commit, before=before):
                nonlocal countdown
                countdown -= 1
                if countdown == 0 and before:
                    raise Killed  # work done but not saved
                commit(rows, offset)
                if countdown == 0:
                    raise Killed  # saved, but the process never learns that

            engine._commit = flaky
        try:
            engine.run(log)
            return engine.scores()
        except Killed:
            remaining -= 1
        finally:
            engine.db.close()


def crash_test(runs: list[Run], trials: int = 10, crashes: int = 15) -> dict:
    log = transmit(runs, mean_delay=3, duplicate=0.05, seed=11)
    with tempfile.TemporaryDirectory() as tmp:
        clean = run_with_crashes(f"{tmp}/clean.db", log, 0, 0, batch=250)
        identical = sum(
            run_with_crashes(f"{tmp}/{i}.db", log, crashes, i, batch=250) == clean
            for i in range(trials))
    return {"trials": trials, "crashes_per_trial": crashes, "rows": len(clean),
            "trials_identical_to_clean_run": identical}


def lateness_sweep(runs: list[Run], waits=(0, 2, 5, 10, 15, 20, 30, 45), mean_delay=5.0) -> list:
    log = transmit(runs, mean_delay=mean_delay, duplicate=0.05, seed=5)
    total = sum(len(r.seconds) for r in runs)
    rows = []
    for wait in waits:
        engine = Engine(":memory:", make_chart, LIMIT, lateness=wait)
        engine.run(log)
        alarm = {(d, ts): a for d, ts, _, a in engine.scores()}
        c = np.zeros(4)
        for r in runs:
            # A reading that was dropped can never raise an alarm.
            a = np.array([alarm.get((r.name, int(t)), 0) for t in r.seconds[WARMUP:]], dtype=bool)
            c += confusion(a, r.anomaly[WARMUP:])
        rows.append({"wait_s": wait, "lost_share": round(1 - engine.counts["scored"] / total, 4),
                     **{k: round(float(v), 4) for k, v in metrics(c).items()}})
    return rows


def throughput(runs: list[Run]) -> dict:
    log = transmit(runs, mean_delay=3, duplicate=0.05, seed=2)
    with tempfile.TemporaryDirectory() as tmp:
        engine = Engine(str(Path(tmp) / "t.db"), make_chart, LIMIT)
        start = time.perf_counter()
        engine.run(log)
        seconds = time.perf_counter() - start
    return {"messages": len(log), "seconds": round(seconds, 2),
            "messages_per_second": round(len(log) / seconds), "sqlite": sqlite3.sqlite_version}
