"""Evaluation that keeps parameter choice away from the runs being scored."""

import itertools

import numpy as np

from .data import Run
from .detectors import FAMILIES, ControlChart

LIMITS = (0.8, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.5, 8.0)
WARMUP = 400  # same training prefix as the published SKAB leaderboard


def score_run(run: Run, multivariate: bool, smoothing: float) -> np.ndarray:
    chart = ControlChart(smoothing, multivariate, WARMUP)
    return np.array([s for s in map(chart.update, run.values) if s is not None])


def confusion(alarm: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(tp, fp, fn, tn)"""
    return np.array([np.sum(alarm & truth), np.sum(alarm & ~truth),
                     np.sum(~alarm & truth), np.sum(~alarm & ~truth)], dtype=float)


def metrics(c: np.ndarray) -> dict:
    tp, fp, fn, tn = c
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"f1": 2 * tp / (2 * tp + fp + fn), "false_alarm_rate": fp / (fp + tn),
            "missed_alarm_rate": fn / (fn + tp),
            "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0}


def onset_delay(run: Run, alarm: np.ndarray) -> float | None:
    """Seconds from fault onset to the first alarm during the fault."""
    truth, seconds = run.anomaly[WARMUP:], run.seconds[WARMUP:]
    if not truth.any() or run.anomaly[:WARMUP].any():
        return None  # onset is not inside the scored part
    hits = np.flatnonzero(alarm & truth)
    onset = seconds[np.argmax(truth)]
    return float(seconds[hits[0]] - onset) if len(hits) else np.inf


def cross_validate(runs: list[Run], draws: int = 4000, seed: int = 1):
    """Leave one group of experiments out: valve 1, valve 2, or other faults.

    Smoothing and alarm limit are chosen on the other groups by Matthews
    correlation. F1 is not used for the choice because an alarm that never
    switches off already scores well on it (see `always_alarm`).
    """
    truths = [r.anomaly[WARMUP:] for r in runs]
    groups = sorted({r.group for r in runs})
    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, len(runs), (draws, len(runs)))
    results, alarms_by_family = {}, {}

    def summarise(alarms):
        per_run = np.array([confusion(a, t) for a, t in zip(alarms, truths, strict=True)])
        boot = [metrics(per_run[pick].sum(0)) for pick in resamples]
        out = metrics(per_run.sum(0))
        for key in ("f1", "mcc"):
            out[f"{key}_lo"], out[f"{key}_hi"] = (
                float(v) for v in np.percentile([b[key] for b in boot], [2.5, 97.5]))
        delays = [d for r, a in zip(runs, alarms, strict=True)
                  if (d := onset_delay(r, a)) is not None]
        out["median_delay_s"] = float(np.median(delays))
        out["faults_detected"] = int(np.isfinite(delays).sum())
        out["faults_scored"] = len(delays)
        return {k: round(float(v), 4) for k, v in out.items()}

    results["Always alarm"] = summarise([np.ones_like(t) for t in truths]) | {"chosen": {}}
    for name, (multivariate, smoothings) in FAMILIES.items():
        scores = {s: [score_run(r, multivariate, s) for r in runs] for s in smoothings}
        table = {(s, lim): np.array([confusion(x > lim, t)
                                     for x, t in zip(scores[s], truths, strict=True)])
                 for s, lim in itertools.product(smoothings, LIMITS)}
        alarms, chosen = [None] * len(runs), {}
        for group in groups:
            tune = np.array([r.group != group for r in runs])
            best = max(table, key=lambda k: metrics(table[k][tune].sum(0))["mcc"])  # noqa: B023
            chosen[group] = {"smoothing": best[0], "limit": best[1]}
            for i, r in enumerate(runs):
                if r.group == group:
                    alarms[i] = scores[best[0]][i] > best[1]
        results[name] = summarise(alarms) | {"chosen": chosen}
        alarms_by_family[name] = alarms
    return results, alarms_by_family
