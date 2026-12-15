import numpy as np
import pytest

from monitor import evaluate
from monitor.data import Run
from monitor.detectors import ControlChart
from monitor.engine import Engine
from monitor.network import transmit
from monitor.robustness import run_with_crashes


def make_run(name="pump", n=700, fault=None, seed=0, channels=3):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, channels))
    anomaly = np.zeros(n, dtype=bool)
    if fault:
        values[fault:] += 3
        anomaly[fault:] = True
    return Run(name, np.arange(n) + 1_000_000, values, anomaly)


def chart(warmup=200):
    return ControlChart(0.1, multivariate=True, warmup=warmup)


def test_detects_a_shift_and_stays_quiet_before_it():
    run = make_run(fault=500)
    scores = [chart_score for c in [chart()] for chart_score in map(c.update, run.values)]
    assert all(s is None for s in scores[:200])
    assert max(scores[200:500]) < 2
    assert min(scores[520:]) > 3


def test_baseline_is_frozen_after_warmup():
    c = chart()
    for x in make_run(fault=250).values:
        c.update(x)
    assert np.abs(c.mean).max() < 0.5  # the +3 fault never entered the baseline


def test_multivariate_chart_sees_broken_correlation():
    """Two channels that move together start to disagree, each within its range."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=600)
    values = np.column_stack([base, base + 0.05 * rng.normal(size=600)])
    values[400:] = np.array([1.0, -1.0])
    single, multi = ControlChart(1.0, False, 300), ControlChart(1.0, True, 300)
    s = [single.update(x) for x in values][-1]
    m = [multi.update(x) for x in values][-1]
    assert s < 1 < m


def test_missing_reading_holds_last_value():
    a, b = chart(), chart()
    values = make_run().values
    for x in values[:300]:
        a.update(x)
        b.update(x)
    broken = values[300].copy()
    broken[1] = np.nan
    repaired = values[300].copy()
    repaired[1] = values[299][1]
    assert a.update(broken) == b.update(repaired)


def test_engine_matches_offline_scores_despite_disorder_and_duplicates():
    runs = [make_run("a", seed=1), make_run("b", seed=2)]
    log = transmit(runs, mean_delay=2, duplicate=0.2, seed=3)
    engine = Engine(":memory:", chart, 3.0, lateness=200)
    engine.run(log)
    assert engine.counts["late"] == 0
    assert engine.counts["duplicate"] == len(log) - 1400
    for run in runs:
        c = chart()
        expected = [s for s in map(c.update, run.values) if s is not None]
        actual = [s for d, _, s, _ in engine.scores() if d == run.name]
        assert actual == expected


def test_late_data_is_counted_not_silently_scored():
    run = make_run(n=10)
    log = transmit([run])
    log.append(log.pop(2))  # the third message arrives last
    engine = Engine(":memory:", chart, 3.0, lateness=2)
    engine.run(log)
    assert engine.counts == {"scored": 9, "duplicate": 0, "late": 1}


@pytest.mark.parametrize("seed", range(5))
def test_crashes_do_not_change_the_output(tmp_path, seed):
    runs = [make_run("a", n=900, fault=600, seed=1), make_run("b", n=900, seed=2)]
    log = transmit(runs, mean_delay=3, duplicate=0.1, seed=4)
    clean = run_with_crashes(str(tmp_path / "clean.db"), log, 0, 0, batch=100)
    crashed = run_with_crashes(str(tmp_path / "crash.db"), log, 8, seed, batch=100)
    assert len(clean) > 900
    assert crashed == clean


def test_metrics_on_known_counts():
    m = evaluate.metrics(np.array([8.0, 2.0, 2.0, 8.0]))
    assert m["f1"] == pytest.approx(0.8)
    assert m["false_alarm_rate"] == pytest.approx(0.2)
    assert m["mcc"] == pytest.approx(0.6)
