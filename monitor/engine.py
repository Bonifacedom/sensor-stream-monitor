"""A small stream processor with event-time ordering and crash recovery.

Messages may arrive late, out of order or more than once. For each device the
engine holds readings in a buffer until the watermark (newest event time minus
the allowed lateness) passes them, then scores them in event-time order.

Scores, detector state, buffers and the input offset are committed in a single
SQLite transaction. After a crash the engine resumes from the last commit, so
each reading affects the output exactly once.
"""

import heapq
import json
import sqlite3
from collections.abc import Callable, Sequence

import numpy as np

from .detectors import ControlChart

SCHEMA = """
CREATE TABLE IF NOT EXISTS score (device TEXT, ts INTEGER, score REAL, alarm INTEGER,
                                  PRIMARY KEY (device, ts));
CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK (id = 0), body TEXT);
"""


class _Device:
    def __init__(self, detector: ControlChart):
        self.detector = detector
        self.heap: list = []  # (ts, values)
        self.newest = self.emitted = -(2**62)
        self.seen: set[int] = set()  # recent timestamps, for telling repeats from late data


class Engine:
    def __init__(self, database: str, make_detector: Callable[[], ControlChart], limit: float,
                 lateness: int = 10, batch: int = 500):
        self.db = sqlite3.connect(database)
        self.db.executescript(SCHEMA)
        self.make_detector, self.limit = make_detector, limit
        self.lateness, self.batch = lateness, batch
        self.devices: dict[str, _Device] = {}
        self.offset = 0
        self.counts = {"scored": 0, "duplicate": 0, "late": 0}
        self._load()

    def run(self, log: Sequence[tuple[str, int, list[float]]], finish: bool = True) -> None:
        """Process `log` from the committed offset onwards."""
        while self.offset < len(log):
            rows = []
            for device, ts, values in log[self.offset:self.offset + self.batch]:
                rows += self._accept(device, ts, values)
            self._commit(rows, min(self.offset + self.batch, len(log)))
        if finish:
            rows = [r for name, d in self.devices.items() for r in self._drain(name, d, 2**62)]
            self._commit(rows, self.offset)

    def _accept(self, name, ts, values) -> list[tuple]:
        d = self.devices.get(name)
        if d is None:
            d = self.devices[name] = _Device(self.make_detector())
        if ts in d.seen:
            self.counts["duplicate"] += 1
            return []
        if ts <= d.emitted:
            self.counts["late"] += 1
            return []
        d.seen.add(ts)
        heapq.heappush(d.heap, (ts, list(values)))
        d.newest = max(d.newest, ts)
        return self._drain(name, d, d.newest - self.lateness)

    def _drain(self, name, d, watermark) -> list[tuple]:
        rows = []
        while d.heap and d.heap[0][0] <= watermark:
            ts, values = heapq.heappop(d.heap)
            d.emitted = ts
            score = d.detector.update(np.array(values, dtype=float))
            if score is not None:
                rows.append((name, ts, score, int(score > self.limit)))
            self.counts["scored"] += 1
        if len(d.seen) > 4096:
            cut = d.newest - 2048
            d.seen = {t for t in d.seen if t >= cut}
        return rows

    def _commit(self, rows, offset) -> None:
        body = json.dumps({
            "offset": offset, "counts": self.counts,
            "devices": {n: {"heap": d.heap, "newest": d.newest, "emitted": d.emitted,
                            "seen": sorted(d.seen), "detector": d.detector.state()}
                        for n, d in self.devices.items()},
        })
        with self.db:  # one transaction: output and position move together
            # A plain INSERT: a repeated key would mean the guarantee is broken.
            self.db.executemany("INSERT INTO score VALUES (?, ?, ?, ?)", rows)
            self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES (0, ?)", (body,))
        self.offset = offset

    def _load(self) -> None:
        row = self.db.execute("SELECT body FROM checkpoint").fetchone()
        if row is None:
            return
        body = json.loads(row[0])
        self.offset, self.counts = body["offset"], body["counts"]
        for name, s in body["devices"].items():
            d = self.devices[name] = _Device(self.make_detector())
            d.detector.restore(s["detector"])
            d.heap = [(ts, values) for ts, values in s["heap"]]
            d.newest, d.emitted, d.seen = s["newest"], s["emitted"], set(s["seen"])

    def scores(self) -> list[tuple]:
        return self.db.execute("SELECT * FROM score ORDER BY device, ts").fetchall()
