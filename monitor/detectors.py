"""Online control charts.

Every detector sees one reading at a time and keeps a small, serialisable
state. The first `warmup` readings are treated as normal operation and define
the baseline; after that the baseline is frozen, so a slow fault cannot teach
the detector that it is normal.

The score is the chart statistic divided by its largest value during warm-up,
so 1.0 means "as extreme as anything seen in normal operation". An alarm is
raised when the score exceeds a limit that the caller chooses.
"""

import numpy as np

SETTLE = 20  # readings ignored at the start while the average settles


class ControlChart:
    """Exponentially weighted chart over several channels.

    multivariate=False: largest standardised deviation of any single channel.
    multivariate=True:  Mahalanobis distance, which also reacts when channels
                        stop moving together (a multivariate EWMA chart).
    smoothing=1.0 removes the averaging and gives the classical Shewhart and
    Hotelling T-squared charts.
    """

    def __init__(self, smoothing: float, multivariate: bool, warmup: int = 400,
                 shrinkage: float = 0.05):
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        if warmup <= SETTLE + 1:
            raise ValueError(f"warmup must exceed {SETTLE + 1}")
        self.smoothing, self.multivariate = smoothing, multivariate
        self.warmup, self.shrinkage = warmup, shrinkage
        self.history: list[np.ndarray] | None = []
        self.last: np.ndarray | None = None

    def update(self, reading: np.ndarray) -> float | None:
        """Return the score, or None during warm-up."""
        x = np.asarray(reading, dtype=float)
        if self.last is not None:
            x = np.where(np.isfinite(x), x, self.last)  # hold last value through dropouts
        else:
            x = np.nan_to_num(x)
        self.last = x
        if self.history is not None:
            self.history.append(x)
            if len(self.history) == self.warmup:
                self._fit()
            return None
        self.average = self._step(self.average, x)
        return float(self._statistic(self.average) / self.reference)

    def _step(self, average, x):
        z = (x - self.mean) / self.scale
        return average + self.smoothing * (z - average)

    def _statistic(self, average) -> float:
        if self.multivariate:
            return float(np.sqrt(average @ self.precision @ average))
        return float(np.abs(average).max())

    def _fit(self) -> None:
        data = np.array(self.history)
        self.mean, self.scale = data.mean(0), data.std(0) + 1e-6
        average, path = np.zeros(data.shape[1]), []
        for x in data:
            average = self._step(average, x)
            path.append(average)
        # Covariance of the averaged signal itself. The textbook shortcut scales
        # the raw covariance and assumes independent readings; sensor noise is
        # autocorrelated, which makes that estimate too small.
        settled = np.array(path[SETTLE:])
        cov = np.cov(settled, rowvar=False).reshape(data.shape[1], -1)
        cov = (1 - self.shrinkage) * cov + self.shrinkage * np.diag(np.diag(cov))
        self.precision = np.linalg.inv(cov + 1e-6 * np.eye(len(cov)))
        self.reference = max(self._statistic(a) for a in settled)
        self.average = average
        self.history = None

    # --- checkpointing -----------------------------------------------------
    _ARRAYS = ("mean", "scale", "precision", "average")

    def state(self) -> dict:
        out = {"last": None if self.last is None else self.last.tolist()}
        if self.history is not None:
            out["history"] = [h.tolist() for h in self.history]
        else:
            out |= {k: getattr(self, k).tolist() for k in self._ARRAYS}
            out["reference"] = self.reference
        return out

    def restore(self, state: dict) -> None:
        self.last = None if state["last"] is None else np.array(state["last"])
        if "history" in state:
            self.history = [np.array(h) for h in state["history"]]
        else:
            self.history = None
            for k in self._ARRAYS:
                setattr(self, k, np.array(state[k]))
            self.reference = state["reference"]


# name -> (multivariate, smoothing values searched)
FAMILIES = {
    "Shewhart": (False, (1.0,)),
    "EWMA": (False, (0.3, 0.1, 0.05, 0.02)),
    "Hotelling T2": (True, (1.0,)),
    "Multivariate EWMA": (True, (0.3, 0.1, 0.05, 0.02)),
}
