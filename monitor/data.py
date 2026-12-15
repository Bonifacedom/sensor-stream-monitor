"""Download and read the Skoltech Anomaly Benchmark (SKAB) at a pinned commit."""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
BASE = f"https://raw.githubusercontent.com/waico/SKAB/{COMMIT}/data"
CHANNELS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
            "Thermocouple", "Voltage", "Volume Flow RateRMS"]
FILES = ([f"valve1/{i}.csv" for i in range(16)] + [f"valve2/{i}.csv" for i in range(4)]
         + [f"other/{i}.csv" for i in range(1, 15)])


@dataclass
class Run:
    """One experiment on the pump testbed."""

    name: str
    seconds: np.ndarray  # integer event time
    values: np.ndarray  # (n, channels)
    anomaly: np.ndarray  # bool

    @property
    def group(self) -> str:
        return self.name.split("/")[0]


def _fetch(name: str, folder: Path) -> None:
    path = folder / name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
        path.write_bytes(response.read())


def load(folder: Path = Path("data")) -> list[Run]:
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: _fetch(n, folder), FILES))
    runs = []
    for name in FILES:
        frame = pd.read_csv(folder / name, sep=";", parse_dates=["datetime"])
        frame = frame.sort_values("datetime")
        seconds = (frame["datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
        runs.append(Run(name, seconds.to_numpy(np.int64), frame[CHANNELS].to_numpy(float),
                        frame["anomaly"].to_numpy() > 0))
    return runs
