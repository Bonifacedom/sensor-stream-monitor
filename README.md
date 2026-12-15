# Sensor stream monitor

**Detecting pump and valve faults from live sensor data, on a network that loses, repeats and reorders messages.**

Industrial monitoring needs two things at once: a detector that notices a fault, and a pipeline that does not corrupt the data on the way to it. This project builds both and measures how each affects the other. It uses the [Skoltech Anomaly Benchmark (SKAB)](https://github.com/waico/SKAB): 34 experiments on a water-circulation rig with flow, pressure, temperature, vibration, current and voltage sensors.

![Flow rate and fault score during a valve closure](results/example.png)

*A valve at the pump inlet closes. Flow drops, and the score crosses the alarm limit.*

## Findings

| Detector | F1 (95% interval) | Matthews correlation | False alarms | Missed |
|---|---|---|---|---|
| Always alarm (no skill) | 0.70 | 0.00 | 100% | 0% |
| Hotelling T² | 0.53 (0.39–0.64) | 0.23 | 21% | 57% |
| Shewhart | 0.75 (0.71–0.79) | 0.42 | 40% | 18% |
| EWMA | 0.76 (0.72–0.80) | 0.43 | 42% | 16% |
| **Multivariate EWMA** | **0.82 (0.79–0.86)** | **0.61** | **23%** | **16%** |

- **A classical control chart is competitive with deep learning here.** The benchmark's own leaderboard lists a best F1 of 0.78, from a convolutional autoencoder. Both use the first 400 readings of each run as the normal baseline, but tuning procedures may differ, so this is an indication rather than a ranking.
- **F1 alone is misleading on this benchmark.** More than half of the scored readings are faults, so an alarm that never switches off scores 0.70. Matthews correlation gives it 0, and is used for all tuning here.
- **Network quality limits detection quality.** With delays averaging 5 seconds, scoring immediately loses 52% of readings and all detection skill. Waiting 15 seconds loses 2.4% and recovers nearly all of it.

![Effect of waiting for late data](results/lateness.png)

## Design

```mermaid
flowchart LR
    S[Sensors] --> N[Unreliable network<br/>late, repeated, reordered]
    N --> D[Drop repeats]
    D --> W[Reorder buffer<br/>released by watermark]
    W --> C[Control chart<br/>per device]
    C --> T[(SQLite: scores, state<br/>and position, one commit)]
    T -. restart .-> D
```

**Crash safety.** Scores, detector state, buffers and the input position are saved in one transaction. A restarted process resumes from the last commit, so every reading counts exactly once. In 10 trials, the engine was killed 15 times each at random points, both before and after commits. All 10 produced exactly the same 23,265 scores as an uninterrupted run.

**The detector.** Each channel is standardised against the first 400 readings and smoothed exponentially. The score is the Mahalanobis distance of the smoothed vector, so it reacts when channels stop moving together, not only when one leaves its range. The covariance is estimated from the smoothed signal itself, because the textbook formula assumes independent readings and sensor noise is not independent. The baseline is then frozen, so a slow fault cannot be learned as normal.

**Speed.** About 30,000 messages per second on one CPU core, in plain Python.

## Evaluation

Smoothing and alarm limit are never chosen on the experiments they are scored on. The runs form three groups (valve 1, valve 2, other faults), and each group is scored with settings picked on the other two. Intervals come from resampling whole experiments. Details and settings are in [`results/results.json`](results/results.json).

## Run it

```bash
pip install -e ".[dev]"
python -m monitor     # downloads the data and reproduces every number, under a minute
pytest
```

## Limitations

- **A 23% false-alarm rate is too high for an operator.** A real system would need a persistence rule or a higher limit, at the cost of missing more.
- About 85% of those false alarms come after the fault ends, while the rig is still returning to normal and the labels already say "normal".
- The data comes from one laboratory rig, with about 20 minutes per run. Wear, seasons and planned changes of operating point are not represented.
- The network is simulated with exponential delays. Long outages are not.

## Data

SKAB by Iurii Katser and Vyacheslav Kozitsin (GPL-3.0). It is downloaded at a pinned commit and not included here.

## License

Code: MIT.
