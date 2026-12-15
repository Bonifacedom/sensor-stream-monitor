"""python -m monitor  - download data, run every experiment, write results/"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import data, evaluate, robustness

BLUE, ORANGE, MUTED, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"


def _style(ax, axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def detector_figure(results, path):
    names = [n for n in results if n != "Always alarm"][::-1]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for i, n in enumerate(names):
        r = results[n]
        ax.hlines(i, r["mcc_lo"], r["mcc_hi"], color=BLUE, lw=2)
        ax.plot(r["mcc"], i, "o", ms=9, color=BLUE, mec="white", mew=1.5)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.5, len(names) - 0.5)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Matthews correlation on held-out experiments (0 = no skill, 1 = perfect)",
                  color=MUTED)
    _style(ax, "x")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def lateness_figure(rows, path):
    x = [r["wait_s"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, scale, title in [(axes[0], "lost_share", 100, "Readings lost as too late (%)"),
                                  (axes[1], "mcc", 1, "Matthews correlation")]:
        ax.plot(x, [r[key] * scale for r in rows], "-o", color=BLUE, lw=2, ms=7, mec="white")
        ax.set_title(title, loc="left", fontsize=10, color="#191919")
        ax.set_xlabel("Seconds the engine waits for late data", color=MUTED)
        ax.set_ylim(min(0, min(r[key] * scale for r in rows) * 1.3))
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def example_figure(runs, name, path):
    run = next(r for r in runs if r.name == name)
    score = evaluate.score_run(run, True, robustness.SMOOTHING)
    t = (run.seconds - run.seconds[0]) / 60
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
    flow = data.CHANNELS.index("Volume Flow RateRMS")
    axes[0].plot(t, run.values[:, flow], color=BLUE, lw=1.2)
    axes[0].set_title("Volume flow rate", loc="left", fontsize=10)
    axes[1].plot(t[evaluate.WARMUP:], score, color=BLUE, lw=1.5)
    axes[1].axhline(robustness.LIMIT, color=ORANGE, lw=1.5)
    axes[1].text(t[5], robustness.LIMIT, "alarm limit", va="bottom", color=MUTED, fontsize=9)
    axes[1].set_title("Multivariate EWMA score", loc="left", fontsize=10)
    axes[1].set_xlabel("Minutes (shaded: labelled fault)", color=MUTED)
    for ax in axes:
        ax.axvspan(t[run.anomaly][0], t[run.anomaly][-1], color=ORANGE, alpha=0.12, lw=0)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(prog="monitor", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True)

    runs = data.load(args.data)
    detectors, _ = evaluate.cross_validate(runs)
    output = {
        "dataset": {"runs": len(runs), "readings": sum(len(r.seconds) for r in runs),
                    "commit": data.COMMIT},
        "detectors": detectors,
        "lateness": robustness.lateness_sweep(runs),
        "crash_test": robustness.crash_test(runs),
        "throughput": robustness.throughput(runs),
    }
    (args.results / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    detector_figure(detectors, args.results / "detectors.png")
    lateness_figure(output["lateness"], args.results / "lateness.png")
    example_figure(runs, "valve1/5.csv", args.results / "example.png")
    print(json.dumps(output, indent=1))


if __name__ == "__main__":
    main()
