"""Plot the measured Bank and Credit Card costs without modifying the manuscript PDFs."""
import argparse
import csv
import json
import math
from statistics import median
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1] / 'artifacts/revision'
OUTPUT = ROOT.parent
STYLES = {
    "EzBoost": ("#e31a1c", "o"),
    "SGBoost+": ("#ff7f00", "s"),
    "XGB_MPC": ("#007eae", "D"),
    "SGBoost": ("#009e8b", "^"),
    "XGB_MPC-": ("#8351a8", "v"),
}
AXES = (
    ("Tree levels", [(6, depth, 3) for depth in range(2, 7)], 1),
    ("Trees", [(trees, 3, 3) for trees in range(2, 7)], 0),
    ("Passive parties", [(6, 3, count) for count in range(1, 6)], 2),
)
DATASETS = ("bank", "credit")
SOURCES = {
    "main": {name: name for name in ("EzBoost", "SGBoost+", "XGB_MPC")},
    "sgboost": {"SGBoost": "SGBoost"},
    "ablation": {"XGB_MPC": "XGB_MPC-"},
}
EXPECTED = {(dataset, name, *case) for dataset in DATASETS for name in STYLES
            for _, cases, _ in AXES for case in cases}


def credit_rechecks():
    groups = {(6, 3): {}, (3, 1): {}}
    for source in ("credit", "credit_retry"):
        directory = ROOT / source
        if source == "credit_retry" and not directory.exists():
            continue
        settings = json.loads((directory / "plan.json").read_text())["settings"]
        if (settings["job_cpus"], settings["bins"], settings["tree_curve_mode"], settings["seed"]) != (8, 16, "cumulative", 42):
            raise ValueError(f"Incompatible recheck settings: {source}")
        with (directory / "results.csv").open(newline="") as stream:
            for record in csv.DictReader(stream):
                if record["status"] != "success":
                    continue
                group = groups[int(record["tree_levels"]), int(record["passive_parties"])]
                repeat = int(record["repeat"])
                config = (record["dataset"], record["algorithm"], int(record["trees"]),
                          float(record["bandwidth_MBps"]), float(record["latency_ms"]))
                if config != ("credit", "XGB_MPC", 6, 20, 30) or repeat in group:
                    raise ValueError(f"Unexpected recheck: {config}, repeat {repeat}")
                group[repeat] = record
    for (depth, passive), group in groups.items():
        if set(group) != {0, 1, 2}:
            raise ValueError(f"Incomplete Credit recheck: {depth}, {passive}")
        values = {}
        for field in ("training_seconds", "training_wire_bytes"):
            samples = [float(record[field]) for record in group.values()]
            if not all(math.isfinite(value) and value > 0 for value in samples):
                raise ValueError(f"Invalid recheck: {field}")
            values[field] = median(samples)
        yield ("credit", "XGB_MPC", 6, depth, passive), values


def collect():
    points = {}
    for source, names in SOURCES.items():
        directory = ROOT / source
        settings = json.loads((directory / "plan.json").read_text())["settings"]
        if (settings["job_cpus"], settings["bins"], settings["tree_curve_mode"], settings["seed"]) != (8, 16, "cumulative", 42):
            raise ValueError(f"Incompatible settings: {source}")
        if "XGB_MPC-" in names.values():
            jobs = list((directory / "jobs").glob("*.result.json"))
            if len(jobs) != 18 or any(json.loads(path.read_text()).get("histogram_protocol") !=
                    "SAD without index; per-feature shares reused within each tree" for path in jobs):
                raise ValueError("Incorrect ablation protocol")
        with (directory / "results.csv").open(newline="") as stream:
            for record in csv.DictReader(stream):
                if record["dataset"] not in DATASETS or record["algorithm"] not in names or record["status"] != "success":
                    continue
                key = (record["dataset"], names[record["algorithm"]], int(record["trees"]),
                       int(record["tree_levels"]), int(record["passive_parties"]))
                if key not in EXPECTED or key in points or (float(record["bandwidth_MBps"]), float(record["latency_ms"])) != (20, 30):
                    raise ValueError(f"Unexpected or duplicate measurement: {key}")
                values = {field: float(record[field]) for field in ("training_seconds", "training_wire_bytes")}
                if not all(math.isfinite(value) and value > 0 for value in values.values()):
                    raise ValueError(f"Invalid measurement: {key}")
                points[key] = values
    points.update(credit_rechecks())
    return points


def plot_group(points, metric, ylabel, scale, output, missing):
    susy = metric is None
    algorithms = ("SGBoost+", "XGB_MPC") if susy else tuple(STYLES)
    datasets = ("susy", "susy") if susy else DATASETS
    fig, panels = plt.subplots(len(datasets), 3, figsize=(7.16, 4.19), squeeze=False)
    fig.subplots_adjust(left=.10, right=.985, top=.88, bottom=.115,
                        wspace=.33, hspace=.34)
    for row, dataset in enumerate(datasets):
        if susy:
            metric, ylabel, scale = (("training_wire_bytes", "Communication (MB)", 1e6),
                                     ("training_seconds", "Training Time (s)", 1))[row]
        bars = metric == "training_wire_bytes"
        for col, (xlabel, cases, variation) in enumerate(AXES):
            ax = panels[row, col]
            ax.set_box_aspect(402.763125 / 475.005625)
            positions = np.array([case[variation] for case in cases])
            values = [points.get((dataset, algo, *case), {}).get(metric, np.nan)/scale
                      for algo in algorithms for case in cases]
            lower = 10**np.floor(np.log10(np.nanmin(values))) / 1.18
            upper = 10**np.ceil(np.log10(np.nanmax(values))) * 1.18
            ax.set_yscale("log")
            ax.set_ylim(lower, upper)
            for number, algo in enumerate(algorithms):
                color, marker = STYLES[algo]
                series = [points.get((dataset, algo, *case), {}).get(metric, np.nan)/scale for case in cases]
                if bars:
                    width = .76/len(algorithms)
                    valid = np.isfinite(series)
                    ax.bar(positions[valid]+(number-(len(algorithms)-1)/2)*width, np.array(series)[valid]-lower,
                           width, bottom=lower, color=color, alpha=.85,
                           edgecolor="black", linewidth=.5)
                else:
                    ax.plot(positions, series, color=color, marker=marker, markerfacecolor="white",
                            linewidth=1.1, markersize=4.5, markeredgewidth=1.05, zorder=4)
            ax.set_xticks(positions)
            ax.set_xlim(positions[0]-.55, positions[-1]+.55)
            ax.set_xlabel(xlabel, fontweight="bold", labelpad=3)
            if col == 0:
                ax.set_ylabel(ylabel, fontweight="bold", labelpad=4)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelsize=7, length=2.5, pad=2)
            ax.grid(which="major", axis="y", color="#555555", linewidth=.55)
            ax.grid(which="major", axis="x", color="#999999", linestyle="--", linewidth=.5)
            ax.grid(which="minor", axis="y", color="black", linestyle=":", linewidth=.3, alpha=.65)
            ax.set_axisbelow(False)
            for spine in ax.spines.values():
                spine.set_color("#cccccc")
                spine.set_linewidth(.5)
    if not susy:
        fig.text(.018, .70, "Bank", rotation=90, va="center", fontsize=9, fontweight="bold")
        fig.text(.018, .285, "Credit Card", rotation=90, va="center", fontsize=9, fontweight="bold")
    handles = [Patch(facecolor=color, alpha=.85) if bars else
               Line2D([], [], color=color, marker=marker, markerfacecolor="white", linewidth=1.1)
               for color,marker in (STYLES[a] for a in algorithms)]
    fig.legend(handles, [name.replace("_", "-") for name in algorithms] if susy else algorithms,
               ncol=len(algorithms), loc="upper center", bbox_to_anchor=(.54,.99), frameon=False)
    if missing:
        fig.text(.5, .009, f"Preview: {missing} missing measurements omitted", ha="center", fontsize=6)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--wait", action="store_true")
    modes.add_argument("--susy", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.labelsize": 8, "legend.fontsize": 8})
    if args.susy:
        points = {}
        expected = {("susy", name, *case) for name in ("SGBoost+", "XGB_MPC")
                    for _, cases, _ in AXES for case in cases}
        with (ROOT / "main/results.csv").open(newline="") as stream:
            for record in csv.DictReader(stream):
                if record["dataset"] != "susy" or record["algorithm"] not in ("XGB_MPC", "SGBoost+"):
                    continue
                key = ("susy", record["algorithm"], int(record["trees"]), int(record["tree_levels"]), int(record["passive_parties"]))
                if record["status"] != "success" or key in points:
                    raise ValueError(key)
                points[key] = {field: float(record[field]) for field in ("training_seconds", "training_wire_bytes")}
        if points.keys() != expected:
            raise ValueError("Incomplete SUSY measurements")
        plot_group(points, None, None, None, OUTPUT / "paper_susy_cpu8.pdf", 0)
        return
    suite = ROOT / "sgboost"
    deadline = time.monotonic() + 12 * 3600
    while True:
        points = collect()
        missing = len(EXPECTED - points.keys())
        if not missing or args.preview:
            break
        finished = suite / "finished.json"
        if not args.wait or (finished.exists() and time.time() - finished.stat().st_mtime > 120) or time.monotonic() > deadline:
            raise SystemExit(f"Missing {missing} measurements; final figures not generated.")
        time.sleep(30)
    suffix = "_preview" if missing else ""
    for metric, label, scale, stem in (
        ("training_wire_bytes", "Communication (MB)", 1e6, "paper_communication"),
        ("training_seconds", "Training Time (s)", 1, "paper_training_time_measured"),
    ):
        output = OUTPUT / f"{stem}_5methods{suffix}.pdf"
        plot_group(points, metric, label, scale, output, missing)
        print(output, flush=True)


if __name__ == "__main__":
    main()
