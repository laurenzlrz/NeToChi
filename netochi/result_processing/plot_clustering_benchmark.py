#!/usr/bin/env python3
"""
Line plots of the clustering runtimes measured by netochi/benchmark_clusterers.py, to show how
each clusterer scales with the input size.

One panel per input graph: x = total number of neurons, y = runtime (both log scale).
  - line + marker   mean over seeds; drawn only for sizes where every seed finished,
                    because a mean over the surviving seeds would be biased low
  - error bar       +/- one standard deviation over seeds (on the log scale the lower end is
                    clipped so it stays positive)
  - hollow marker   at least one seed hit the time limit (drawn at the limit)
Colour encodes the algorithm, line style the strategy: solid = top-down, dashed = bottom-up.
Clusterers listed in EXCLUDE (by default Random, which takes almost no time) are not plotted.

Usage: set the variables in the CONFIGURATION block below, then run
    python -m netochi.result_processing.plot_clustering_benchmark
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "clustering_benchmark"
CSV_FILE = RESULTS_DIR / "clustering_benchmark.csv"
OUT_FILES_LOG = [RESULTS_DIR / "clustering_benchmark.pdf", RESULTS_DIR / "clustering_benchmark.png"]
OUT_FILES_LINEAR = [RESULTS_DIR / "clustering_benchmark_linear.pdf", RESULTS_DIR / "clustering_benchmark_linear.png"]

TIME_COLUMN = "cluster_time_s"   # "cluster_time_s" (wall time) or "cpu_time_s"
TIME_LIMIT_S = 1800.0            # same as TIME_LIMIT_S in benchmark_clusterers.py; None hides the limit line
SHOW_STD = True                  # show +/- one standard deviation over seeds as error bars
EXCLUDE = ["Random"]             # clusterer names in the CSV that are not plotted

# Clusterer name in the CSV (get_name()) -> (algorithm, bottom-up?). The algorithm picks the colour,
# bottom-up the dashed line. Names not listed here are plotted under their raw name.
CLUSTERERS: Dict[str, Tuple[str, bool]] = {
    "KaMinPar": ("KaMinPar", False),
    "BottomUpkaMinParClusterFunction": ("KaMinPar", True),
    "KaMinParBottomUp": ("KaMinPar", True),
    "KaHyPar": ("KaHyPar", False),
    "BottomUpkaHyParClusterFunction": ("KaHyPar", True),
    "KaHyParBottomUp": ("KaHyPar", True),
    "KaHyParHyperedges": ("KaHyPar-HE", False),
    "BottomUpkaHyParHyperedgesClusterFunction": ("KaHyPar-HE", True),
    "KaHyParHyperedgesBottomUp": ("KaHyPar-HE", True),
    "MysoreMETIS": ("METIS", False),
    "SpectralTreeClusterer": ("Spectral", False),
    "QAP": ("QAP", False),
    "HCDFill": ("HCD", False),
    "hSBMFill": ("hSBM", False),
    "Random": ("Random", False),
}
BASELINE = "Random"  # drawn in neutral grey, listed last

# Categorical palette (fixed order, never cycled), one slot per algorithm in order of first appearance
# in ALGORITHM_ORDER, then in the CSV.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ALGORITHM_ORDER = ["KaMinPar", "KaHyPar", "KaHyPar-HE", "METIS", "Spectral", "QAP", "HCD", "hSBM"]
BASELINE_COLOR = "#8a8984"
TEXT_PRIMARY = "#1f1e1c"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"

STATUS_OK, STATUS_TIMEOUT = "ok", "timeout"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        sys.exit(f"{path} not found - run `python -m netochi.benchmark_clusterers` first.")
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["clusterer"] not in EXCLUDE]
    for r in rows:
        r["total_neurons"] = int(r["total_neurons"])
        r["time"] = float(r[TIME_COLUMN]) if r.get(TIME_COLUMN) not in (None, "") else float("nan")
        algorithm, bottom_up = CLUSTERERS.get(r["clusterer"], (r["clusterer"], False))
        r["algorithm"], r["bottom_up"] = algorithm, bottom_up
        r["label"] = algorithm + (" (BU)" if bottom_up else "")
    return rows


def series_order(rows: List[Dict[str, Any]]) -> List[Tuple[str, bool]]:
    """(algorithm, bottom_up) pairs: configured algorithms first, unknown ones next, baseline last;
    top-down before bottom-up."""
    present = {(r["algorithm"], r["bottom_up"]) for r in rows}
    algorithms = [a for a in ALGORITHM_ORDER if any(p[0] == a for p in present)]
    algorithms += [a for a in dict.fromkeys(r["algorithm"] for r in rows)
                   if a not in algorithms and a != BASELINE]
    if any(p[0] == BASELINE for p in present):
        algorithms.append(BASELINE)
    return [(a, bu) for a in algorithms for bu in (False, True) if (a, bu) in present]


def by_runtime(rows: List[Dict[str, Any]], series: List[Tuple[str, bool]]) -> List[Tuple[str, bool]]:
    """Series sorted slowest first, for the legend. Series are compared at the largest input size first,
    then the next smaller one, and so on; the time at a size is the mean over all input graphs and seeds,
    and a timeout or skip counts as infinitely slow."""
    sizes = sorted({r["total_neurons"] for r in rows}, reverse=True)

    def key(s: Tuple[str, bool]) -> Tuple[float, ...]:
        runs = [r for r in rows if (r["algorithm"], r["bottom_up"]) == s]
        times = []
        for n in sizes:
            at_n = [r for r in runs if r["total_neurons"] == n]
            ok = [r["time"] for r in at_n if r["status"] == STATUS_OK]
            times.append(statistics.mean(ok) if ok and len(ok) == len(at_n) else float("inf"))
        return tuple(times)

    return sorted(series, key=key, reverse=True)


def colors_for(series: List[Tuple[str, bool]]) -> Dict[str, str]:
    """Colour per algorithm. More algorithms than palette slots are not given generated hues:
    the extra ones are drawn in the baseline grey (with a warning)."""
    algorithms = [a for a in dict.fromkeys(a for a, _ in series) if a != BASELINE]
    colors = {a: SERIES_COLORS[i] for i, a in enumerate(algorithms[:len(SERIES_COLORS)])}
    extra = algorithms[len(SERIES_COLORS):]
    if extra:
        print(f"Warning: more than {len(SERIES_COLORS)} algorithms; drawing {', '.join(extra)} in grey. "
              f"Remove some from the CSV or split the plot.", file=sys.stderr)
    colors.update({a: BASELINE_COLOR for a in extra + [BASELINE]})
    return colors


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot(rows: List[Dict[str, Any]], log_scale: bool = True) -> plt.Figure:
    graphs = list(dict.fromkeys(r["input_graph"] for r in rows))
    series = series_order(rows)
    color = colors_for(series)  # colour follows the algorithm, not its rank in the legend
    sizes_all = sorted({r["total_neurons"] for r in rows})
    any_timeout = any(r["status"] == STATUS_TIMEOUT for r in rows)

    fig, axes = plt.subplots(1, len(graphs), figsize=(6.4 * len(graphs), 5.2), squeeze=False,
                             sharey=True, constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, graph in zip(axes[0], graphs):
        by_series: Dict[Tuple[str, bool], Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["input_graph"] == graph:
                by_series[(r["algorithm"], r["bottom_up"])][r["total_neurons"]].append(r)

        for key in series:
            if key not in by_series:
                continue
            algorithm, bottom_up = key
            c = color[algorithm]
            line_n, line_t, line_std, timeout_n = [], [], [], []
            for n, runs in sorted(by_series[key].items()):
                ok = [r for r in runs if r["status"] == STATUS_OK]
                attempted = [r for r in runs if r["status"] in (STATUS_OK, STATUS_TIMEOUT)]
                if ok and len(ok) == len(attempted):
                    line_n.append(n)
                    times = [r["time"] for r in ok]
                    line_t.append(statistics.mean(times))
                    line_std.append(statistics.stdev(times) if len(times) > 1 else 0.0)
                if any(r["status"] == STATUS_TIMEOUT for r in runs):
                    timeout_n.append(n)
            ax.plot(line_n, line_t, color=c, linewidth=2, linestyle=(0, (5, 3)) if bottom_up else "-",
                    marker="s" if bottom_up else "o", markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=3)
            if SHOW_STD and line_n:
                # on a log axis a bar reaching 0 or below cannot be drawn: clip it just above 0
                lower = [min(sd, 0.95 * t) for t, sd in zip(line_t, line_std)] if log_scale else line_std
                ax.errorbar(line_n, line_t, yerr=[lower, line_std], fmt="none", ecolor=c, elinewidth=1.2,
                            capsize=3, capthick=1.2, alpha=0.8, zorder=2)
            if timeout_n and TIME_LIMIT_S is not None:
                ax.scatter(timeout_n, [TIME_LIMIT_S] * len(timeout_n), facecolors="none", edgecolors=c,
                           s=80, linewidths=1.5, marker="s" if bottom_up else "o", zorder=3)

        # Draw the limit line only if something hit it; otherwise it only compresses the curves.
        if TIME_LIMIT_S is not None and any_timeout:
            ax.axhline(TIME_LIMIT_S, color=TEXT_SECONDARY, linewidth=1, linestyle=":", zorder=1)
            ax.annotate(f"time limit {TIME_LIMIT_S:g} s (hollow = hit limit)", xy=(0.01, TIME_LIMIT_S),
                        xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                        fontsize=8, color=TEXT_SECONDARY)
        if log_scale:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(sizes_all)
        ax.set_xticklabels([str(n) for n in sizes_all])
        ax.minorticks_off()
        ax.set_xticks([], minor=True)
        _style_axis(ax, graph if len(graphs) > 1 else None)  # panel title only needed with several graphs
    axes[0][0].set_ylabel("wall time [s]" if TIME_COLUMN == "cluster_time_s" else "CPU time [s]",
                          fontsize=9, color=TEXT_SECONDARY)

    handles = [Line2D([], [], color=color[a], linewidth=2, linestyle=(0, (5, 3)) if bu else "-",
                      marker="s" if bu else "o", markersize=6, markeredgecolor=SURFACE,
                      label=a + (" (BU)" if bu else "")) for a, bu in by_runtime(rows, series)]
    fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize=9,
               labelcolor=TEXT_PRIMARY)
    return fig


def _style_axis(ax: Any, title: Optional[str]) -> None:
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, fontsize=11, color=TEXT_PRIMARY, loc="left")
    ax.set_xlabel("total neurons", fontsize=9, color=TEXT_SECONDARY)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main() -> None:
    rows = load(CSV_FILE)
    if not any(r["status"] == STATUS_OK for r in rows):
        sys.exit("No successful runs in the CSV, nothing to plot.")
    for log_scale, out_files in ((True, OUT_FILES_LOG), (False, OUT_FILES_LINEAR)):
        fig = plot(rows, log_scale=log_scale)
        for out in out_files:
            fig.savefig(out, dpi=200, facecolor=SURFACE)
            print(f"wrote {out}")
        plt.close(fig)


if __name__ == "__main__":
    main()
