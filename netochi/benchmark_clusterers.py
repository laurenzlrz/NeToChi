"""
Runtime benchmark for the clusterers (first step of the three-step mapping).

Configure the hardware configs, seeds, input graphs and clusterers in the CONFIGURATION block below,
then run
    python -m netochi.benchmark_clusterers

For every (input graph, hardware config, seed) the input is generated and every clusterer is run on it.
Each run executes in its own subprocess, so a run that exceeds TIME_LIMIT_S (or crashes, or runs out
of memory) is killed without taking the benchmark down. Results are written to a CSV after every run,
and a summary table (median runtime per clusterer and input size) is printed at the end.

Timing:
  - cluster_time_s  wall time of clusterer.cluster(input) measured with time.perf_counter(); input
                    generation and process start-up are not included.
  - cpu_time_s      time.process_time() of the worker process (all its threads, but not external solver
                    subprocesses), useful to spot multi-threaded or out-of-process clusterers.

Once a clusterer hits the time limit on every seed of a hardware config, it is skipped for the larger
configs of that input graph (hardware configs are run in order of total_neurons).
On macOS, `caffeinate -i` keeps the machine from idle-sleeping while the benchmark runs.
"""
import csv
import multiprocessing as mp
import os
import queue
import signal
import statistics
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from typing import Any, Callable, Dict, List

import netochi.mapping.interfaces  # noqa: F401  must come first: objectives <-> mapping import cycle
from netochi.input_generator.mosaic_hardware_config import MosaicHardwareConfig
from netochi.input_generator.mosaic_network_factory import MosaicNetworkConfig
from netochi.input_generator.noisy_mosaic_network_factory import NoisyMosaicNetworkConfig
from netochi.input_generator.perturbed_mosaic_network_factory import PerturbedMosaicNetworkConfig
from netochi.mapping.three_step_mapping.clustering.clusterer.bottom_up_clusterer import BottomUpClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.kaHyPar_cluster import kaHyParClusterFunction, \
    KaHyParHierarchicalClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.kaHyPar_hyperedges_clusterer import \
    kaHyParHyperedgesClusterFunction, KaHyParHyperedgesClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.kaMinPar_cluster import KaMinParHierarchicalClusterer, \
    kaMinParClusterFunction
from netochi.mapping.three_step_mapping.clustering.clusterer.metis_clusterer import HierarchicalMetisClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.random_clusterer import RandomClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.spectral_tree_clusterer import SpectralTreeClusterer
from netochi.mapping.three_step_mapping.clustering.hcd_hw_clusterer import HcdHwClusterer
from netochi.mapping.three_step_mapping.clustering.hsbm_hw_clusterer import HsbmHwClusterer
from netochi.mapping.three_step_mapping.clustering.qap_hw_clusterer import QapHwClusterer

# ======================= CONFIGURE BENCHMARK HERE ============================

# ---------- hardware configuration ------------
HW_3L_1 = MosaicHardwareConfig(neurons_per_core=16, router_levels=3)   # 128 neurons
HW_3L_2 = MosaicHardwareConfig(neurons_per_core=32, router_levels=3)   # 256 neurons
HW_3L_3 = MosaicHardwareConfig(neurons_per_core=64, router_levels=3)   # 512 neurons
HW_4L_4 = MosaicHardwareConfig(neurons_per_core=64, router_levels=4)   # 1024 neurons
HW_4L_5 = MosaicHardwareConfig(neurons_per_core=128, router_levels=4)  # 2048 neurons

HW_CONFIGS: List[MosaicHardwareConfig] = [
    HW_4L_4, HW_4L_5, #HW_3L_1, HW_3L_2, HW_3L_3 #,
]

SEEDS = [1, 2, 3]

# ---------- input configuration ------------
# name -> function (hw_config, seed) -> input factory. Comment out entries to disable them.
INPUT_GRAPHS: Dict[str, Callable[[MosaicHardwareConfig, int], Any]] = {
    "mosaic_p0.5": lambda hw, seed: MosaicNetworkConfig(hw_config=hw, probability=0.5, seed=seed).create(),
    # "mosaic_p1.0": lambda hw, seed: MosaicNetworkConfig(hw_config=hw, probability=1.0, seed=seed).create(),
    # "noisy_mosaic_p0.5": lambda hw, seed: NoisyMosaicNetworkConfig(hw_config=hw, probability=0.5, seed=seed,
    #                                                                epsilon=0.1).create(),
    # "perturbed_mosaic_p0.5_0.1frac": lambda hw, seed: PerturbedMosaicNetworkConfig(
    #     hw_config=hw, probability=0.5, seed=seed, perturb_fraction=0.1, mode="swap").create(),
}

# ---------- clusterer configuration ------------
CLUSTERERS = [
    KaMinParHierarchicalClusterer(),
    BottomUpClusterer(clusterer=kaMinParClusterFunction),
    KaHyParHierarchicalClusterer(),
    BottomUpClusterer(clusterer=kaHyParClusterFunction),
    KaHyParHyperedgesClusterer(),
    BottomUpClusterer(clusterer=kaHyParHyperedgesClusterFunction),
    HierarchicalMetisClusterer(),
    SpectralTreeClusterer(),
    QapHwClusterer(),
    HcdHwClusterer(),
    HsbmHwClusterer(),
    RandomClusterer(),
]

# ---------- run configuration ------------
TIME_LIMIT_S = 1800.0          # per run; the run is killed after this
QUIET = True                   # hide the clusterers' own console output
PREVENT_SLEEP = True           # macOS only: run `caffeinate -i` while benchmarking
OUTPUT_DIR = os.path.join("results", "clustering_benchmark")
CSV_NAME = "clustering_benchmark.csv"

# ==============================================================================

FIELDS = ["input_graph", "input_id", "router_levels", "neurons_per_core", "total_cores", "total_neurons",
          "seed", "clusterer", "edges", "status", "cluster_time_s", "cpu_time_s", "input_time_s", "error"]
STATUS_OK, STATUS_TIMEOUT, STATUS_ERROR, STATUS_SKIPPED = "ok", "timeout", "error", "skipped"


def _worker(input_graph: str, hw_index: int, seed: int, clusterer_index: int,
            result_queue: "mp.Queue[Dict[str, Any]]") -> None:
    """Runs one (input, clusterer) case in a fresh process and puts a result dict on the queue.
    Only indices are passed: the spawned process re-imports this module and rebuilds the configuration."""
    os.setpgrp()  # own process group, so the parent can also kill solver subprocesses on timeout
    if QUIET:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)  # file-descriptor level, also silences native library output
        os.dup2(devnull, 2)
    result: Dict[str, Any] = {"status": STATUS_ERROR}
    try:
        t0 = time.perf_counter()
        mapping_input = INPUT_GRAPHS[input_graph](HW_CONFIGS[hw_index], seed).generate()
        result["input_time_s"] = time.perf_counter() - t0
        result["input_id"] = mapping_input.id
        result["edges"] = mapping_input.graph.num_edges()

        clusterer = CLUSTERERS[clusterer_index]
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        try:
            clusterer.cluster(mapping_input)
        finally:  # also recorded when the clusterer raises
            result["cluster_time_s"] = time.perf_counter() - t0
            result["cpu_time_s"] = time.process_time() - cpu0
        result["status"] = STATUS_OK
    except BaseException as e:  # report anything, including SystemExit from native libraries
        result["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:500]
        if not QUIET:
            traceback.print_exc()
    result_queue.put(result)


def _kill_group(proc: "mp.process.BaseProcess") -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    proc.join()


def run_case(ctx: Any, input_graph: str, hw_index: int, seed: int, clusterer_index: int) -> Dict[str, Any]:
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(input_graph, hw_index, seed, clusterer_index, result_queue))
    proc.start()
    # The limit covers the whole worker (imports + input generation + clustering), with slack for start-up.
    deadline = TIME_LIMIT_S * 1.1 + 30
    try:
        result = result_queue.get(timeout=deadline)
        proc.join(timeout=30)
        if proc.is_alive():
            _kill_group(proc)
    except queue.Empty:
        _kill_group(proc)
        exit_code = proc.exitcode
        if exit_code is not None and exit_code != -signal.SIGKILL:
            result = {"status": STATUS_ERROR, "error": f"worker died with exit code {exit_code}"}
        else:
            result = {"status": STATUS_TIMEOUT, "error": f"killed after {deadline:.0f}s"}
    if result["status"] == STATUS_OK and result.get("cluster_time_s", 0.0) >= TIME_LIMIT_S:
        result["status"] = STATUS_TIMEOUT
    return result


def run_benchmark(csv_path: str) -> List[Dict[str, Any]]:
    ctx = mp.get_context("spawn")
    hw_order = sorted(range(len(HW_CONFIGS)), key=lambda i: HW_CONFIGS[i].total_neurons)
    names = [c.get_name() for c in CLUSTERERS]
    rows: List[Dict[str, Any]] = []
    total = len(INPUT_GRAPHS) * len(hw_order) * len(SEEDS) * len(CLUSTERERS)
    done = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for input_graph in INPUT_GRAPHS:
            given_up: set = set()  # clusterers that timed out on all seeds of a smaller hardware config
            for hw_index in hw_order:
                hw = HW_CONFIGS[hw_index]
                statuses: Dict[int, List[str]] = defaultdict(list)
                for seed in SEEDS:
                    for ci, name in enumerate(names):
                        done += 1
                        row: Dict[str, Any] = {
                            "input_graph": input_graph, "router_levels": hw.router_levels,
                            "neurons_per_core": hw.neurons_per_core, "total_cores": hw.total_cores,
                            "total_neurons": hw.total_neurons, "seed": seed, "clusterer": name,
                        }
                        if ci in given_up:
                            row.update(status=STATUS_SKIPPED, error="timed out on a smaller hardware config")
                        else:
                            row.update(run_case(ctx, input_graph, hw_index, seed, ci))
                            statuses[ci].append(row["status"])
                        writer.writerow(row)
                        f.flush()
                        rows.append(row)
                        print(f"[{done:>4}/{total}] {input_graph:<20} N={hw.total_neurons:>5} seed={seed:<3} "
                              f"{name:<36} {_fmt_status(row)}", flush=True)
                for ci, sts in statuses.items():
                    if sts and all(s == STATUS_TIMEOUT for s in sts):
                        given_up.add(ci)
    return rows


def _fmt_status(row: Dict[str, Any]) -> str:
    if row["status"] == STATUS_OK:
        return f"time={row['cluster_time_s']:9.3f}s cpu={row['cpu_time_s']:9.3f}s"
    elapsed = f"time={row['cluster_time_s']:9.3f}s " if row.get("cluster_time_s") is not None else ""
    return f"{row['status'].upper()}  {elapsed}{row.get('error', '')}"


def print_summary(rows: List[Dict[str, Any]]) -> None:
    """Median wall time [s] per clusterer (rows) and input size (columns), one table per input graph.
    A cell is the median over seeds only if every seed finished; otherwise it shows the failure status."""
    for input_graph in dict.fromkeys(r["input_graph"] for r in rows):
        g_rows = [r for r in rows if r["input_graph"] == input_graph]
        sizes = sorted({r["total_neurons"] for r in g_rows})
        clusterers = list(dict.fromkeys(r["clusterer"] for r in g_rows))
        width = max(len(c) for c in clusterers) + 2
        print(f"\nMedian clustering time [s] on {input_graph} (columns: total neurons)")
        print(" " * width + "".join(f"{n:>11}" for n in sizes))
        for c in clusterers:
            cells = []
            for n in sizes:
                runs = [r for r in g_rows if r["clusterer"] == c and r["total_neurons"] == n]
                if runs and all(r["status"] == STATUS_OK for r in runs):
                    cells.append(f"{statistics.median(r['cluster_time_s'] for r in runs):11.3f}")
                else:
                    failed = [r["status"] for r in runs if r["status"] != STATUS_OK]
                    cells.append(f"{(failed[0] if failed else '-'):>11}")
            print(f"{c:<{width}}" + "".join(cells))


def prevent_sleep() -> None:
    """On macOS, keeps the machine from idle-sleeping until this process exits."""
    if sys.platform != "darwin":
        return
    try:
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except FileNotFoundError:
        print("Warning: caffeinate not found, the machine may go to sleep during the benchmark.")


def main() -> None:
    if not INPUT_GRAPHS or not CLUSTERERS or not HW_CONFIGS or not SEEDS:
        sys.exit("Configure at least one input graph, clusterer, hardware config and seed.")
    names = [c.get_name() for c in CLUSTERERS]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        sys.exit(f"Clusterer names must be unique, duplicated: {', '.join(duplicates)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, CSV_NAME)
    if PREVENT_SLEEP:
        prevent_sleep()

    print("=" * 100)
    print("Clusterer Runtime Benchmark")
    print("=" * 100)
    start = time.perf_counter()
    rows = run_benchmark(csv_path)
    print(f"\nFinished in {time.perf_counter() - start:.1f}s. Saved results to {csv_path}")
    print_summary(rows)


if __name__ == '__main__':
    main()
