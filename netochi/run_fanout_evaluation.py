"""
Fan-out evaluation.

Runs a small subset of the experiments of `run_experiments.py` and configures the Fan-out of every
resulting mapping with the exact algorithm of the report (Section "Fan-Out Assignment"):

* Every source neuron i chooses a hierarchical bit string (HBS), i.e. one set of branches A_l per
  router level l. A core is reached iff its path from the root uses only selected branches, so the
  reached set is D = A_L x ... x A_1 (subtree coupling).
* Cost of neuron i:  alpha * (Fan-in allowed edges of i into cores outside D) + beta * |D|.
  Only beta / alpha matters, so alpha = 1. Ties are broken towards the smaller reached set, so
  beta / alpha = 0 is the smallest Fan-out that keeps every edge ("lossless").
* The optimum is found by enumerating all (2^R - 1)^L non-empty HBS plus the empty one, which is
  exact and cheap for the binary routers used here (27 sets for 3 levels, 81 for 4 levels).

For every mapping and every beta / alpha, the script reports how many cores the average Fan-out allows, how many
hardware connections stay unused, and how many edges the Fan-out cuts off. As a reference it also
reports the "uncoupled" Fan-out without subtree coupling (allow exactly the cores whose gain is positive).

Run (from the repository root):
    pixi run python -m netochi.run_fanout_evaluation            # subset below, ~20 min
    pixi run python -m netochi.run_fanout_evaluation --quick    # 128 neurons, 1 seed, smoke test

Output: results/fanout_run_XXX/
    fanout_results.csv   one row per (input, mapper, beta / alpha)
    fanout_summary.csv   mean and std over the seeds
    dumps/fanout_report.txt, dumps/summary_report.txt
    plots/fanout_tradeoff.{png,pdf}
"""
import argparse
import itertools
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from netochi.input_generator.erdos_renyi_factory import ErdosRenyiConfig
from netochi.input_generator.interfaces import HWBaseInputFactory, MosaicMappingInput
from netochi.input_generator.mosaic_hardware_config import MosaicHardwareConfig
from netochi.input_generator.mosaic_network_factory import MosaicNetworkConfig
from netochi.input_generator.noisy_mosaic_network_factory import NoisyMosaicNetworkConfig
from netochi.input_generator.swta_factory import SwtaGeneratorConfig
from netochi.mapping.bottom_up_mapper import ConstraintGraphMode, SliceSolveMode
from netochi.mapping.feedback_loop_mapper import FeedbackLoopConfig
from netochi.mapping.interfaces import BaseMosaicMappingState
from netochi.mapping.random_mapper import RandomMapperConfig
from netochi.mapping.three_step_mapping.clustering.clusterer.kaMinPar_cluster import KaMinParHierarchicalClusterer
from netochi.mapping.three_step_mapping.clustering.clusterer.random_clusterer import RandomClusterer
from netochi.mapping.three_step_mapping.local_address_assignment.random_address_assigner import RandomAddressAssigner
from netochi.mapping.three_step_mapping.local_address_assignment.top_down_local_address_assigner import \
    TopDownLocalAddressAssignerConfig
from netochi.mapping.three_step_mapping.slice_assignment.optimal_slice_assigner import OptimalSliceAssigner
from netochi.mapping.three_step_mapping.three_step_hw_mapper import ThreeStepHwMapperConfig
from netochi.objectives.obj_inconsistency import InconsistencyRelativeObjectiveConfig
from netochi.pipeline.config import PipelineOutput, PipelineOutputConfig
from netochi.pipeline.interfaces import PipelineConsumer
from netochi.pipeline.metrics import ObjectiveMetricConfig
from netochi.pipeline.pipeline_consumer.reporter import SummaryReporterConfig
from netochi.pipeline.results import ExperimentResult, PipelineSummary
from netochi.pipeline.runner.baseline_provider import (
    MosaicGroundTruthBaselineProviderConfig,
    RandomMosaicBaselineProviderConfig,
)
from netochi.pipeline.runner.evaluator_bundle import EvaluatorBundle
from netochi.pipeline.runner.runner import ExperimentTaskBase, ExperimentTaskRun, PipelineRunner, TaskBundle
from netochi.pipeline.validator import ValidatorConfig

# ======================= CONFIGURE THE SUBSET HERE =============================

# Same core size (64 neurons) with 3 and 4 router levels, i.e. 8 and 16 cores. The Fan-out matters
# more the more cores there are, so the deeper tree is the more interesting one.
HW_CONFIGS = [
    MosaicHardwareConfig(neurons_per_core=64, router_levels=3),  # 512 neurons, 8 cores
    MosaicHardwareConfig(neurons_per_core=64, router_levels=4),  # 1024 neurons, 16 cores
]
SEEDS = [1, 2, 3]

MOSAIC_PROBABILITY = 0.5
NOISE_EPSILON = 0.1
# sWTA (as in the report): one cluster per core, p_intra = 1 inside a cluster (fixed in the generator)
SWTA_PARAMS = {"inhibitory_ratio": 0.2, "p_neighbor": 0.1, "p_e_to_i": 0.2, "p_i_to_e": 0.8}
GRAPHS = ["mosaic", "noisy_mosaic", "swta", "erdos_renyi"]  # task labels, in report order

# beta / alpha: price of reaching one core, in lost edges. 0 = smallest lossless Fan-out.
BETA_OVER_ALPHA = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

QUICK_HW_CONFIGS = [MosaicHardwareConfig(neurons_per_core=16, router_levels=3)]  # 128 neurons
QUICK_SEEDS = [1]

# Display names follow the legend of the report (appendix, "Mapping algorithms").
GRAPH_NAMES = {"mosaic": "Mosaic", "noisy_mosaic": "Noisy Mosaic", "swta": "sWTA", "erdos_renyi": "Erdős–Rényi"}
MAPPER_STYLE = {  # fixed color and marker per mapper; the random baseline is gray
    "KaMinPar_KL": ("#0077BB", "o"),
    "Feedback_RandomInit": ("#EE7733", "s"),
    "RandomMapper": ("#777777", "^"),
}


def create_mappers() -> List[Tuple[str, Any]]:
    """(label, mapper): the best three-step mapper, the feedback loop, and the random baseline."""
    return [
        ("KaMinPar_KL", ThreeStepHwMapperConfig(
            clusterer=KaMinParHierarchicalClusterer(),
            address_assigner=TopDownLocalAddressAssignerConfig(
                slice_solve_mode=SliceSolveMode.KL_CONSTRAINED_BISECTION,
                constraint_graph_mode=ConstraintGraphMode.CLIQUE).create(),
            slice_assigner=OptimalSliceAssigner()).create()),
        ("Feedback_RandomInit", FeedbackLoopConfig(
            core_initializer=RandomClusterer(), address_initializer=RandomAddressAssigner()).create()),
        ("RandomMapper", RandomMapperConfig().create()),
    ]

# ==============================================================================


# ----------------------------- Fan-out algorithm ------------------------------

def core_distance_matrix(hw: MosaicHardwareConfig) -> np.ndarray:
    cores = range(hw.total_cores)
    return np.array([[hw.core_distance(a, b) for b in cores] for a in cores], dtype=int)


def core_paths(hw: MosaicHardwareConfig) -> np.ndarray:
    """(C, L) array: column l-1 is the branch p_l(c) that the path to core c takes below level l.
    Matches MosaicHardwareConfig.core_distance, where level l is the base-R digit l-1 of c."""
    cores = np.arange(hw.total_cores)
    R = hw.nodes_per_router
    return np.stack([(cores // R ** (level - 1)) % R for level in range(1, hw.router_levels + 1)], axis=1)


def admissible_reached_sets(hw: MosaicHardwareConfig, max_sets: int = 200_000) -> np.ndarray:
    """(K, C) bool: the reached core set D of every admissible HBS (plus the empty one), sorted by |D|.

    An HBS selects a non-empty branch set A_l per level; D = {c : p_l(c) in A_l for all l}."""
    R, L, C = hw.nodes_per_router, hw.router_levels, hw.total_cores
    n_sets = (2 ** R - 1) ** L + 1
    if n_sets > max_sets:
        raise ValueError(f"{n_sets} HBS to enumerate for R={R}, L={L}; use a heuristic for this hardware.")
    branch_sets = [np.array([(mask >> r) & 1 for r in range(R)], dtype=bool) for mask in range(1, 2 ** R)]
    paths = core_paths(hw)
    sets = [np.zeros(C, dtype=bool)]
    for choice in itertools.product(branch_sets, repeat=L):
        reached = np.ones(C, dtype=bool)
        for level_idx, branches in enumerate(choice):
            reached &= branches[paths[:, level_idx]]
        sets.append(reached)
    sets_arr = np.array(sets)
    return sets_arr[np.argsort(sets_arr.sum(axis=1), kind="stable")]


def fanin_tables(state: BaseMosaicMappingState[Any]) -> Dict[str, Any]:
    """Per (source neuron, core) counts that the Fan-out decision needs.

    W[i, c]: edges of i into core c that the Fan-in allows (lost if c is not reached).
    H[i, c]: neurons in core c that listen to i, i.e. hardware connections of i into c."""
    hw = state.hw_to_evaluate
    graph = state.mapping_input.graph
    c, x, s = np.asarray(state.c, dtype=int), np.asarray(state.x, dtype=int), np.asarray(state.s, dtype=int)
    N, C, L, n = graph.num_vertices(), hw.total_cores, hw.router_levels, hw.neurons_per_core

    # slice of every neuron's own local index at every distance (column 0 unused)
    own_slice = np.zeros((N, L + 1), dtype=int)
    for d in range(1, L + 1):
        starts = (np.arange(hw.num_slices_at_distance(d)) * n) // hw.num_slices_at_distance(d)
        own_slice[:, d] = np.searchsorted(starts, x, side="right") - 1

    dist = core_distance_matrix(hw)
    edges = graph.get_edges()
    src, tgt = edges[:, 0].astype(int), edges[:, 1].astype(int)
    d_edge = dist[c[src], c[tgt]]
    allowed = (d_edge == 0) | (s[tgt, d_edge] == own_slice[src, d_edge])

    W = np.zeros((N, C), dtype=np.int64)
    np.add.at(W, (src[allowed], c[tgt[allowed]]), 1)

    dist_from_src = dist[c]  # (N, C)
    H = np.zeros((N, C), dtype=np.int64)
    rows, cols = np.nonzero(dist_from_src == 0)
    H[rows, cols] = np.bincount(c, minlength=C)[cols]
    for d in range(1, L + 1):
        listeners = np.zeros((C, hw.num_slices_at_distance(d)), dtype=np.int64)  # neurons of core c on slice k
        np.add.at(listeners, (c, s[:, d]), 1)
        rows, cols = np.nonzero(dist_from_src == d)
        H[rows, cols] = listeners[cols, own_slice[rows, d]]

    return {"W": W, "H": H, "n_edges": len(src), "n_allowed": int(allowed.sum()), "C": C}


def optimal_fanout(W: np.ndarray, reached_sets: np.ndarray, beta_over_alpha: float) -> np.ndarray:
    """(N, C) bool: optimal reached cores of every source neuron (exact, ties -> smaller set)."""
    gain = W @ reached_sets.T.astype(np.int64) - beta_over_alpha * reached_sets.sum(axis=1)
    is_best = gain >= gain.max(axis=1, keepdims=True) - 1e-9
    return reached_sets[np.argmax(is_best, axis=1)]  # sets are sorted by size: first best = smallest


def evaluate_fanout(tables: Dict[str, Any], reached_sets: np.ndarray, beta_over_alpha: float) -> Dict[str, float]:
    W, H, E, C = tables["W"], tables["H"], tables["n_edges"], tables["C"]
    n_allowed = tables["n_allowed"]
    reached = optimal_fanout(W, reached_sets, beta_over_alpha)
    ideal = W > beta_over_alpha  # no subtree coupling: reach exactly the cores with positive gain

    kept, kept_ideal = int((W * reached).sum()), int((W * ideal).sum())
    hw_connections, hw_connections_full = int((H * reached).sum()), int(H.sum())
    unused, unused_full = hw_connections - kept, hw_connections_full - n_allowed
    cost = (n_allowed - kept) + beta_over_alpha * reached.sum()
    cost_ideal = (n_allowed - kept_ideal) + beta_over_alpha * ideal.sum()
    return {
        "beta_over_alpha": beta_over_alpha,
        "edges": E,
        "fanin_inconsistency_frac": (E - n_allowed) / E,
        "fanout_lost_frac": (n_allowed - kept) / E,
        "total_inconsistency_frac": (E - kept) / E,
        "allowed_cores": reached.sum(axis=1).mean(),
        "allowed_cores_frac": reached.sum(axis=1).mean() / C,
        "allowed_cores_ideal": ideal.sum(axis=1).mean(),
        "allowed_cores_ideal_frac": ideal.sum(axis=1).mean() / C,
        "hw_connections": hw_connections,
        "hw_connections_no_fanout": hw_connections_full,
        "unused_connections": unused,
        "unused_connections_no_fanout": unused_full,
        "unused_reduction": 1.0 - unused / unused_full if unused_full > 0 else 0.0,
        "cost": cost,
        "cost_ideal": cost_ideal,
        "coupling_overhead": cost / cost_ideal - 1.0 if cost_ideal > 0 else 0.0,
    }


# ----------------------------- pipeline consumer ------------------------------

class FanOutReporter(PipelineConsumer[MosaicMappingInput, BaseMosaicMappingState[Any], BaseMosaicMappingState[Any]]):
    """Configures the optimal Fan-out of every mapping for all beta / alpha and reports the results."""

    CSV_NAME = "fanout_results"

    def __init__(self, pipeline_output: PipelineOutput, betas: List[float]) -> None:
        self.pipeline_output = pipeline_output
        self.betas = betas
        self.rows: List[Dict[str, Any]] = []
        self._reached_sets: Dict[Tuple[int, int], np.ndarray] = {}

    def consume_result(self, result: ExperimentResult) -> None:
        state = result.state
        if result.error or state is None:
            return
        hw = state.hw_to_evaluate
        key = (hw.nodes_per_router, hw.router_levels)
        if key not in self._reached_sets:
            self._reached_sets[key] = admissible_reached_sets(hw)

        t0 = time.time()
        tables = fanin_tables(state)
        rows = [evaluate_fanout(tables, self._reached_sets[key], beta) for beta in self.betas]
        fanout_time = (time.time() - t0) / len(self.betas)

        meta = {
            "graph": result.labels.task,
            "neurons": hw.total_neurons,
            "cores": hw.total_cores,
            "levels": hw.router_levels,
            "mapper": result.labels.mapper or result.mapper_name,
            "seed": result.seed,
            "input_id": result.input_id,
            "network": network_params(result.labels.task, hw),
            "mapper_time_s": result.raw_metrics.get("Time (s)", np.nan),
            "fanout_time_s": fanout_time,
        }
        new_rows = [{**meta, **row} for row in rows]
        self.rows.extend(new_rows)
        self.pipeline_output.append_to_csv(pd.DataFrame(new_rows), self.CSV_NAME)
        lossless = rows[0]
        self.pipeline_output.print_console(
            f"  --> Fan-out (lossless): {lossless['allowed_cores']:.1f}/{hw.total_cores} allowed cores in average Fan-out, "
            f"unused connections -{100 * lossless['unused_reduction']:.0f}%")

    def consume(self, data: PipelineSummary) -> None:
        if not self.rows:
            self.pipeline_output.print_console("\nNo Fan-out results to report.")
            return
        df = pd.DataFrame(self.rows)
        self.pipeline_output.save_to_csv(df, self.CSV_NAME)
        summary = self._summarize(df)
        params = self._network_params(df)
        self.pipeline_output.save_to_csv(summary.reset_index(), "fanout_summary")
        self.pipeline_output.print_console(self._report(summary, params), "fanout_report")
        self._plot(summary, params)
        self._write_latex_tables(summary, self.pipeline_output.run_path / "latex")

    # ---- aggregation and text report ----

    @staticmethod
    def _summarize(df: pd.DataFrame) -> pd.DataFrame:
        df = df.assign(graph=pd.Categorical(df["graph"], categories=GRAPHS, ordered=True),
                       mapper=pd.Categorical(df["mapper"], categories=list(MAPPER_STYLE), ordered=True))
        keys = ["graph", "neurons", "cores", "mapper", "beta_over_alpha"]
        metrics = ["fanin_inconsistency_frac", "fanout_lost_frac", "total_inconsistency_frac",
                   "allowed_cores", "allowed_cores_frac", "allowed_cores_ideal", "allowed_cores_ideal_frac",
                   "unused_reduction", "coupling_overhead", "mapper_time_s", "fanout_time_s"]
        grouped = df.groupby(keys, observed=True)[metrics]
        summary = grouped.mean().join(grouped.std().add_suffix("_std")).join(grouped.size().rename("runs"))
        return summary.sort_index()

    @staticmethod
    def _network_params(df: pd.DataFrame) -> Dict[Tuple[str, int, int], str]:
        """(graph, neurons, cores) -> generator parameters of that network."""
        return df.groupby(["graph", "neurons", "cores"])["network"].first().to_dict()

    @staticmethod
    def _pct(mean: float, std: float) -> str:
        return f"{100 * mean:5.1f} ±{100 * (0 if np.isnan(std) else std):4.1f}"

    def _report(self, summary: pd.DataFrame, params: Dict[Tuple[str, int, int], str]) -> str:
        lines = ["", "=" * 110, "FAN-OUT EVALUATION", "=" * 110,
                 f"Mean ± std over {int(summary.runs.max())} seeds. "
                 "Percentages of all edges of the graph unless stated otherwise.",
                 "Allowed cores: cores in the average Fan-out D(H) of a neuron (with subtree coupling) / all cores; uncoupled: optimum without subtree coupling.",
                 "Unused -%: reduction of hardware connections that carry no edge, relative to no Fan-out.", "",
                 "Networks (binary routers; every network fills the hardware, one sWTA cluster per core):"]
        for (graph, neurons, cores), text in sorted(params.items(), key=lambda kv: (GRAPHS.index(kv[0][0]), kv[0][1])):
            lines.append(f"  {GRAPH_NAMES[graph]:<13} {neurons:>5} neurons, {cores:>2} cores: {text}")
        lines.append("")

        lossless = summary.xs(0.0, level="beta_over_alpha")
        lines += ["-" * 110, "1) Lossless Fan-out (beta/alpha -> 0): smallest HBS that keeps every allowed edge",
                  "-" * 110,
                  f"{'Graph':<13} {'N':>5} {'C':>3}  {'Mapper':<20} {'Fan-in incons. %':>17} "
                  f"{'Allowed cores':>13} {'uncoupl.':>8} {'Unused -%':>11}"]
        for (graph, neurons, cores, mapper), row in lossless.iterrows():
            lines.append(
                f"{GRAPH_NAMES[graph]:<13} {neurons:>5} {cores:>3}  {mapper:<20} "
                f"{self._pct(row.fanin_inconsistency_frac, row.fanin_inconsistency_frac_std):>17} "
                f"{row.allowed_cores:>8.2f}/{cores:<4} {row.allowed_cores_ideal:>8.2f} "
                f"{self._pct(row.unused_reduction, row.unused_reduction_std):>11}")

        lines += ["", "-" * 110, "2) Trade-off: raising beta/alpha drops cores with few edges",
                  "   Allowed % = allowed cores in average Fan-out / all cores, Lost % = edges cut off by the Fan-out, "
                  "Coupling = cost overhead of the HBS vs. the uncoupled optimum", "-" * 110]
        for (graph, neurons, cores), block in summary.groupby(level=["graph", "neurons", "cores"], observed=True):
            lines.append(f"\n{GRAPH_NAMES[graph]}, {neurons} neurons, {cores} cores "
                         f"({params[(graph, neurons, cores)]})")
            header = f"  {'beta/alpha':>10} |" + "|".join(f" {m:^30} " for m in block.index.unique('mapper'))
            sub = f"  {'':>10} |" + "|".join(
                f" {'Allowed %':>9} {'Lost %':>9} {'Coupling':>9} " for _ in block.index.unique('mapper'))
            lines += [header, sub]
            for beta in self.betas:
                cells = []
                for mapper in block.index.unique("mapper"):
                    r = block.loc[(graph, neurons, cores, mapper, beta)]
                    cells.append(f" {100 * r.allowed_cores_frac:>9.1f} {100 * r.fanout_lost_frac:>9.2f} "
                                 f"{100 * r.coupling_overhead:>8.1f}% ")
                lines.append(f"  {beta:>10g} |" + "|".join(cells))
        lines += ["", f"Fan-out computation: {1000 * summary.fanout_time_s.mean():.1f} ms per mapping "
                      f"and beta/alpha on average.", "=" * 110]
        return "\n".join(lines)

    # ---- LaTeX tables for the report ----

    def _write_latex_tables(self, summary: pd.DataFrame, directory: Path) -> None:
        """Writes booktabs tables (means over the seeds): the lossless Fan-out, and the trade-off per hardware."""
        directory.mkdir(parents=True, exist_ok=True)
        tex = lambda name: name.replace("_", "\\_")

        lossless = summary.xs(0.0, level="beta_over_alpha")
        rows, previous_graph = [], None
        for (graph, neurons, cores), block in lossless.groupby(level=["graph", "neurons", "cores"], observed=True):
            if previous_graph is not None:
                rows.append("\\midrule" if graph != previous_graph else "\\addlinespace")
            previous_graph = graph
            for (_, _, _, mapper), r in block.iterrows():
                rows.append(f"{GRAPH_NAMES[graph]} & {neurons} & {cores} & {tex(mapper)} & "
                            f"{100 * r.fanin_inconsistency_frac:.1f} & {r.allowed_cores:.2f} & "
                            f"{r.allowed_cores_ideal:.2f} & {100 * r.unused_reduction:.1f} \\\\")
        (directory / "fanout_lossless.tex").write_text("\n".join([
            "\\begin{tabular}{lrrlrrrr}", "\\toprule",
            "Graph & $N$ & $C$ & Mapper & Fan-in incons.\\ (\\%) & Allowed cores & Uncoupled & "
            "Unused conn.\\ $-$\\% \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", ""]))

        for (neurons, cores), block in summary.groupby(level=["neurons", "cores"], observed=True):
            rows = []
            for graph in block.index.unique("graph"):
                if rows:
                    rows.append("\\addlinespace")
                for mapper in block.xs(graph, level="graph").index.unique("mapper"):
                    cells = []
                    for beta in self.betas:
                        r = block.loc[(graph, neurons, cores, mapper, beta)]
                        cells.append(f"{100 * r.allowed_cores_frac:.0f} / {100 * r.fanout_lost_frac:.1f}")
                    rows.append(f"{GRAPH_NAMES[graph]} & {tex(mapper)} & " + " & ".join(cells) + " \\\\")
            header = " & ".join(f"{beta:g}" for beta in self.betas)
            (directory / f"fanout_tradeoff_{neurons}n.tex").write_text("\n".join([
                f"\\begin{{tabular}}{{ll{'c' * len(self.betas)}}}", "\\toprule",
                f" & & \\multicolumn{{{len(self.betas)}}}{{c}}{{$\\beta/\\alpha$}} \\\\",
                f"\\cmidrule(lr){{3-{2 + len(self.betas)}}}",
                f"Graph & Mapper & {header} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", ""]))

    # ---- plot ----

    @staticmethod
    def _plot_params(text: str, max_len: int = 40) -> str:
        """Parameter line for a panel title: subscripts as mathtext, long lines split in two."""
        parts = text.split(", ")
        if len(text) > max_len and len(parts) > 2:
            half = (len(parts) + 1) // 2
            text = ", ".join(parts[:half]) + ",\n" + ", ".join(parts[half:])
        return re.sub(r"\b([pr])_(\w+)", r"$\1_{\2}$", text)

    def _plot(self, summary: pd.DataFrame, params: Dict[Tuple[str, int, int], str]) -> None:
        """Trade-off curves: allowed cores in average Fan-out / all cores vs. all inconsistent edges (Fan-in + Fan-out),
        one panel per graph and hardware. The right end of a curve (beta/alpha = 0) is the Fan-in
        inconsistency of the mapping itself."""
        graphs = [g for g in GRAPHS if g in summary.index.unique("graph")]
        sizes = sorted(summary.reset_index()[["neurons", "cores"]].drop_duplicates().itertuples(index=False))
        fig, axes = plt.subplots(len(sizes), len(graphs), figsize=(3.2 * len(graphs), 2.9 * len(sizes)),
                                 squeeze=False, constrained_layout=True)
        for row_idx, (neurons, cores) in enumerate(sizes):
            for col_idx, graph in enumerate(graphs):
                ax = axes[row_idx][col_idx]
                block = summary.xs((graph, neurons, cores), level=["graph", "neurons", "cores"])
                for mapper in block.index.unique("mapper"):
                    curve = block.xs(mapper, level="mapper")
                    color, marker = MAPPER_STYLE.get(mapper, ("#333333", "o"))
                    xs, ys = 100 * curve.allowed_cores_frac, 100 * curve.total_inconsistency_frac
                    ax.plot(xs, ys, color=color, marker=marker, markersize=5, linewidth=1.5,
                            markeredgecolor="white", markeredgewidth=1.0, label=mapper)
                    if mapper == "KaMinPar_KL":  # label beta/alpha once, on the best mapper's curve
                        last = (np.inf, np.inf)
                        for beta, px, py in zip(curve.index, xs, ys):
                            if abs(px - last[0]) < 6 and abs(py - last[1]) < 6:
                                continue  # skip labels that would collide with the previous one
                            ax.annotate(f"{beta:g}", (px, py), textcoords="offset points", xytext=(4, 3),
                                        fontsize=7, color="#444444")
                            last = (px, py)
                ax.set_title(f"{GRAPH_NAMES[graph]}, {neurons} neurons, {cores} cores\n"
                             f"{self._plot_params(params[(graph, neurons, cores)])}", fontsize=8.5)
                ax.set_xlim(0, 105)
                ax.set_ylim(0, 100)
                ax.grid(True, color="#E5E5E5", linewidth=0.6)
                ax.set_axisbelow(True)
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
                ax.tick_params(labelsize=8)
                if row_idx == len(sizes) - 1:
                    ax.set_xlabel("Allowed cores in average Fan-out / all cores (%)", fontsize=8)
                if col_idx == 0:
                    ax.set_ylabel("Inconsistent edges (%)", fontsize=8)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), fontsize=8, frameon=False,
                   title="Numbers on the KaMinPar_KL curves: β/α (cost of one allowed core in lost edges; "
                         "0 = lossless Fan-out). The other curves use the same values in the same order.",
                   title_fontsize=8)
        self.pipeline_output.save_plot(plt, "fanout_tradeoff")


# ----------------------------- task definition ------------------------------

def network_params(graph: str, hw: MosaicHardwareConfig) -> str:
    """Generator parameters of an input network, for the report and the plot titles."""
    if graph == "mosaic":
        return f"p = {MOSAIC_PROBABILITY}"
    if graph == "noisy_mosaic":
        return f"p = {MOSAIC_PROBABILITY}, ε = {NOISE_EPSILON}"
    if graph == "swta":
        return (f"p_intra = 1, p_inter = {SWTA_PARAMS['p_neighbor']}, p_EI = {SWTA_PARAMS['p_e_to_i']}, "
                f"p_IE = {SWTA_PARAMS['p_i_to_e']}, r_I = {SWTA_PARAMS['inhibitory_ratio']}")
    if graph == "erdos_renyi":
        return (f"p = {er_probability_matching_mosaic(hw, MOSAIC_PROBABILITY):.3f} "
                f"(edges of Mosaic p = {MOSAIC_PROBABILITY})")
    raise ValueError(f"Unknown graph {graph}")


def er_probability_matching_mosaic(hw: MosaicHardwareConfig, p_mosaic: float) -> float:
    """ER edge probability with the expected edge count of a Mosaic graph with p_mosaic (binary routers),
    as in run_experiments.py."""
    n = hw.neurons_per_core
    allowed_per_neuron = (n - 1) + hw.router_levels * n / 2
    return p_mosaic * allowed_per_neuron / (hw.total_neurons - 1)


def input_factories(graph: str, hw_configs: List[MosaicHardwareConfig], seeds: List[int]
                    ) -> List[Tuple[Tuple[Optional[float], int, int], HWBaseInputFactory[MosaicMappingInput]]]:
    def factory(hw: MosaicHardwareConfig, seed: int) -> HWBaseInputFactory[MosaicMappingInput]:
        if graph == "mosaic":
            return MosaicNetworkConfig(hw_config=hw, probability=MOSAIC_PROBABILITY, seed=seed).create()
        if graph == "noisy_mosaic":
            return NoisyMosaicNetworkConfig(hw_config=hw, probability=MOSAIC_PROBABILITY, seed=seed,
                                            epsilon=NOISE_EPSILON).create()
        if graph == "swta":
            return SwtaGeneratorConfig(hw_config=hw, num_clusters=hw.total_cores,
                                       neurons_per_cluster=hw.neurons_per_core, seed=seed, **SWTA_PARAMS).create()
        if graph == "erdos_renyi":
            return ErdosRenyiConfig(hw_config=hw, n=hw.total_neurons, seed=seed,
                                    probability=er_probability_matching_mosaic(hw, MOSAIC_PROBABILITY)).create()
        raise ValueError(f"Unknown graph {graph}")

    p = MOSAIC_PROBABILITY if graph != "swta" else None
    return [((p, hw.total_neurons, seed), factory(hw, seed)) for hw in hw_configs for seed in seeds]


def build_runner(output: PipelineOutput, hw_configs: List[MosaicHardwareConfig], seeds: List[int],
                 fanout_reporter: FanOutReporter) -> PipelineRunner:
    metrics = [ObjectiveMetricConfig(objective_config=InconsistencyRelativeObjectiveConfig()).create()]
    hooks = [(ValidatorConfig(pipeline_output=output).create(), None)]
    mappers = create_mappers()

    def task_runs(baseline: Any) -> List[ExperimentTaskRun]:
        bundle = EvaluatorBundle(metrics_w_baselines=[(m, baseline) for m in metrics], hooks=hooks)
        return [ExperimentTaskRun(evaluator_bundle=bundle, mapper=mapper, mapper_label=label)
                for label, mapper in mappers]

    gt_runs = task_runs(MosaicGroundTruthBaselineProviderConfig().create())
    random_runs = task_runs(RandomMosaicBaselineProviderConfig().create())
    tasks = [ExperimentTaskBase(input_generators=input_factories(graph, hw_configs, seeds),
                                evaluator_mapper_bundles=gt_runs if "mosaic" in graph else random_runs,
                                config=output, label=graph)
             for graph in GRAPHS]
    consumers = [SummaryReporterConfig(pipeline_output=output).create(), fanout_reporter]
    task_bundle = TaskBundle(tasks=tasks, consumer=consumers, config=output)
    return PipelineRunner(task_bundle=task_bundle, config=output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="128 neurons and one seed (smoke test)")
    args = parser.parse_args()

    hw_configs, seeds = (QUICK_HW_CONFIGS, QUICK_SEEDS) if args.quick else (HW_CONFIGS, SEEDS)
    output = PipelineOutputConfig(run_prefix="fanout_run_", plot_format=["png", "pdf"]).create()
    reporter = FanOutReporter(pipeline_output=output, betas=BETA_OVER_ALPHA)

    print("=" * 100)
    print(f"Fan-out evaluation -> {output.run_path}")
    print("=" * 100)
    build_runner(output, hw_configs, seeds, reporter).run()


if __name__ == "__main__":
    main()
