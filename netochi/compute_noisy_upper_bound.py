#!/usr/bin/env python3
"""
Upper bound on the optimal fraction of inconsistent edges for the noisy planted (Noisy Mosaic)
graphs.

A noisy planted graph consists of the planted edges (each allowed connection of the planted
assignment, sampled with probability p) plus noise edges (each forbidden connection, sampled with
probability epsilon). The planted assignment violates exactly the noise edges, so

    upper bound = #noise edges / #edges

is an upper bound on the optimal fraction of inconsistent edges (the quantity reported as
"Inconsistencies (Fraction)").

Two values are computed per hardware configuration:
  * analytic:  expected noise fraction  eps*F / (p*A + eps*F), where per target neuron
               A = number of allowed source neurons and F = (N - 1) - A forbidden ones.
               (This is how the p = 0.5 reference values were obtained.)
  * empirical: #noise / #edges on the generated instances, mean and std over SEEDS.
With VERIFY = True, the planted assignment is also evaluated edge by edge, to check that it
violates exactly the noise edges.

Usage: set the CONFIGURATION block, then run
    python -m netochi.compute_noisy_upper_bound
It prints a dict that can be pasted into REFERENCE_ROWS in
result_processing/make_mapping_table.py and writes a CSV to OUTPUT_CSV.
"""
import csv
from pathlib import Path

import numpy as np

from netochi.input_generator.mosaic_hardware_config import MosaicHardwareConfig
from netochi.input_generator.noisy_mosaic_network_factory import NoisyMosaicNetworkConfig

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

HW_CONFIGS = [
    MosaicHardwareConfig(neurons_per_core=16, router_levels=3),   # 128 neurons
    MosaicHardwareConfig(neurons_per_core=32, router_levels=3),   # 256 neurons
    MosaicHardwareConfig(neurons_per_core=64, router_levels=3),   # 512 neurons
    MosaicHardwareConfig(neurons_per_core=64, router_levels=4),   # 1024 neurons
    MosaicHardwareConfig(neurons_per_core=128, router_levels=4),  # 2048 neurons
]
PROBABILITIES = [0.5, 1.0]
EPSILON = 0.1                  # same as in run_experiments.py
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
VERIFY = False                 # also evaluate the planted assignment edge by edge (slower)
DECIMALS = 3                   # rounding of the printed dict
OUTPUT_CSV = Path(__file__).resolve().parents[1] / "results" / "noisy_upper_bound" / "noisy_upper_bound.csv"


# ---------------------------------------------------------------------------

def allowed_sources_per_neuron(hw: MosaicHardwareConfig) -> int:
    """Number of source neurons a target neuron can receive from under its slice assignment
    (own core without itself, plus one slice in every other core)."""
    n = hw.neurons_per_core
    allowed = n - 1
    for core in range(1, hw.total_cores):
        lo, hi = hw.get_slice_bounds(hw.core_distance(0, core), 0)
        allowed += hi - lo
    return allowed


def analytic_bound(hw: MosaicHardwareConfig, p: float, eps: float) -> float:
    a = allowed_sources_per_neuron(hw)
    f = (hw.total_neurons - 1) - a
    return eps * f / (p * a + eps * f)


def planted_violations(inp) -> int:
    """Edges violated by the planted assignment stored in the input."""
    hw, asg, g = inp.hw_config, inp.assignment, inp.graph
    c, x, s = asg.neuron_core_pre_assignment, asg.neuron_idx_pre_assignment, asg.neuron_slice_assignment
    bad = 0
    for src, tgt in g.get_edges():
        d = hw.core_distance(int(c[tgt]), int(c[src]))
        if d > 0:
            lo, hi = hw.get_slice_bounds(d, int(s[tgt][d]))
            if not lo <= x[src] < hi:
                bad += 1
    return bad


def empirical_bounds(hw: MosaicHardwareConfig, p: float, eps: float):
    fractions = []
    for seed in SEEDS:
        factory = NoisyMosaicNetworkConfig(hw_config=hw, probability=p, seed=seed, epsilon=eps).create()
        inp = factory.generate()
        edges = inp.graph.num_edges()
        noise = factory.num_noise_edges
        if VERIFY:
            violated = planted_violations(inp)
            if violated != noise:
                print(f"  ! {inp.id} seed {seed}: planted assignment violates {violated} edges, "
                      f"but {noise} noise edges were sampled")
        fractions.append(noise / edges)
    return float(np.mean(fractions)), float(np.std(fractions, ddof=1)) if len(fractions) > 1 else 0.0


def main():
    rows = []
    result = {}
    for p in PROBABILITIES:
        result[p] = {}
        for hw in HW_CONFIGS:
            n = hw.total_neurons
            ana = analytic_bound(hw, p, EPSILON)
            mean, std = empirical_bounds(hw, p, EPSILON)
            result[p][n] = mean
            rows.append(dict(p=p, epsilon=EPSILON, neurons=n, router_levels=hw.router_levels,
                             neurons_per_core=hw.neurons_per_core, analytic=ana,
                             empirical_mean=mean, empirical_std=std, seeds=len(SEEDS)))
            print(f"p={p:g}  n={n:5d}  analytic={ana:.4f}  empirical={mean:.4f} ± {std:.4f}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUTPUT_CSV}")

    print("\n# empirical means, for REFERENCE_ROWS in make_mapping_table.py")
    print("{" + ", ".join(
        f"{p:g}: {{" + ", ".join(f"{n}: {v:.{DECIMALS}f}" for n, v in by_n.items()) + "}"
        for p, by_n in result.items()) + "}")


if __name__ == "__main__":
    main()
