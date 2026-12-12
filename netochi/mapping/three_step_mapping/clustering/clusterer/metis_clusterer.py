"""
Hierarchical METIS clusterer, following Mysore et al. (2022),
"Hierarchical Network Connectivity and Partitioning for Reconfigurable Large-Scale
Neuromorphic Systems", Front. Neurosci. 15:797654.

Two stages:
  1. Flat partitioning: split the neurons into C balanced groups (C = number of cores),
     minimizing the edge cut with k-way METIS.
  2. Hierarchical placement: build the core-to-core communication matrix A, symmetrize
     it (B = A + A^T) and place the groups into the routing tree top-down: at every
     router level, split the groups into `nodes_per_router` balanced parts with weighted
     partitioning, drop the connections between the parts, and recurse into each part.

Two definitions of the communication matrix are available (`communication`):
  - "messages": A_ij = number of neurons in group i with at least one connection into
    group j, i.e. one multicast message per neuron and destination core (HiAER traffic).
    On dense graphs almost every neuron reaches almost every core, so A saturates
    (A_ij ~ n for most pairs) and stage 2 has little information to work with.
  - "edges": A_ij = number of connections from group i to group j. Does not saturate.

The leaves are numbered in depth-first order, so that groups sharing a router get
neighbouring hardware core ids (same convention as KaMinParHierarchicalClusterer).

Backends: "metis" (pymetis) or "kaminpar" (KaMinPar Python bindings). Both are followed
by an exact rebalancing step, because the hardware needs exactly n neurons per core and
exactly C/R groups per subtree, which METIS/KaMinPar only guarantee up to the imbalance.
"""
import collections
import os
import tempfile
import warnings
from typing import Dict, List, Literal, Tuple

import numpy as np
import numpy.typing as npt
import graph_tool.all as gt

from netochi.input_generator.interfaces import MosaicMappingInput
from netochi.mapping.three_step_mapping.interfaces import ClustererFixedHw, ClusterAndHwOutput

Backend = Literal["metis", "kaminpar"]
Communication = Literal["messages", "edges"]
WeightedEdges = Dict[Tuple[int, int], int]  # undirected: key (u, v) with u < v -> weight


class PartitioningError(RuntimeError):
    """Raised when the partitioner fails, so that a failure is not mistaken for a bad result."""


# =====================================================================================
# Generic weighted, balanced k-way partitioning
# =====================================================================================
def _adjacency_lists(num_vertices: int, edges: WeightedEdges) -> List[Dict[int, int]]:
    """Symmetric adjacency lists (both directions, same weight), as METIS requires."""
    adj: List[Dict[int, int]] = [dict() for _ in range(num_vertices)]
    for (u, v), w in edges.items():
        if u == v or w <= 0:
            continue
        adj[u][v] = adj[u].get(v, 0) + w
        adj[v][u] = adj[v].get(u, 0) + w
    return adj


def _partition_metis(adj: List[Dict[int, int]], k: int, imbalance: float, seed: int) -> List[int]:
    import pymetis

    xadj, adjncy, eweights = [0], [], []
    for nbrs in adj:
        for v, w in nbrs.items():
            adjncy.append(v)
            eweights.append(int(w))
        xadj.append(len(adjncy))

    # ufactor is the allowed imbalance in thousandths (ufactor=1 -> 1.001)
    options = pymetis.Options(ufactor=max(1, int(round(imbalance * 1000))), seed=seed)
    # recursive=False: pymetis would otherwise silently use recursive bisection for
    # k <= 8, while Mysore et al. use k-way partitioning.
    _, membership = pymetis.part_graph(k, xadj=xadj, adjncy=adjncy, eweights=eweights,
                                       options=options, recursive=False)
    return list(membership)


def _seed_kaminpar(kaminpar, instance, seed: int) -> None:
    """Set the KaMinPar seed. The name of the call differs between binding versions."""
    for owner in (instance, type(instance), kaminpar):
        for name in ("reseed", "set_seed", "seed"):
            fn = getattr(owner, name, None)
            if callable(fn):
                fn(seed)
                return
    warnings.warn("Could not set the KaMinPar seed with this version of the Python "
                  "bindings; all runs use KaMinPar's default seed.")


def _partition_kaminpar(adj: List[Dict[int, int]], k: int, imbalance: float, seed: int) -> List[int]:
    import kaminpar

    num_vertices = len(adj)
    num_edges = sum(len(n) for n in adj) // 2
    with tempfile.NamedTemporaryFile(mode="w", suffix=".metis", delete=False) as tmp:
        tmp.write(f"{num_vertices} {num_edges} 001\n")  # 001: edge weights present
        for nbrs in adj:
            tmp.write(" ".join(f"{v + 1} {w}" for v, w in nbrs.items()) + "\n")  # 1-based ids
        tmp_path = tmp.name
    try:
        ctx = kaminpar.default_context()
        instance = kaminpar.KaMinPar(num_threads=1, ctx=ctx)
        _seed_kaminpar(kaminpar, instance, seed)
        kp_graph = kaminpar.load_graph(tmp_path, kaminpar.GraphFileFormat.METIS, compress=False)
        return [int(b) for b in instance.compute_partition(kp_graph, k=k, eps=imbalance)]
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _rebalance(membership: List[int], adj: List[Dict[int, int]], k: int) -> List[int]:
    """
    Enforce exactly equal part sizes (num_vertices must be divisible by k).
    Greedily moves the vertex with the best cut gain from an over-full part to an
    under-full part until all parts have the target size.
    """
    n = len(membership)
    if n % k != 0:
        raise ValueError(f"Cannot split {n} vertices into {k} equal parts.")
    target = n // k
    part = [b if 0 <= b < k else 0 for b in membership]
    sizes = collections.Counter(part)

    while any(sizes[b] > target for b in range(k)):
        over = {b for b in range(k) if sizes[b] > target}
        under = [b for b in range(k) if sizes[b] < target]
        best = None  # (gain, vertex, destination)
        for v in range(n):
            if part[v] not in over:
                continue
            w_own = sum(w for u, w in adj[v].items() if part[u] == part[v])
            for q in under:
                gain = sum(w for u, w in adj[v].items() if part[u] == q) - w_own
                if best is None or gain > best[0]:
                    best = (gain, v, q)
        _, v, q = best
        sizes[part[v]] -= 1
        sizes[q] += 1
        part[v] = q
    return part


def balanced_partition(num_vertices: int, edges: WeightedEdges, k: int,
                       imbalance: float, backend: Backend, seed: int = 0) -> List[int]:
    """Weighted k-way partition with exactly num_vertices / k vertices per part."""
    if k == 1:
        return [0] * num_vertices
    if num_vertices == k:  # one vertex per part: every assignment has the same cut
        return list(range(num_vertices))
    adj = _adjacency_lists(num_vertices, edges)
    if sum(len(n) for n in adj) == 0:  # no edges: any balanced split is optimal
        return [i * k // num_vertices for i in range(num_vertices)]

    if backend == "metis":
        partition_fn = _partition_metis
    elif backend == "kaminpar":
        partition_fn = _partition_kaminpar
    else:
        raise ValueError(f"Unknown backend {backend!r}")
    try:
        membership = partition_fn(adj, k, imbalance, seed)
    except ImportError:
        raise
    except Exception as e:
        # Do not fall back silently: a naive split would look like a bad clustering.
        raise PartitioningError(f"{backend} failed to partition {num_vertices} vertices "
                                f"into {k} parts: {e}") from e
    return _rebalance(membership, adj, k)


# =====================================================================================
# The two stages of Mysore et al.
# =====================================================================================
def neuron_graph_edges(directed_edges: List[Tuple[int, int]]) -> WeightedEdges:
    """Undirected neuron graph; a pair connected in both directions (or by multi-edges) gets a higher weight."""
    edges: WeightedEdges = collections.Counter()
    for s, t in directed_edges:
        if s != t:
            edges[(min(s, t), max(s, t))] += 1
    return dict(edges)


def core_communication_matrix(directed_edges: List[Tuple[int, int]], group: npt.NDArray[np.int_],
                              num_groups: int, communication: Communication = "messages"
                              ) -> npt.NDArray[np.int_]:
    """
    Directed core-to-core communication matrix (diagonal is zero).
      "messages": A[i, j] = number of neurons in group i with at least one connection into
                  group j, i.e. one multicast message per neuron and destination core.
      "edges":    A[i, j] = number of connections from group i to group j.
    """
    A = np.zeros((num_groups, num_groups), dtype=np.int64)
    if communication == "messages":
        pairs = {(s, int(group[t])) for s, t in directed_edges if group[s] != group[t]}
        for s, j in pairs:
            A[group[s], j] += 1
    elif communication == "edges":
        for s, t in directed_edges:
            if group[s] != group[t]:
                A[group[s], group[t]] += 1
    else:
        raise ValueError(f"Unknown communication matrix {communication!r}")
    return A


def place_groups_hierarchically(B: npt.NDArray[np.int_], nodes_per_router: int, router_levels: int,
                                imbalance: float, backend: Backend, seed: int = 0) -> List[int]:
    """
    Recursively split the groups top-down along the routing tree with weighted partitioning on B,
    keeping only connections inside the current subtree. Returns the groups in DFS leaf order,
    i.e. position p in the returned list is hardware core p.
    """
    def recurse(groups: List[int], level: int) -> List[int]:
        if level == 0 or len(groups) <= 1:
            return groups
        local = {g: i for i, g in enumerate(groups)}
        edges = {(local[a], local[b]): int(B[a, b])
                 for a in groups for b in groups if local[a] < local[b] and B[a, b] > 0}
        parts = balanced_partition(len(groups), edges, nodes_per_router, imbalance, backend, seed)
        ordered: List[int] = []
        for p in range(nodes_per_router):
            ordered += recurse([g for g in groups if parts[local[g]] == p], level - 1)
        return ordered

    return recurse(list(range(B.shape[0])), router_levels)


def hierarchical_metis_assignment(num_nodes: int, directed_edges: List[Tuple[int, int]], num_cores: int,
                                  nodes_per_router: int, router_levels: int, imbalance: float,
                                  backend: Backend, seed: int = 0,
                                  communication: Communication = "messages") -> npt.NDArray[np.int_]:
    """Full method: returns the hardware core id of every neuron."""
    if nodes_per_router ** router_levels != num_cores:
        raise ValueError("Expected total_cores == nodes_per_router ** router_levels.")

    # Stage 1: flat k-way partitioning of the neurons into C groups (edge cut)
    group = np.array(balanced_partition(num_nodes, neuron_graph_edges(directed_edges), num_cores,
                                        imbalance, backend, seed), dtype=np.int_)

    # Stage 2: place the groups into the routing hierarchy with weighted partitioning
    A = core_communication_matrix(directed_edges, group, num_cores, communication)
    B = A + A.T
    order = place_groups_hierarchically(B, nodes_per_router, router_levels, imbalance, backend, seed)
    group_to_core = np.empty(num_cores, dtype=np.int_)
    group_to_core[order] = np.arange(num_cores)
    return group_to_core[group]


# =====================================================================================
# Clusterer for the three-step mapper
# =====================================================================================
class HierarchicalMetisClusterer(ClustererFixedHw):
    """
    Flat k-way METIS partitioning into C cores, followed by top-down weighted METIS
    placement of the cores into the routing tree (Mysore et al., 2022).
    """

    def __init__(self, imbalance: float = 0.001, backend: Backend = "metis", seed: int = 0,
                 communication: Communication = "messages") -> None:
        """
        Args:
            imbalance:     Allowed load imbalance passed to the partitioner (e.g. 0.03 = 3%).
                           Part sizes are made exact afterwards by a rebalancing step.
            backend:       "metis" (needs `pymetis`) or "kaminpar" (KaMinPar Python bindings).
            seed:          Random seed for the partitioner. Set it to the experiment seed,
                           so that the spread over seeds includes the partitioner.
            communication: Core-to-core matrix for stage 2: "messages" (multicast messages,
                           as in Mysore et al.) or "edges" (number of connections).
        """
        if backend not in ("metis", "kaminpar"):
            raise ValueError(f"Unknown backend {backend!r}")
        if communication not in ("messages", "edges"):
            raise ValueError(f"Unknown communication matrix {communication!r}")
        self.imbalance = imbalance
        self.backend: Backend = backend
        self.seed = seed
        self.communication: Communication = communication

    def cluster(self, input_data: MosaicMappingInput) -> ClusterAndHwOutput:
        graph: gt.Graph = input_data.graph
        hw = input_data.hw_config
        directed_edges = [(int(s), int(t)) for s, t in graph.get_edges()]

        cluster_assignment = hierarchical_metis_assignment(
            num_nodes=graph.num_vertices(),
            directed_edges=directed_edges,
            num_cores=hw.total_cores,
            nodes_per_router=hw.nodes_per_router,
            router_levels=hw.router_levels,
            imbalance=self.imbalance,
            backend=self.backend,
            seed=self.seed,
            communication=self.communication,
        )
        return ClusterAndHwOutput(
            cluster_assignment=cluster_assignment,
            num_clusters=hw.total_cores,
            hw=hw,
        )

    def get_name(self) -> str:
        # e.g. "MysoreMETIS", "MysoreMETISEdges", "MysoreKaMinPar"
        name = "MysoreMETIS" if self.backend == "metis" else "MysoreKaMinPar"
        return name + ("Edges" if self.communication == "edges" else "")