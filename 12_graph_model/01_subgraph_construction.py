"""Builds the spatial spot graph of every Visium section and extracts the non-overlapping k-hop
subgraphs ("ecosystems") that the graph model is trained on.

Inputs:
    visium_cohort   merged cohort AnnData with the scVI latent (obsm/X_scVI), the spot
        coordinates (obsm/spatial), the section label (obs/batch_ID) and the section-level
        labels obs/status and obs/timepoint (progression-free interval in days)
Outputs:
    results/graph_model/subgraph_metadata.csv  one row per subgraph, with section, patient,
        time group, node and edge count and the section-level labels
    results/graph_model/subgraph_nodes.csv.gz  subgraph membership, local index -> spot row
    results/graph_model/subgraph_edges.csv.gz  undirected edges with the spot distance
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

HOP = 3
MIN_NODES = 20
MAX_OVERLAP = 2
MIN_SPOTS_PER_SECTION = 50
# the spot graph keeps Delaunay edges up to 1.6 x the median nearest-neighbour distance
DISTANCE_FACTOR = 1.6
# sample identifiers are "<patient><suffix>"; the suffix names the resection
SAMPLE_SUFFIX = r"_(T|TC|R1|R2|R|ER|ER_LE|ER_ST)$"
EARLY_DAYS_MAX = 100


def read_cohort(path):
    """Latent space, coordinates, section labels and the section-level time and status."""
    with h5py.File(path) as f:
        latent = f["obsm"]["X_scVI"][:].astype(np.float32)
        coords = f["obsm"]["spatial"][:].astype(np.float64)
        batch = f["obs"]["batch_ID"]
        section = batch["categories"][:].astype(str)[batch["codes"][:]]
        status = f["obs"]["status"][:].astype(int)
        days = f["obs"]["timepoint"][:].astype(float)
    return latent, coords, section, status, days


def section_graph(coords):
    """Delaunay adjacency of the spots, pruned to short edges."""
    edges = set()
    for a, b, c in Delaunay(coords).simplices:
        for u, v in ((a, b), (b, c), (a, c)):
            edges.add((min(u, v), max(u, v)))
    nearest = np.median(cKDTree(coords).query(coords, k=2)[0][:, 1])
    threshold = DISTANCE_FACTOR * nearest
    graph = nx.Graph()
    for u, v in edges:
        distance = np.linalg.norm(coords[u] - coords[v])
        if distance <= threshold:
            graph.add_edge(u, v, distance=distance)
    return graph


def khop_subgraphs(graph):
    """Node sets of the k-hop neighbourhoods that are large enough and barely overlap."""
    used = set()
    subgraphs = []
    for node in graph.nodes:
        hop = nx.single_source_shortest_path_length(graph, node, cutoff=HOP)
        if len(hop) < MIN_NODES:
            continue
        if len(set(hop) & used) <= MAX_OVERLAP:
            subgraphs.append(list(hop))
            used.update(hop)
    return subgraphs


def time_group(days):
    """Initial resection, early re-resection or late recurrence."""
    return np.where(days == 0, "initial",
                    np.where(days <= EARLY_DAYS_MAX, "early (7-10 d)", "late (>100 d)"))


def main():
    latent, coords, section, status, days = read_cohort(data_path("visium_cohort"))
    meta, nodes, edges = [], [], []
    for name in np.unique(section):
        spots = np.where(section == name)[0]
        if len(spots) < MIN_SPOTS_PER_SECTION:
            continue
        graph = section_graph(coords[spots])
        subgraphs = khop_subgraphs(graph)
        for k, members in enumerate(subgraphs):
            local = {n: i for i, n in enumerate(members)}
            sub = graph.subgraph(members)
            name_k = f"{name}_{k}"
            for n, i in local.items():
                nodes.append({"subgraph": name_k, "local_index": i, "spot_index": int(spots[n])})
            for u, v in sub.edges:
                edges.append({"subgraph": name_k, "source": local[u], "target": local[v],
                              "distance": float(sub[u][v]["distance"])})
            meta.append({"subgraph": name_k, "Sample_ID": name, "n_nodes": len(members),
                         "n_edges": sub.number_of_edges(), "days": float(days[spots[0]]),
                         "status": int(status[spots[0]])})
        print(f"{name}: {len(spots)} spots, {len(subgraphs)} subgraphs", flush=True)

    meta = pd.DataFrame(meta)
    meta["patient"] = meta.Sample_ID.str.replace(SAMPLE_SUFFIX, "", regex=True)
    meta["group"] = time_group(meta.days)
    meta.to_csv(results_path("graph_model", "subgraph_metadata.csv"), index=False)
    pd.DataFrame(nodes).to_csv(
        results_path("graph_model", "subgraph_nodes.csv.gz"), index=False
    )
    pd.DataFrame(edges).to_csv(
        results_path("graph_model", "subgraph_edges.csv.gz"), index=False
    )

    print(f"\n{len(meta)} subgraphs from {meta.Sample_ID.nunique()} sections, "
          f"{meta.patient.nunique()} patients; {latent.shape[1]} latent dimensions")
    print(meta.groupby("group").agg(sections=("Sample_ID", "nunique"),
                                    subgraphs=("subgraph", "size")).to_string())


if __name__ == "__main__":
    main()
