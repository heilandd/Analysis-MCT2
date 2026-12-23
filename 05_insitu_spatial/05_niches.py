"""Cellular neighbourhoods ("niches") of the 338-gene sections and their paired change.

Every labelled cell is described by the composition of its 30 nearest labelled neighbours
within 100 um over 14 classes; MiniBatchKMeans with k = 10 is fitted on the square-root
fractions of a subsample of at most 40,000 cells per section and all cells with at least ten
neighbours are assigned to the nearest centroid. The vascular class holds the cells of a
vessel object of script 03 together with the cells carrying the endothelial label.

Inputs:  results/insitu/cells_annotated.parquet, results/insitu/dist_xenium338_cells.parquet,
         results/insitu/sections.csv
Outputs: results/insitu/niches_cells.parquet, results/insitu/niche_centroids.csv,
         results/insitu/niche_section_fractions.csv, results/insitu/niche_paired.csv,
         results/insitu/niche_within_composition.csv, results/insitu/stats_niches.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

K, N_NEIGHBOURS, RADIUS_UM, SEED = 10, 30, 100.0, 0
MIN_NEIGHBOURS = 10
SUBSAMPLE_PER_SECTION = 40000
CLASSES = ["AC-like", "MES-like", "OPC-like", "NPC/RG-like", "Astrocyte", "Oligodendrocyte",
           "OPC", "Neuron", "TAM-MG", "TAM-BDM", "Monocyte", "Lymphoid", "Vascular",
           "Mural/mesenchymal"]
CLASS_MAP = {"AC-like": "AC-like", "MES-like": "MES-like", "OPC-like": "OPC-like",
             "NPC-like": "NPC/RG-like", "RG": "NPC/RG-like", "Astrocyte": "Astrocyte",
             "Oligodendrocyte": "Oligodendrocyte", "OPC": "OPC", "TAM-MG": "TAM-MG",
             "TAM-BDM": "TAM-BDM", "Mono": "Monocyte", "DC": "Monocyte",
             "Neutrophil": "Monocyte", "Mast": "Monocyte", "CD4/CD8": "Lymphoid",
             "NK": "Lymphoid", "B cell": "Lymphoid", "Plasma B": "Lymphoid",
             "Endothelial": "Vascular", "Mural cell": "Mural/mesenchymal"}


def load_cells():
    """Labelled cells with their niche class and their distance to the nearest vessel."""
    cells = pd.read_parquet(results_path("insitu", "cells_annotated.parquet"),
                            columns=["sample_id", "cell_id", "x", "y", "anno_lev_2",
                                     "filtered_in", "neuron_final", "total_counts"])
    distances = pd.read_parquet(results_path("insitu", "dist_xenium338_cells.parquet"),
                                columns=["sample_id", "cell_id", "dist_um", "in_vessel",
                                         "perivascular"])
    cells = cells.merge(distances, on=["sample_id", "cell_id"], how="left")
    cells["cls"] = cells.anno_lev_2.astype(str).map(CLASS_MAP)
    cells.loc[cells.neuron_final.astype(bool), "cls"] = "Neuron"
    cells.loc[cells.in_vessel.fillna(False).astype(bool), "cls"] = "Vascular"
    cells = cells[cells.filtered_in.astype(bool) & cells.cls.notna()].reset_index(drop=True)
    cells["ci"] = cells.cls.map({k: i for i, k in enumerate(CLASSES)}).astype(int)
    return cells


def neighbour_fractions(cells):
    """Class fractions among the 30 nearest labelled neighbours within 100 um."""
    fractions = np.zeros((len(cells), len(CLASSES)), dtype=np.float32)
    n_neighbours = np.zeros(len(cells), dtype=np.int16)
    for sample, index in cells.groupby("sample_id").indices.items():
        xy = cells.loc[index, ["x", "y"]].values
        labels = cells.loc[index, "ci"].values
        tree = cKDTree(xy)
        dist, neighbours = tree.query(xy, k=N_NEIGHBOURS + 1,
                                      distance_upper_bound=RADIUS_UM)
        dist, neighbours = dist[:, 1:], neighbours[:, 1:]
        found = np.isfinite(dist)
        neighbour_labels = np.where(found, labels[np.where(found, neighbours, 0)], -1)
        counts = np.stack([(neighbour_labels == j).sum(1) for j in range(len(CLASSES))],
                          1).astype(np.float32)
        n = found.sum(1)
        n_neighbours[index] = n
        fractions[index] = counts / np.maximum(n, 1)[:, None]
        print(f"{sample}: {len(index)} cells, median {np.median(n):.0f} neighbours")
    cells["n_nb"] = n_neighbours
    return fractions


def niche_name(row):
    """Name a centroid after its dominant classes; vessel-rich centroids are stromal."""
    top = row.sort_values(ascending=False)
    if row["Mural/mesenchymal"] + row["Vascular"] >= 0.4:
        return "Stromal-perivascular"
    first, second = top.index[0], top.index[1]
    return f"{first}" if top.iloc[1] < 0.10 else f"{first} / {second}"


def cluster_niches(cells, fractions):
    """Fit the niche clustering on a per-section subsample and assign every cell."""
    usable = cells.n_nb.values >= MIN_NEIGHBOURS
    rng = np.random.default_rng(SEED)
    subsample = np.concatenate([
        rng.choice(index[usable[index]],
                   min(SUBSAMPLE_PER_SECTION, usable[index].sum()), replace=False)
        for _, index in cells.groupby("sample_id").indices.items()])
    model = MiniBatchKMeans(n_clusters=K, random_state=SEED, batch_size=8192,
                            n_init=5).fit(np.sqrt(fractions[subsample]))
    assignment = model.predict(np.sqrt(fractions))
    assignment[~usable] = -1
    centroids = pd.DataFrame(model.cluster_centers_ ** 2, columns=CLASSES)
    centroids = centroids.div(centroids.sum(1), axis=0)
    centroids["name"] = [niche_name(row) for _, row in centroids.iterrows()]
    seen = {}
    for i, name in enumerate(centroids.name):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            centroids.loc[i, "name"] = f"{name} ({seen[name]})"
    centroids.index.name = "niche"
    return assignment, centroids, len(subsample)


def main():
    sections = pd.read_csv(results_path("insitu", "sections.csv"))
    sections = sections[sections.platform == "Xenium 338"].set_index("sample_id")
    days = sections.days_after_surgery.astype(int).to_dict()
    patients = sections.patient.to_dict()

    cells = load_cells()
    fractions = neighbour_fractions(cells)
    assignment, centroids, n_subsample = cluster_niches(cells, fractions)
    centroids.to_csv(results_path("insitu", "niche_centroids.csv"))
    cells["niche"] = assignment
    cells["niche_name"] = pd.Series(assignment).map(
        dict(zip(centroids.index, centroids.name))).fillna("unassigned").values
    cells[["sample_id", "cell_id", "cls", "n_nb", "niche", "niche_name", "dist_um",
           "perivascular"]].to_parquet(results_path("insitu", "niches_cells.parquet"),
                                       index=False)

    assigned = cells[cells.niche >= 0]
    counts = assigned.groupby(["sample_id", "niche_name"]).size().unstack(fill_value=0)
    fraction = counts.div(counts.sum(1), axis=0)
    fraction.insert(0, "days", fraction.index.map(days))
    fraction.insert(0, "patient", fraction.index.map(patients))
    fraction.to_csv(results_path("insitu", "niche_section_fractions.csv"))

    rows = []
    for patient, frame in fraction.groupby("patient"):
        if len(frame) < 2:
            continue
        initial = frame[frame.days == 0].iloc[0]
        recurrence = frame[frame.days > 0].iloc[0]
        for name in centroids.name:
            rows.append(dict(patient=patient, days=recurrence.days, niche=name,
                             initial=initial[name], recurrence=recurrence[name],
                             delta=recurrence[name] - initial[name],
                             log2fc=np.log2((recurrence[name] + 0.005)
                                            / (initial[name] + 0.005))))
    paired = pd.DataFrame(rows)
    paired.to_csv(results_path("insitu", "niche_paired.csv"), index=False)

    within = assigned.groupby(["sample_id", "niche_name", "cls"]).size().unstack(fill_value=0)
    within = within.div(within.sum(1), axis=0).reset_index()
    within["days"] = within["sample_id"].map(days)
    within["patient"] = within["sample_id"].map(patients)
    within.to_csv(results_path("insitu", "niche_within_composition.csv"), index=False)

    lines = ["# Niches, 338-gene sections\n",
             f"k = {K}, {N_NEIGHBOURS} nearest labelled neighbours within {RADIUS_UM:.0f} um; "
             f"subsample {n_subsample} cells; classes: {', '.join(CLASSES)}\n",
             "\n## Centroids (fraction of neighbours)\n", centroids.round(3).to_string(),
             "\n\n## Section fractions\n", fraction.round(3).to_string(),
             "\n\n## Paired change (re-resection minus initial)\n"]
    for name, frame in paired.groupby("niche"):
        early = frame[frame.days <= 30]
        lines.append(
            f"- {name}: all {len(frame)} pairs {int((frame.delta > 0).sum())} up, "
            f"median delta {frame.delta.median():+.3f}; early (<= 30 d) "
            f"{int((early.delta > 0).sum())}/{len(early)} up, "
            f"median {early.delta.median():+.3f}")
    text = "\n".join(lines)
    results_path("insitu", "stats_niches.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
