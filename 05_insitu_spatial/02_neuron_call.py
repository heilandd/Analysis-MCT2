"""Call neurons per cell on the 338-gene panel and assign every cell to a spatial zone.

A cell is a neuron when it carries >= 5 counts over >= 3 of the neuron-specific genes, its
tumour-marker counts stay below max(3, half the neuron counts), it has >= 30 transcripts in
total, and at least one further such cell lies within 100 um (spatial support); the strict
call (>= 8 counts over >= 4 genes) needs no spatial support. The Leiden-cluster marker
profile is reported as well, but the final call does not depend on it. Zones come from the
composition of the labelled cells within 100 um: tumour core (>= 50 % tumour), infiltrative
edge (10-50 %), tumour-free (< 10 %), each requiring >= 10 labelled neighbours.

Inputs:  results/insitu/counts.npz, results/insitu/genes.txt, results/insitu/cells_metadata.parquet
Outputs: results/insitu/cells_annotated.parquet, results/insitu/cluster_marker_scores.csv,
         results/insitu/composition_level1.csv, results/insitu/neurons_by_zone.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from common.gene_sets import INSITU_NEURON_MARKERS, INSITU_TUMOUR_MARKERS

# neuron panel of the marker call: the specific markers plus six further neuronal genes that
# are informative for the cluster profile but not for the specificity of the per-cell call
NEURON_PANEL = INSITU_NEURON_MARKERS + ["NRN1", "NPTXR", "GABRB3", "MAP2", "STMN2", "GAP43"]
TUMOUR_PANEL_CLUSTER = INSITU_TUMOUR_MARKERS + ["CDKN2A", "GFPT2"]
OTHER_LINEAGES = {
    "Astro": ["AQP4", "GJA1", "ALDH1L1", "NDRG2", "SOX9"],
    "Oligo": ["MBP", "MOG", "MAG", "MOBP", "CLDN11", "ERMN"],
    "Myeloid": ["AIF1", "CD68", "CD163", "P2RY12", "CX3CR1", "CD14"],
    "Endo": ["PECAM1", "CAV1", "KLF2"],
    "Lymph": ["CD3D", "CD2", "PTPRC", "CD8A"],
    "Mural": ["DCN", "COL1A2", "CNN3"],
}
# cortical-neuron markers used for the per-cell refinement inside the neuron clusters
CORTICAL = ["RBFOX3", "RORB", "RELN", "TAC1", "C1QL3", "NPTXR", "GABRB3", "CNTN5", "KIRREL3",
            "GRM8", "ZNF804B", "CA10"]
REPORT_GENES = ["RBFOX3", "RORB", "RELN", "VGF", "NRN1", "NPTXR", "EGFR", "SOX2", "PTPRZ1"]
# (minimum neuron-marker counts, minimum neuron-marker genes) of the three candidate calls
CANDIDATES = {"loose": (3, 2), "mid": (5, 3), "strict": (8, 4)}
SUPPORT_RADIUS_UM = 100.0
ZONE_RADIUS_UM = 100.0
MIN_NEIGHBOURS = 10


def cluster_profile(norm, genes, gene_index, cluster):
    """Mean log-normalised expression of the marker panels per Leiden cluster, z-scored."""
    panel = NEURON_PANEL + TUMOUR_PANEL_CLUSTER + sum(OTHER_LINEAGES.values(), [])
    idx = [gene_index[g] for g in panel if g in gene_index]
    frame = pd.DataFrame(norm[:, idx].toarray(), columns=[genes[i] for i in idx])
    frame["cluster"] = cluster
    profile = frame.groupby("cluster").mean()
    z = (profile - profile.mean()) / profile.std()
    score = pd.DataFrame({
        "neuron": z[[g for g in NEURON_PANEL if g in z]].mean(1),
        "tumour": z[[g for g in TUMOUR_PANEL_CLUSTER if g in z]].mean(1),
        **{k: z[[g for g in v if g in z]].mean(1) for k, v in OTHER_LINEAGES.items()},
        "n": pd.Series(cluster).value_counts(),
    })
    for gene in ["RBFOX3", "RORB", "EGFR", "SOX2"]:
        score[gene] = profile[gene]
    return profile, score.sort_values("neuron", ascending=False)


def neuron_cluster_call(counts, gene_index, cluster, score):
    """Cells of a neuron-scoring cluster that also carry neuronal transcripts themselves."""
    neuron_clusters = score[(score.neuron > 1.0) & (score.tumour < 0)
                            & (score[list(OTHER_LINEAGES)].max(1) < 0.8)].index.tolist()
    cortical = [g for g in CORTICAL if g in gene_index]
    marker_counts = counts[:, [gene_index[g] for g in cortical]].toarray()
    rbfox3 = counts[:, gene_index["RBFOX3"]].toarray().ravel()
    in_cluster = np.isin(cluster, neuron_clusters)
    call = in_cluster & ((rbfox3 >= 1) | ((marker_counts > 0).sum(1) >= 2))
    tumour = counts[:, [gene_index[g] for g in ["EGFR", "SOX2", "PTPRZ1"]]].toarray().sum(1)
    call &= ~(tumour >= 6)  # drop cells with a substantial tumour-marker load
    n_in_clusters = int(score.loc[neuron_clusters, "n"].sum())
    print(f"neuron clusters: {neuron_clusters} ({n_in_clusters} cells, "
          f"{int(call.sum())} after refinement)")
    return call, rbfox3


def marker_counts(cells, counts, gene_index):
    """Per-cell neuron- and tumour-marker load and the three candidate calls."""
    strict = counts[:, [gene_index[g] for g in INSITU_NEURON_MARKERS]].toarray()
    extended = counts[:, [gene_index[g] for g in NEURON_PANEL]].toarray()
    tumour = counts[:, [gene_index[g] for g in INSITU_TUMOUR_MARKERS]].toarray()
    cells["neu_strict_counts"] = strict.sum(1)
    cells["neu_strict_genes"] = (strict > 0).sum(1)
    cells["neu_all_counts"] = extended.sum(1)
    cells["tum_counts"] = tumour.sum(1)
    cells["tum_genes"] = (tumour > 0).sum(1)
    for gene in REPORT_GENES:
        cells[gene] = counts[:, gene_index[gene]].toarray().ravel()
    for name, (min_counts, min_genes) in CANDIDATES.items():
        cells[f"cand_{name}"] = (
            (cells.neu_strict_counts >= min_counts)
            & (cells.neu_strict_genes >= min_genes)
            & (cells.tum_counts <= np.maximum(3, 0.5 * cells.neu_strict_counts))
            & (cells.total_counts >= 30)
        )
    return cells


def spatial_support(cells):
    """Keep mid candidates with at least one further candidate within 100 um."""
    cells["neuron_final"] = False
    for _, section in cells.groupby("sample_id"):
        candidate = section.cand_mid.values
        xy = section[["x", "y"]].values
        if candidate.sum() == 0:
            continue
        tree = cKDTree(xy[candidate])
        neighbours = np.array([len(tree.query_ball_point(p, SUPPORT_RADIUS_UM)) - 1
                               for p in xy[candidate]])
        keep = (neighbours >= 1) | section.cand_strict.values[candidate]
        cells.loc[section.index[candidate][keep], "neuron_final"] = True
    return cells


def assign_zones(cells):
    """Zone per cell from the labelled composition within 100 um."""
    cells["zone"] = "unzoned"
    cells["f_tumour100"] = np.nan
    cells["f_neuron100"] = np.nan
    cells["n100"] = 0
    for _, section in cells.groupby("sample_id"):
        label = section.cls.values
        xy = section[["x", "y"]].values
        labelled = label != "Unassigned"
        tree = cKDTree(xy[labelled])
        labels = label[labelled]
        neighbours = tree.query_ball_point(xy, ZONE_RADIUS_UM)
        is_tumour = labels == "Tumor"
        is_neuron = labels == "Neuron"
        n = np.array([len(v) for v in neighbours])
        f_tumour = np.array([is_tumour[v].mean() if len(v) else np.nan for v in neighbours])
        f_neuron = np.array([is_neuron[v].mean() if len(v) else np.nan for v in neighbours])
        cells.loc[section.index, "n100"] = n
        cells.loc[section.index, "f_tumour100"] = f_tumour
        cells.loc[section.index, "f_neuron100"] = f_neuron
        zone = np.full(len(section), "unzoned", dtype=object)
        enough = n >= MIN_NEIGHBOURS
        zone[enough & (f_tumour >= 0.5)] = "tumour core"
        zone[enough & (f_tumour < 0.5) & (f_tumour >= 0.1)] = "infiltrative edge"
        zone[enough & (f_tumour < 0.1)] = "tumour-free"
        cells.loc[section.index, "zone"] = zone
    return cells


def main():
    cells = pd.read_parquet(results_path("insitu", "cells_metadata.parquet"))
    counts = sp.load_npz(results_path("insitu", "counts.npz")).tocsr()
    genes = np.array(results_path("insitu", "genes.txt").read_text().split("\n"))
    assert counts.shape[0] == len(cells), (counts.shape, len(cells))
    gene_index = {g: i for i, g in enumerate(genes)}

    # log-normalised expression: counts per 100 transcripts, log1p
    total = np.asarray(counts.sum(1)).ravel()
    norm = (sp.diags(100.0 / np.maximum(total, 1)) @ counts).log1p().tocsr()

    _, score = cluster_profile(norm, genes, gene_index, cells.leiden.values)
    score.to_csv(results_path("insitu", "cluster_marker_scores.csv"))
    cells["neuron_cluster_call"], cells["rbfox3"] = neuron_cluster_call(
        counts, gene_index, cells.leiden.values, score)

    cells = marker_counts(cells, counts, gene_index)
    print(cells.groupby("sample_id")[[f"cand_{k}" for k in CANDIDATES]].sum().to_string())
    cells = spatial_support(cells)

    # final classes: the marker call overrides the supervised label, supervised neuron labels
    # are not trusted and fall back to Unassigned
    cells["cls"] = cells["anno_lev_1"].fillna("Unassigned")
    cells.loc[cells.cls == "Neuron", "cls"] = "Unassigned"
    cells.loc[cells.neuron_final, "cls"] = "Neuron"
    cells["cls2"] = cells["anno_lev_2"].fillna("Unassigned")
    cells.loc[cells.cls2 == "Neuron", "cls2"] = "Unassigned"
    cells.loc[cells.neuron_final, "cls2"] = "Neuron"

    cells = assign_zones(cells)
    composition = pd.crosstab(cells["sample_id"], cells["cls"])
    by_zone = pd.crosstab(cells.loc[cells.neuron_final, "sample_id"],
                          cells.loc[cells.neuron_final, "zone"])
    composition.to_csv(results_path("insitu", "composition_level1.csv"))
    by_zone.to_csv(results_path("insitu", "neurons_by_zone.csv"))
    cells.to_parquet(results_path("insitu", "cells_annotated.parquet"), index=False)

    neurons = cells[cells.neuron_final]
    print(composition.to_string())
    print("\nneurons by zone:")
    print(by_zone.to_string())
    print(f"\n{len(neurons)} neurons: median {neurons.total_counts.median():.0f} transcripts, "
          f"{neurons.cell_area.median():.0f} um2, RBFOX3+ {(neurons.RBFOX3 > 0).mean():.2f}, "
          f"median tumour-marker counts {neurons.tum_counts.median():.1f}")


if __name__ == "__main__":
    main()
