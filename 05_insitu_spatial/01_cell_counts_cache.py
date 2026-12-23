"""Cache the in situ count matrix, per-cell metadata and the section annotation table.

Inputs:  xenium_integrated (scVI-integrated AnnData of the nine hBrain-338 sections, with the
         raw counts layer, Leiden clustering and spatial coordinates), xenium_runs
         (<sample>_adata.h5ad holding the supervised per-cell labels), clinical
Outputs: results/insitu/counts.npz, results/insitu/genes.txt,
         results/insitu/cells_metadata.parquet, results/insitu/sections.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

PLATFORM = "Xenium 338"


def load_sections():
    """Section annotation of the whole study; the in situ scripts read it from here."""
    sections = pd.read_csv(data_path("clinical"))
    sections.to_csv(results_path("insitu", "sections.csv"), index=False)
    return sections


def main():
    sections = load_sections()
    xen = sections[sections.platform == PLATFORM].copy()
    # condition label used by every paired contrast of the 338 cohort
    xen["condition"] = np.where(xen.timepoint == "recurrence",
                                "early re-resection", "initial resection")
    xen["days"] = xen.days_after_surgery.astype(int)

    with h5py.File(data_path("xenium_integrated"), "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        counts = read_elem(handle["layers"]["counts"]).tocsr()
        xy = read_elem(handle["obsm"]["spatial"])
    genes = np.array(var.index)
    print(f"integrated object: {counts.shape[0]} cells x {counts.shape[1]} genes")

    # the cached matrix keeps the row order of the metadata table; every later script
    # asserts that the two have the same length before using the matrix
    sp.save_npz(results_path("insitu", "counts.npz"), counts)
    with open(results_path("insitu", "genes.txt"), "w") as fh:
        fh.write("\n".join(genes))

    cells = pd.DataFrame({
        "sample_id": obs["samples"].astype(str).values,
        "cell_id": obs["cell_id"].astype(str).values,
        "x": xy[:, 0],
        "y": xy[:, 1],
        "leiden": obs["leiden"].astype(str).values,
        "total_counts": np.asarray(counts.sum(1)).ravel(),
        "cell_area": obs["cell_area"].values,
    })

    # supervised per-cell labels of the individual runs; cells absent from a run file were
    # removed by the per-sample quality filter and stay unlabelled
    labels = []
    for sample in xen.sample_id:
        with h5py.File(data_path("xenium_runs", f"{sample}_adata.h5ad"), "r") as handle:
            run = read_elem(handle["obs"])
        labels.append(pd.DataFrame({
            "sample_id": sample,
            "cell_id": run["cell_id"].astype(str).values,
            "anno_lev_1": run["anno_lev_1"].astype(str).values,
            "anno_lev_2": run["anno_lev_2"].astype(str).values,
        }))
    labels = pd.concat(labels)
    cells = cells.merge(labels, on=["sample_id", "cell_id"], how="left")
    cells["filtered_in"] = cells["anno_lev_1"].notna()

    meta = xen[["sample_id", "patient", "condition", "days", "mgmt"]]
    cells = cells.merge(meta, on="sample_id", how="left")
    cells.to_parquet(results_path("insitu", "cells_metadata.parquet"), index=False)

    print(cells.groupby("sample_id").agg(n_cells=("cell_id", "size"),
                                         n_labelled=("filtered_in", "sum"),
                                         median_counts=("total_counts", "median")).to_string())
    print(f"cached {len(cells)} cells, {len(genes)} genes, {len(xen)} sections")


if __name__ == "__main__":
    main()
