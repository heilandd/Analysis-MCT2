"""Score every QC-passing spot of the human Visium cohort for the programmes of the study.

Inputs:  visium_cohort (merged cohort h5ad, raw counts in X, pixel coordinates in obsm),
         visium_spaceranger (<section>/filtered_feature_bc_matrix.h5),
         msigdb (MSigDB_Hallmark_2020.gmt)
Outputs: results/visium_human/spot_scores.parquet, gene_sets_used.tsv,
         spaceranger_ieg_counts.parquet, assay_strata.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
import scanpy as sc

from common.gene_sets import LDH, PROGRAMMES, TRANSPORTERS

OUT = "visium_human"
QC_MIN_COUNTS, QC_MIN_GENES = 500, 250
CTRL_SIZE, N_BINS, SEED = 50, 25, 0
NEURON_RICH_QUANTILE = 2 / 3
POLYA_MIN_GENES = 30000  # references larger than this are the poly-A whole transcriptome

# FOS, EGR1, JUN and ATF3 were removed from the merged cohort matrix upstream, so the
# immediate-early genes are read back from the Space Ranger matrices of every section.
IEG_GENES = sorted(set(PROGRAMMES["activity"]) | {"ATF3", "JUN"})


def read_gmt(path):
    """Gene-set name -> gene list from a GMT file."""
    sets = {}
    with open(path) as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            sets[fields[0]] = [g for g in fields[2:] if g]
    return sets


def read_spaceranger(sections):
    """Per-spot IEG counts and the reference size of every section's Space Ranger matrix."""
    counts, strata = [], []
    for sid in sections:
        h5 = data_path("visium_spaceranger", sid, "filtered_feature_bc_matrix.h5")
        if not h5.exists():
            print(f"  {sid}: no Space Ranger matrix")
            continue
        a = sc.read_10x_h5(h5)
        a.var_names_make_unique()
        present = [g for g in IEG_GENES if g in a.var_names]
        frame = pd.DataFrame(np.asarray(a[:, present].X.todense()), columns=present,
                             index=a.obs_names)
        frame.insert(0, "total_counts", np.asarray(a.X.sum(1)).ravel())
        frame.insert(0, "barcode", a.obs_names)
        frame.insert(0, "Sample_ID", sid)
        counts.append(frame.reset_index(drop=True))
        strata.append(dict(Sample_ID=sid, n_var=a.n_vars))
        print(f"  {sid}: {a.shape[0]} spots, {a.n_vars} genes, "
              f"missing IEGs: {sorted(set(IEG_GENES) - set(present))}")
    return pd.concat(counts, ignore_index=True), pd.DataFrame(strata)


# --- cohort matrix and spot QC --------------------------------------------------
adata = sc.read_h5ad(data_path("visium_cohort"))
if "counts" in adata.layers:
    del adata.layers["counts"]  # identical to X, dropped to save memory
adata.obs["Sample_ID"] = adata.obs["batch_ID"].astype(str)
adata.obs["barcode"] = adata.obs_names.str.split("_").str[0]

adata.obs["n_counts"] = np.asarray(adata.X.sum(1)).ravel()
adata.obs["n_genes"] = np.asarray((adata.X > 0).sum(1)).ravel()
keep = (adata.obs["n_counts"] >= QC_MIN_COUNTS) & (adata.obs["n_genes"] >= QC_MIN_GENES)
print(f"spots kept after QC: {int(keep.sum())} of {adata.n_obs}")
adata = adata[keep.values].copy()

# raw transporter counts are kept for the pseudobulk CPM and the detection rate
for gene in TRANSPORTERS:
    adata.obs[f"{gene}_counts"] = np.asarray(adata[:, gene].X.todense()).ravel()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# --- programme scores on the pooled cohort ----------------------------------------
hallmark = read_gmt(data_path("msigdb", "MSigDB_Hallmark_2020.gmt"))
SETS = {
    "lactate_handling": PROGRAMMES["lactate_handling"],
    "hypoxia_glycolysis": PROGRAMMES["hypoxia_glycolysis"],
    "hallmark_hypoxia": hallmark["Hypoxia"],
    "neuronal_activity": PROGRAMMES["activity"],
    "neuron_markers": PROGRAMMES["neuron_content"],
}
used = []
for name, genes in SETS.items():
    present = [g for g in genes if g in adata.var_names]
    missing = sorted(set(genes) - set(present))
    print(f"{name}: {len(present)} genes, missing {missing}")
    sc.tl.score_genes(adata, present, score_name=name, ctrl_size=CTRL_SIZE, n_bins=N_BINS,
                      random_state=SEED)
    used.append(dict(score=name, n_genes=len(present), genes=";".join(present),
                     missing=";".join(missing)))
pd.DataFrame(used).to_csv(results_path(OUT, "gene_sets_used.tsv"), sep="\t", index=False)

for gene in TRANSPORTERS + LDH:
    adata.obs[f"{gene}_lognorm"] = np.asarray(adata[:, gene].X.todense()).ravel()

columns = (["Sample_ID", "barcode", "status", "timepoint", "n_counts", "n_genes"]
           + [f"{g}_counts" for g in TRANSPORTERS]
           + [f"{g}_lognorm" for g in TRANSPORTERS + LDH] + list(SETS))
spots = adata.obs[columns].copy()
spots["x"] = adata.obsm["spatial"][:, 0]
spots["y"] = adata.obsm["spatial"][:, 1]
spots.index.name = "obs_name"
spots = spots.reset_index()

# --- immediate-early genes from the Space Ranger matrices --------------------------
sections = sorted(adata.obs["Sample_ID"].unique())
ieg, strata = read_spaceranger(sections)
ieg.to_parquet(results_path(OUT, "spaceranger_ieg_counts.parquet"), index=False)

strata["assay"] = np.where(strata.n_var > POLYA_MIN_GENES, "poly-A (fresh-frozen)",
                           "probe-based (FFPE)")
strata["reference"] = strata.n_var.astype(str)
strata.to_csv(results_path(OUT, "assay_strata.csv"), index=False)

# the activity score of the eight IEGs is the mean log1p CP10k of the Space Ranger counts
ieg_cp10k = np.log1p(ieg.reindex(columns=IEG_GENES).div(ieg["total_counts"], axis=0) * 1e4)
activity = ieg[["Sample_ID", "barcode"]].copy()
activity["neuronal_activity8"] = ieg_cp10k[PROGRAMMES["activity"]].mean(1)
activity["FOS_lognorm"] = ieg_cp10k["FOS"]
activity["EGR1_lognorm"] = ieg_cp10k["EGR1"]
spots = spots.merge(activity, on=["Sample_ID", "barcode"], how="left")
print(f"activity score missing after merge: {int(spots.neuronal_activity8.isna().sum())}")

# --- neuron-rich mask: one cohort-wide upper tertile of the neuron-content score ----
threshold = spots["neuron_markers"].quantile(NEURON_RICH_QUANTILE)
spots["neuron_rich"] = spots["neuron_markers"] >= threshold
print(f"neuron-rich threshold: {threshold:.3f} ({int(spots.neuron_rich.sum())} spots)")

spots.to_parquet(results_path(OUT, "spot_scores.parquet"), index=False)
print(f"written {spots.shape[0]} spots x {spots.shape[1]} columns from "
      f"{spots.Sample_ID.nunique()} sections")
