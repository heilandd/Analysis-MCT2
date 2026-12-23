"""Separates human and mouse transcripts of the xenograft (PDOX) Visium sections per spot.

Genes are assigned to a species by the Ensembl identifier prefix of the mixed reference
(ENSG human, ENSMUSG mouse). Each in-tissue spot gets its human and mouse UMI totals, the
human ratio, and a high-confidence species call: human above 0.75, mouse below 0.25,
intermediate spots excluded from the species-resolved analyses.

Inputs:  visium_mouse/<sample>/outs (raw_feature_bc_matrix, spatial/tissue_positions.csv)
Outputs: results/mouse_model/species_spots.csv, results/mouse_model/species_summary.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

OUT = "mouse_model"

# one control section (tumour, no surgery) and one section 5 d after resection
SAMPLES = {"Control": "Sample_A1_635", "Resection (5 d)": "Sample_B1_636"}

HUMAN_PREFIX, MOUSE_PREFIX = "ENSG", "ENSMUSG"
HUMAN_RATIO_HIGH, HUMAN_RATIO_LOW = 0.75, 0.25
EPS = 1e-9  # keeps the ratio defined for spots without any read

# reference tags that a mixed-species Space Ranger index prepends to gene symbols
REFERENCE_PREFIXES = ("GRCh38_", "GRCh38-", "hg38_", "hg38-", "GRCh38premrna_",
                      "mm10_", "mm10-", "GRCm39_")


def strip_reference_prefix(symbol):
    """Return the plain gene symbol without the reference tag of the mixed index."""
    for prefix in REFERENCE_PREFIXES:
        if symbol.startswith(prefix):
            return symbol[len(prefix):]
    return symbol


def read_section(sample):
    """In-tissue spots of one Space Ranger run: counts (spots x genes), barcodes, features, xy."""
    run = data_path("visium_mouse", sample, "outs")
    matrix = run / "raw_feature_bc_matrix"
    features = pd.read_csv(matrix / "features.tsv.gz", sep="\t", header=None)
    barcodes = pd.read_csv(matrix / "barcodes.tsv.gz", header=None)[0].values
    counts = sp.csr_matrix(scipy.io.mmread(matrix / "matrix.mtx.gz").T.tocsr())
    positions = pd.read_csv(run / "spatial" / "tissue_positions.csv").set_index("barcode")
    keep = np.isin(barcodes, positions.index[positions.in_tissue == 1])
    return counts[keep], barcodes[keep], features, positions.loc[barcodes[keep]]


def species_masks(features):
    """Boolean gene masks for the two species of the mixed reference."""
    ids = features[0]
    return ids.str.startswith(HUMAN_PREFIX).values, ids.str.startswith(MOUSE_PREFIX).values


rows = []
for condition, sample in SAMPLES.items():
    counts, barcodes, features, positions = read_section(sample)
    human_genes, mouse_genes = species_masks(features)
    symbols = features[1].map(strip_reference_prefix).values
    human_umis = np.asarray(counts[:, human_genes].sum(1)).ravel()
    mouse_umis = np.asarray(counts[:, mouse_genes].sum(1)).ravel()
    human_ratio = human_umis / (human_umis + mouse_umis + EPS)
    call = np.where(human_ratio > HUMAN_RATIO_HIGH, "human",
                    np.where(human_ratio < HUMAN_RATIO_LOW, "mouse", "intermediate"))
    rows.append(pd.DataFrame(dict(
        condition=condition, sample=sample, barcode=barcodes,
        x=positions.pxl_col_in_fullres.values, y=positions.pxl_row_in_fullres.values,
        human_umis=human_umis, mouse_umis=mouse_umis, total_umis=human_umis + mouse_umis,
        human_ratio=human_ratio, species=call)))
    print(f"{condition}: {len(barcodes)} in-tissue spots; "
          f"{int(human_genes.sum())} human and {int(mouse_genes.sum())} mouse genes; "
          f"example symbols {list(symbols[human_genes][:3])}", flush=True)

spots = pd.concat(rows, ignore_index=True)
spots.to_csv(results_path(OUT, "species_spots.csv"), index=False)

summary = spots.groupby(["condition", "species"]).agg(
    n_spots=("barcode", "size"),
    median_human_ratio=("human_ratio", "median"),
    median_human_umis=("human_umis", "median"),
    median_mouse_umis=("mouse_umis", "median")).round(3)
summary.to_csv(results_path(OUT, "species_summary.csv"))
print(summary.to_string())
print(f"spots classified: {(spots.species != 'intermediate').sum()} of {len(spots)} "
      f"(human > {HUMAN_RATIO_HIGH}, mouse < {HUMAN_RATIO_LOW})")
