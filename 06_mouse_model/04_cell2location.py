"""Species-resolved cell2location of the xenograft Visium sections and its expected expression.

The human reads of each section are mapped against the malignant reference classes and the
mouse reads, with upper-cased symbols, against the non-malignant classes of the same
single-cell signature. Both models use N_cells_per_location 8, detection_alpha 20 and 3,000
epochs on the CPU, with genes detected in at least 1% of spots. Besides the q05 cell
abundances, the host model's expected expression per class is exported: cell2location splits
the observed counts of a spot across its classes in proportion to their expected contribution
(w_sf x signature x m_g), which script 05 turns into compartment-specific scores.

Inputs:  visium_mouse/<sample>/outs, visium_reference/signatures.csv
Outputs: results/mouse_model/c2l_abundance_<sample>_<fraction>.csv, c2l_spots.csv,
         c2l_expected_expression/<sample>/ (per-class npz, counts.npz, obs/var/factor names)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import re
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from cell2location.models import Cell2location

OUT = "mouse_model"

SAMPLES = {"Control": "Sample_A1_635", "Resection (5 d)": "Sample_B1_636"}

# malignant classes of the reference; the remaining classes are the non-malignant ones
MALIGNANT = ["AC-gliosis-like", "AC-progenitor-like", "Gliosis-like", "Hypoxic",
             "NPC-neuronal-like", "OPC-NPC-like", "OPC-like", "OPC-neuronal-like",
             "Proliferative"]

N_CELLS_PER_LOCATION = 8
DETECTION_ALPHA = 20
MAX_EPOCHS = 3000
POSTERIOR_SAMPLES = 500
MIN_DETECTION = 0.01     # a gene must be detected in 1% of the spots
MIN_HUMAN_UMI = 50       # spots entering the malignant (human-read) model
MIN_MOUSE_UMI = 500      # spots entering the non-malignant (host-read) model

REFERENCE_PREFIXES = ("GRCh38_", "GRCh38-", "hg38_", "hg38-", "GRCh38premrna_",
                      "mm10_", "mm10-", "GRCm39_")

signature = pd.read_csv(data_path("visium_reference", "signatures.csv"), index_col=0)
NON_MALIGNANT = [c for c in signature.columns if c not in MALIGNANT]


def strip_reference_prefix(symbol):
    """Return the plain gene symbol without the reference tag of the mixed index."""
    for prefix in REFERENCE_PREFIXES:
        if symbol.startswith(prefix):
            return symbol[len(prefix):]
    return symbol


def read_section(sample):
    """In-tissue spots of one Space Ranger run: counts (spots x genes), barcodes, features."""
    run = data_path("visium_mouse", sample, "outs")
    matrix = run / "raw_feature_bc_matrix"
    features = pd.read_csv(matrix / "features.tsv.gz", sep="\t", header=None)
    barcodes = pd.read_csv(matrix / "barcodes.tsv.gz", header=None)[0].values
    counts = sp.csr_matrix(scipy.io.mmread(matrix / "matrix.mtx.gz").T.tocsr())
    positions = pd.read_csv(run / "spatial" / "tissue_positions.csv").set_index("barcode")
    keep = np.isin(barcodes, positions.index[positions.in_tissue == 1])
    return counts[keep], barcodes[keep], features


def build_anndata(counts, barcodes, symbols, gene_mask, spot_mask, upper=False):
    """AnnData of one species fraction, duplicated symbols dropped."""
    names = [s.upper() for s in symbols[gene_mask]] if upper else list(symbols[gene_mask])
    adata = ad.AnnData(counts[spot_mask][:, gene_mask].astype(np.float32),
                       obs=pd.DataFrame(index=barcodes[spot_mask]),
                       var=pd.DataFrame(index=names))
    return adata[:, ~adata.var_names.duplicated()].copy()


def fit_cell2location(adata, classes, label):
    """Train cell2location on the genes shared with the signature; returns the fitted model."""
    detected = np.asarray((adata.X > 0).mean(0)).ravel() >= MIN_DETECTION
    shared = [g for g, keep in zip(adata.var_names, detected) if keep and g in signature.index]
    adata = adata[:, shared].copy()
    adata.var_names_make_unique()
    print(f"  {label}: {adata.n_obs} spots x {adata.n_vars} shared genes, "
          f"{len(classes)} classes", flush=True)
    Cell2location.setup_anndata(adata)
    model = Cell2location(adata, cell_state_df=signature.loc[shared, classes],
                          N_cells_per_location=N_CELLS_PER_LOCATION,
                          detection_alpha=DETECTION_ALPHA)
    started = time.time()
    model.train(max_epochs=MAX_EPOCHS, accelerator="cpu", batch_size=None, train_size=1)
    adata = model.export_posterior(
        adata, sample_kwargs={"num_samples": POSTERIOR_SAMPLES, "batch_size": adata.n_obs})
    print(f"  {label}: trained in {(time.time() - started) / 60:.1f} min", flush=True)
    return model, adata


def q05_abundance(adata, classes):
    """Posterior 5% quantile of the cell abundance per spot and class."""
    return pd.DataFrame(np.asarray(adata.obsm["q05_cell_abundance_w_sf"]),
                        index=adata.obs_names, columns=classes)


merged = []
for condition, sample in SAMPLES.items():
    counts, barcodes, features = read_section(sample)
    human_genes = features[0].str.startswith("ENSG").values
    mouse_genes = features[0].str.startswith("ENSMUSG").values
    symbols = features[1].map(strip_reference_prefix).values
    human_umis = np.asarray(counts[:, human_genes].sum(1)).ravel()
    mouse_umis = np.asarray(counts[:, mouse_genes].sum(1)).ravel()
    print(f"{condition} ({sample}): {len(barcodes)} in-tissue spots; "
          f"{int(human_genes.sum())} human and {int(mouse_genes.sum())} mouse genes", flush=True)

    # human reads against the malignant classes
    tumour = build_anndata(counts, barcodes, symbols, human_genes, human_umis >= MIN_HUMAN_UMI)
    _, tumour = fit_cell2location(tumour, MALIGNANT, f"{condition} human -> malignant")
    tumour_abundance = q05_abundance(tumour, MALIGNANT)
    tumour_abundance.to_csv(
        results_path(OUT, f"c2l_abundance_{sample}_human_malignant.csv"))

    # host reads against the non-malignant classes, symbols upper-cased to match the signature
    host = build_anndata(counts, barcodes, symbols, mouse_genes, mouse_umis >= MIN_MOUSE_UMI,
                         upper=True)
    host_model, host = fit_cell2location(host, NON_MALIGNANT,
                                         f"{condition} mouse -> non-malignant")
    host_abundance = q05_abundance(host, NON_MALIGNANT)
    host_abundance.to_csv(
        results_path(OUT, f"c2l_abundance_{sample}_mouse_nonmalignant.csv"))

    # expected host expression per class: the spot counts split across the classes
    expected = host_model.module.model.compute_expected_per_cell_type(
        host_model.samples["post_sample_q05"], host_model.adata_manager)
    folder = results_path(OUT, "c2l_expected_expression", sample)
    folder.mkdir(parents=True, exist_ok=True)
    for position, factor in enumerate(host_model.factor_names_):
        clean = re.sub("[^A-Za-z0-9]+", "_", factor).strip("_")
        sp.save_npz(folder / f"{clean}.npz", sp.csr_matrix(expected["mu"][position]))
    sp.save_npz(folder / "counts.npz", sp.csr_matrix(host.X))
    pd.Series(host.obs_names).to_csv(folder / "obs_names.csv", index=False, header=False)
    pd.Series(host.var_names).to_csv(folder / "var_names.csv", index=False, header=False)
    pd.Series(list(host_model.factor_names_)).to_csv(folder / "factor_names.csv", index=False,
                                                     header=False)
    print(f"{condition}: expected expression of {len(host_model.factor_names_)} classes written",
          flush=True)

    abundance = pd.DataFrame({"condition": condition, "sample": sample, "barcode": barcodes,
                              "human_umis": human_umis, "mouse_umis": mouse_umis})
    abundance = abundance.set_index("barcode").join(
        tumour_abundance.add_prefix("human_")).join(host_abundance.add_prefix("mouse_"))
    merged.append(abundance.reset_index())

spots = pd.concat(merged, ignore_index=True)
spots.to_csv(results_path(OUT, "c2l_spots.csv"), index=False)
print(f"{len(spots)} spots with {len(MALIGNANT)} malignant and {len(NON_MALIGNANT)} "
      f"non-malignant classes written to c2l_spots.csv")
