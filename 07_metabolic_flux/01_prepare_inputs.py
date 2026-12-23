"""Builds the scFEA input matrices (genes x samples, CPM) for every flux read-out of the study.

Four inputs are written, each restricted to the genes of the human M168 module set after the
CPM is taken over the full library of the sample:
  * human Visium pseudobulks per section x dominant compartment, poly-A sections only (the
    probe-based FFPE panels lack LDHA, LDHB and part of the glycolysis set);
  * host (mouse) and residual-tumour (human) pseudobulks of the xenograft sections per
    compartment x distance bin, from the cell2location split, with at least 20 spots per bin;
  * host and tumour reads of every xenograft spot, host >= 500 UMI and tumour reads >= 300 UMI;
  * every spot of the human cortical slices with at least 500 UMI.
Mouse symbols are upper-cased, so the human module definitions apply to the host reads.

Inputs:  scfea/data/module_gene_m168.csv, results/mouse_model/distance_spots.csv,
         results/mouse_model/c2l_expected_expression/<sample>/, visium_mouse/<sample>/outs,
         electrogenomics/<slice>/adata.h5ad, visium_assay_strata,
         results/visium_human/pseudobulk_counts.parquet and pseudobulk_meta.csv
Outputs: results/metabolic_flux/scfea_input/*.csv,
         results/metabolic_flux/mouse_spot_lactate_genes.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

OUT = "metabolic_flux"

SAMPLES = {"Control": "Sample_A1_635", "Resection (5 d)": "Sample_B1_636"}
SLICES = ["S24_01_CT_48", "S24_02_CT_80", "S24_06_CT_01", "S24_06_CT_02", "S24_06_CT_03",
          "S24_06_CT_04"]
COMPARTMENTS = {"Astrocytes": ["Astrocytes"], "Neurons": ["Neurons_Exc", "Neurons_Inh"],
                "Oligodendrocytes": ["Oligodendrocytes"], "OPCs": ["OPCs"],
                "Myeloid": ["Myeloid"], "Vascular": ["Vascular_associated"],
                "Lymphocytes": ["Lymphocytes"]}

MODULE_GENE_FILE = "module_gene_m168.csv"
COARSE_BINS = ["mask", "0-250", "250-1000", ">1000"]
MIN_COMPARTMENT_LIBRARY = 300   # counts a compartment must carry in a spot
MIN_BIN_SPOTS = 20              # spots a pseudobulk bin must contain
MIN_HOST_UMI = 500              # host library of a spot
MIN_TUMOUR_UMI = 300            # residual human reads of a spot
MIN_SLICE_UMI = 500             # library of a slice spot
LACTATE_GENES = ["LDHA", "LDHB"]


def scfea_input_path(name):
    """Path of one scFEA input matrix."""
    return results_path(OUT, "scfea_input", name)


def module_genes():
    """Gene symbols of the human M168 module set."""
    table = pd.read_csv(data_path("scfea", "data", MODULE_GENE_FILE), index_col=0, header=None)
    return {str(g) for g in table.values.ravel() if isinstance(g, str) and g != "nan"}


def to_cpm(matrix, library, genes, keys):
    """CPM over the given library as a genes x samples frame, duplicated symbols summed."""
    dense = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    cpm = dense / np.maximum(library, 1)[:, None] * 1e6
    frame = pd.DataFrame(cpm.T, index=genes, columns=keys)
    return frame.groupby(level=0).sum()


def coarse_bin(distance_um, in_mask):
    """Distance bins of the scFEA pseudobulks."""
    return np.where(in_mask, "mask",
                    np.where(distance_um <= 250, "0-250",
                             np.where(distance_um <= 1000, "250-1000", ">1000")))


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


def gene_sum(matrix, symbols, gene):
    """Counts of one gene, summed over duplicated symbols."""
    columns = np.where(symbols == gene)[0]
    if len(columns) == 0:
        return np.zeros(matrix.shape[0])
    return np.asarray(matrix[:, columns].sum(1)).ravel()


genes_m168 = module_genes()
spots = pd.read_csv(results_path("mouse_model", "distance_spots.csv", make=False))
print(f"{len(genes_m168)} module genes; {len(spots)} xenograft spots with host reads",
      flush=True)

# ---- human Visium pseudobulks per section x dominant compartment (poly-A sections) ----------
pseudobulk = pd.read_parquet(
    results_path("visium_human", "pseudobulk_counts.parquet", make=False))
pseudobulk_meta = pd.read_csv(
    results_path("visium_human", "pseudobulk_meta.csv", make=False)).set_index("key")
pseudobulk_meta = pseudobulk_meta.loc[pseudobulk.index]
assay = pd.read_csv(data_path("visium_assay_strata"))
poly_a = set(assay[assay.assay.str.startswith("poly-A")].Sample_ID)
keep = pseudobulk_meta.Sample_ID.isin(poly_a).values
module_columns = [g for g in pseudobulk.columns if g in genes_m168]
human_pseudobulk = to_cpm(pseudobulk.loc[keep, module_columns].values,
                          pseudobulk.loc[keep].sum(1).values, module_columns,
                          list(pseudobulk.index[keep]))
human_pseudobulk.to_csv(scfea_input_path("visium_compartments_cpm.csv"))
pseudobulk_meta[keep].to_csv(scfea_input_path("visium_compartments_meta.csv"))
print(f"human pseudobulks: {human_pseudobulk.shape[1]} poly-A section x compartment profiles",
      flush=True)

# ---- xenograft pseudobulks per compartment x distance bin -----------------------------------
host_bins, tumour_bins, bin_meta = {}, {}, []
spot_lactate = []
host_spots, tumour_spots = {}, {}
for condition, sample in SAMPLES.items():
    section_spots = spots[spots.condition == condition].set_index("barcode")
    folder = results_path("mouse_model", "c2l_expected_expression", sample, make=False)
    model_barcodes = pd.read_csv(folder / "obs_names.csv", header=None)[0].values
    model_genes = pd.read_csv(folder / "var_names.csv", header=None)[0].values
    aligned = section_spots.reindex(model_barcodes)
    model_bin = coarse_bin(aligned.dist_um.fillna(1e9).values,
                           aligned.in_mask.fillna(False).astype(bool).values)
    for compartment, parts in COMPARTMENTS.items():
        pooled = None
        for part in parts:
            matrix = sp.csr_matrix(sp.load_npz(folder / f"{part}.npz"))
            pooled = matrix if pooled is None else pooled + matrix
        library = np.asarray(pooled.sum(1)).ravel()
        for name in COARSE_BINS:
            selected = (model_bin == name) & (library >= MIN_COMPARTMENT_LIBRARY)
            if selected.sum() < MIN_BIN_SPOTS:
                continue
            key = f"{condition}|{compartment}|{name}"
            profile = np.asarray(pooled[selected].sum(0)).ravel()
            host_bins[key] = pd.Series(profile / profile.sum() * 1e6, index=model_genes)
            bin_meta.append(dict(key=key, condition=condition, compartment=compartment,
                                 bin=name, n_spots=int(selected.sum())))

    # residual human (tumour) reads of the same spots, and the per-spot matrices
    counts, barcodes, features = read_section(sample)
    human_genes = features[0].str.startswith("ENSG").values
    mouse_genes = features[0].str.startswith("ENSMUSG").values
    position = {barcode: i for i, barcode in enumerate(barcodes)}
    kept = [b for b in section_spots.index if b in position]
    rows = np.array([position[b] for b in kept])
    section_spots = section_spots.loc[kept]
    host = counts[rows][:, mouse_genes]
    tumour = counts[rows][:, human_genes]
    host_symbols = np.array([s.upper() for s in features[1].values[mouse_genes]])
    tumour_symbols = features[1].values[human_genes]
    host_umis = np.asarray(host.sum(1)).ravel()
    tumour_umis = np.asarray(tumour.sum(1)).ravel()

    section_bin = coarse_bin(section_spots.dist_um.values,
                             section_spots.in_mask.values.astype(bool))
    for name in COARSE_BINS:
        selected = (section_bin == name) & (tumour_umis >= MIN_TUMOUR_UMI)
        if selected.sum() < MIN_BIN_SPOTS:
            continue
        key = f"{condition}|HumanTumour|{name}"
        profile = np.asarray(tumour[selected].sum(0)).ravel()
        tumour_bins[key] = (pd.Series(profile / profile.sum() * 1e6, index=tumour_symbols)
                            .groupby(level=0).sum())
        bin_meta.append(dict(key=key, condition=condition, compartment="HumanTumour",
                             bin=name, n_spots=int(selected.sum())))

    host_kept = host_umis >= MIN_HOST_UMI
    tumour_kept = tumour_umis >= MIN_TUMOUR_UMI
    host_module = np.where(np.isin(host_symbols, list(genes_m168)))[0]
    tumour_module = np.where(np.isin(tumour_symbols, list(genes_m168)))[0]
    host_spots[condition] = to_cpm(
        host[host_kept][:, host_module], host_umis[host_kept], host_symbols[host_module],
        [f"{condition}|{b}" for b in np.array(kept)[host_kept]])
    tumour_spots[condition] = to_cpm(
        tumour[tumour_kept][:, tumour_module], tumour_umis[tumour_kept],
        tumour_symbols[tumour_module],
        [f"{condition}|{b}" for b in np.array(kept)[tumour_kept]])

    spot_lactate.append(pd.DataFrame(dict(
        condition=condition, barcode=kept, x=section_spots.x.values, y=section_spots.y.values,
        dist_um=section_spots.dist_um.values, in_mask=section_spots.in_mask.values,
        band=section_bin, host_umis=host_umis, tumour_umis=tumour_umis,
        host_LDHA=np.log1p(gene_sum(host, host_symbols, "LDHA")
                           / np.maximum(host_umis, 1) * 1e4),
        host_LDHB=np.log1p(gene_sum(host, host_symbols, "LDHB")
                           / np.maximum(host_umis, 1) * 1e4),
        tumour_LDHA=gene_sum(tumour, tumour_symbols, "LDHA"),
        tumour_LDHB=gene_sum(tumour, tumour_symbols, "LDHB"))))
    print(f"{condition}: {int(host_kept.sum())} host spots, {int(tumour_kept.sum())} "
          f"tumour-read spots", flush=True)

host_bin_matrix = pd.DataFrame(host_bins).fillna(0)
host_bin_matrix.loc[host_bin_matrix.index.isin(genes_m168)].to_csv(
    scfea_input_path("mouse_compartment_bins_cpm.csv"))
tumour_bin_matrix = pd.DataFrame(tumour_bins).fillna(0)
tumour_bin_matrix.loc[tumour_bin_matrix.index.isin(genes_m168)].to_csv(
    scfea_input_path("mouse_humanreads_bins_cpm.csv"))
pd.DataFrame(bin_meta).to_csv(scfea_input_path("mouse_bins_meta.csv"), index=False)
pd.concat(host_spots.values(), axis=1).fillna(0).to_csv(scfea_input_path("mouse_spots_cpm.csv"))
pd.concat(tumour_spots.values(), axis=1).fillna(0).to_csv(
    scfea_input_path("human_spots_cpm.csv"))
pd.concat(spot_lactate, ignore_index=True).to_csv(
    results_path(OUT, "mouse_spot_lactate_genes.csv"), index=False)

# ---- human cortical slices, one column per spot ---------------------------------------------
slice_matrices = []
for name in SLICES:
    adata = ad.read_h5ad(data_path("electrogenomics", name, "adata.h5ad"))
    library = (np.asarray(adata.X.sum(1)).ravel() if sp.issparse(adata.X)
               else np.asarray(adata.X).sum(1))
    kept = library >= MIN_SLICE_UMI
    present = [g for g in adata.var_names if g in genes_m168]
    columns = [adata.var_names.get_loc(g) for g in present]
    subset = adata.X[kept][:, columns]
    dense = subset.toarray() if sp.issparse(subset) else np.asarray(subset)
    cpm = dense / np.maximum(library[kept], 1)[:, None] * 1e6
    slice_matrices.append(pd.DataFrame(
        cpm.T, index=present, columns=[f"{name}|{b}" for b in adata.obs_names[kept]]))
    print(f"{name}: {int(kept.sum())} spots, {len(present)} module genes", flush=True)
slices = pd.concat(slice_matrices, axis=1).fillna(0)
slices.to_csv(scfea_input_path("eg_spots_cpm.csv"))
print(f"scFEA input matrices written ({slices.shape[1]} slice spots, "
      f"{len(bin_meta)} xenograft pseudobulks)")
