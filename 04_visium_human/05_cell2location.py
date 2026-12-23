"""cell2location deconvolution of the human Visium sections and the resulting composition.

Inputs:  visium_reference (signatures.csv of the snRNA-seq reference),
         visium_processed (<section>_annotated.h5ad, posterior of an earlier run if present),
         visium_spaceranger (<section>/filtered_feature_bc_matrix.h5),
         results/visium_human/section_scores.csv, compartment_spots.parquet
Outputs: results/visium_human/cell2location/<section>_q05.csv,
         results/visium_human/c2l_section_shares.csv, c2l_group_effects.csv, c2l_concordance.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from cell2location.models import Cell2location
from scipy import stats

from common.stats import cliffs_delta

OUT = "visium_human"
N_CELLS_PER_LOCATION, DETECTION_ALPHA, MAX_EPOCHS = 8, 20, 3000
POSTERIOR_SAMPLES = 500
MIN_DETECTION = 0.01  # a gene must be detected in >= 1% of the spots of the section
MIN_CONCORDANCE_SPOTS = 50
REFERENCE_CLASSES = 28  # the class count of the model used for the quantitative comparison
INITIAL, EARLY, LATE = "initial", "early (7-10 d)", "late (>100 d)"

# the reference classes summarised into the groups reported in the manuscript
GROUPS = {
    "Neurons": ["Neurons (Exc)", "Neurons (Inh)"],
    "Vascular": ["Vascular-associated"],
    "Hypoxic tumour": ["Hypoxic"],
    "Other tumour": ["AC-progenitor-like", "NPC-neuronal-like", "OPC-like", "OPC-NPC-like",
                     "OPC-neuronal-like", "Proliferative"],
    "Myeloid": ["Myeloid", "Macrophages", "Intermediate macrophages", "Tissue Res. Macrophages",
                "Classical monocytes"],
    "Reactive astrocytes": ["AC-gliosis-like", "Gliosis-like", "Astrocytes"],
    "Oligodendrocytes": ["Oligodendrocytes"],
    "Lymphoid": ["Lymphocytes", "Tcm", "Pro-B cells"],
}
# cell2location group against the marker score of the same population (see 03)
CONCORDANCE = {"Neurons": "m_Neuron", "Vascular": "m_Vascular",
               "Hypoxic tumour": "hypoxia_glycolysis", "Reactive astrocytes": "m_Astrocyte"}


def fit_section(adata, signatures):
    """Train cell2location on one section and return its q05 abundances (spots x classes)."""
    detected = np.asarray((adata.X > 0).mean(0)).ravel() >= MIN_DETECTION
    shared = [g for g, keep in zip(adata.var_names, detected) if keep and g in signatures.index]
    adata = adata[:, shared].copy()
    adata.var_names_make_unique()
    Cell2location.setup_anndata(adata)
    model = Cell2location(adata, cell_state_df=signatures.loc[shared],
                         N_cells_per_location=N_CELLS_PER_LOCATION,
                         detection_alpha=DETECTION_ALPHA)
    model.train(max_epochs=MAX_EPOCHS, accelerator="cpu", batch_size=None, train_size=1)
    adata = model.export_posterior(
        adata, sample_kwargs={"num_samples": POSTERIOR_SAMPLES, "batch_size": adata.n_obs})
    return pd.DataFrame(np.asarray(adata.obsm["q05_cell_abundance_w_sf"]),
                        index=adata.obs_names, columns=list(signatures.columns))


def stored_posterior(path, signatures):
    """q05 abundances of an earlier run, stored in the annotated object of the section."""
    adata = ad.read_h5ad(path)
    if "q05_cell_abundance_w_sf" not in adata.obsm:
        return None
    posterior = adata.obsm["q05_cell_abundance_w_sf"]
    if isinstance(posterior, pd.DataFrame):
        classes = [c.replace("q05cell_abundance_w_sf_", "") for c in posterior.columns]
    else:  # the newer mapping stores an array whose columns follow the signature
        classes = list(signatures.columns)[:np.asarray(posterior).shape[1]]
    return pd.DataFrame(np.asarray(posterior), index=adata.obs_names, columns=classes)


def section_posterior(sid, signatures):
    """Posterior of one section: reuse the stored one, otherwise fit the model."""
    annotated = data_path("visium_processed", f"{sid}_annotated.h5ad")
    if annotated.exists():
        posterior = stored_posterior(annotated, signatures)
        if posterior is not None:
            return posterior
    matrix = data_path("visium_spaceranger", sid, "filtered_feature_bc_matrix.h5")
    if not matrix.exists():
        return None
    adata = sc.read_10x_h5(matrix)
    adata.var_names_make_unique()
    return fit_section(adata, signatures)


# --- posterior and composition per section -------------------------------------------
signatures = pd.read_csv(data_path("visium_reference", "signatures.csv"), index_col=0)
sec = pd.read_csv(results_path(OUT, "section_scores.csv"), dtype={"patient": str})
markers = pd.read_parquet(results_path(OUT, "compartment_spots.parquet"),
                          columns=["Sample_ID", "barcode"] + sorted(set(CONCORDANCE.values())))

shares, concordance = [], []
for row in sec.itertuples():
    posterior = section_posterior(row.Sample_ID, signatures)
    if posterior is None:
        print(f"  {row.Sample_ID}: no matrix and no stored posterior")
        continue
    posterior.to_csv(results_path(OUT, "cell2location", f"{row.Sample_ID}_q05.csv"))
    # per-spot proportion of each group among all classes of the model
    grouped = pd.DataFrame({g: posterior[[c for c in cols if c in posterior]].sum(1)
                            for g, cols in GROUPS.items()}, index=posterior.index)
    proportions = grouped.div(posterior.sum(1), axis=0)
    shares.append(dict(Sample_ID=row.Sample_ID, patient=row.patient, group=row.group,
                       n_spots=len(proportions), n_classes=posterior.shape[1],
                       **proportions.mean().to_dict()))

    # spot-level concordance with the marker scores of the same populations
    barcodes = [b.split("_")[0] if "_" in b else b for b in proportions.index]
    section_markers = markers[markers.Sample_ID == row.Sample_ID].set_index("barcode")
    merged = pd.DataFrame(proportions.values, index=barcodes,
                          columns=proportions.columns).join(section_markers, how="inner")
    if len(merged) > MIN_CONCORDANCE_SPOTS:
        concordance.append(dict(
            Sample_ID=row.Sample_ID, n=len(merged),
            **{f"rho_{g}": stats.spearmanr(merged[g], merged[score])[0]
               for g, score in CONCORDANCE.items()}))
    print(f"  {row.Sample_ID}: {len(proportions)} spots, {posterior.shape[1]} classes", flush=True)

all_sections = pd.DataFrame(shares)
all_sections.to_csv(results_path(OUT, "c2l_section_shares.csv"), index=False)
pd.DataFrame(concordance).to_csv(results_path(OUT, "c2l_concordance.csv"), index=False)

# --- group shares by condition -----------------------------------------------------
# only the sections mapped with the pre-annotated reference enter the quantitative comparison
compared = all_sections[all_sections.n_classes == REFERENCE_CLASSES]
rows = []
for group in GROUPS:
    initial = compared[compared.group == INITIAL][group]
    early = compared[compared.group == EARLY][group]
    late = compared[compared.group == LATE][group]
    rows.append(dict(cell_group=group, median_initial=initial.median(),
                     median_early=early.median(), median_late=late.median(),
                     n_initial=len(initial), n_early=len(early), n_late=len(late),
                     delta_early=cliffs_delta(early.values, initial.values),
                     p_early=stats.mannwhitneyu(early, initial).pvalue,
                     delta_late=cliffs_delta(late.values, initial.values),
                     p_late=stats.mannwhitneyu(late, initial).pvalue))
effects = pd.DataFrame(rows)
effects.to_csv(results_path(OUT, "c2l_group_effects.csv"), index=False)

print(f"\n{len(all_sections)} sections with a posterior, {len(compared)} with the "
      f"{REFERENCE_CLASSES}-class reference")
for row in effects.itertuples():
    print(f"- {row.cell_group}: initial {row.median_initial:.3f} (n={row.n_initial}), "
          f"early {row.median_early:.3f} (n={row.n_early}), "
          f"late {row.median_late:.3f} (n={row.n_late}); "
          f"early d={row.delta_early:+.2f} p={row.p_early:.2g}; "
          f"late d={row.delta_late:+.2f} p={row.p_late:.2g}")
