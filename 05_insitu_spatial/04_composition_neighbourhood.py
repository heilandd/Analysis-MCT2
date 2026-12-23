"""Cell-type composition per section, the paired initial-to-re-resection change, and the
neighbourhood enrichment of the 338-gene sections.

Every platform is mapped onto one coarse vocabulary (Malignant, Astrocytes, Oligodendrocytes,
OPCs, Neurons, Vascular, TAM, Lymphoid, Other) and expressed as a fraction per section; cores
of the same region type are averaged per patient before the initial-to-re-resection
comparison. Neighbourhood enrichment uses the permutation z-score of squidpy over the
level-2 labels of each section (10 nearest neighbours, 200 permutations), together with the
paired difference between the two time points and a count of how many pairs agree in sign.

Inputs:  results/insitu/cells_annotated.parquet, results/insitu/sections.csv, xenium_atlas,
         merfish, visium_processed
Outputs: results/insitu/composition_long.csv, results/insitu/composition_paired.csv,
         results/insitu/nhood_xenium338_long.csv, results/insitu/nhood_xenium338_paired_dz.csv,
         results/insitu/nhood_xenium338_consistency.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import anndata as ad
import numpy as np
import pandas as pd
import squidpy as sq

MAP_338 = {"AC-like": "Malignant", "MES-like": "Malignant", "OPC-like": "Malignant",
           "NPC-like": "Malignant", "RG": "Malignant", "Astrocyte": "Astrocytes",
           "Oligodendrocyte": "Oligodendrocytes", "OPC": "OPCs", "Neuron": "Neurons",
           "Endothelial": "Vascular", "Mural cell": "Vascular", "TAM-MG": "TAM",
           "TAM-BDM": "TAM", "Mono": "TAM", "DC": "Other", "CD4/CD8": "Lymphoid",
           "NK": "Lymphoid", "B cell": "Lymphoid", "Plasma B": "Lymphoid",
           "Neutrophil": "Other", "Mast": "Other"}
MAP_ATLAS = {"Malignant": "Malignant", "Astrocytes": "Astrocytes",
             "Oligodendrocytes": "Oligodendrocytes", "OPCs": "OPCs", "Neurons": "Neurons",
             "Vascular-associated": "Vascular", "Myeloid": "TAM", "Lymphocytes": "Lymphoid"}
MAP_VISIUM = {"AC-gliosis-like": "Malignant", "AC-progenitor-like": "Malignant",
              "Gliosis-like": "Malignant", "Hypoxic": "Malignant",
              "NPC-neuronal-like": "Malignant", "OPC-NPC-like": "Malignant",
              "OPC-like": "Malignant", "OPC-neuronal-like": "Malignant",
              "Proliferative": "Malignant", "Astrocytes": "Astrocytes",
              "Oligodendrocytes": "Oligodendrocytes", "OPCs": "OPCs",
              "Neurons (Exc)": "Neurons", "Neurons (Inh)": "Neurons",
              "Vascular-associated": "Vascular", "Macrophages": "TAM",
              "Tissue Res. Macrophages": "TAM", "Intermediate macrophages": "TAM",
              "Classical monocytes": "TAM", "Myeloid": "TAM", "Lymphocytes": "Lymphoid",
              "Tcm": "Lymphoid", "Pro-B cells": "Lymphoid", "CMP": "Other", "ELP": "Other",
              "ETP": "Other", "HSC": "Other", "Megakaryocyte precursor": "Other"}
REGION_TYPE = {"whole section": "section", "tumor": "tumour core",
               "infiltration": "infiltration", "brain": "brain", "CT": "tumour core",
               "MVP": "tumour core", "PAN": "tumour core", "HC": "tumour core",
               "NC": "tumour core", "LE": "infiltration", "PAN/MVP": "tumour core"}
# level-2 labels entering the neighbourhood enrichment of the 338-gene sections
NHOOD_LABELS = ["AC-like", "MES-like", "OPC-like", "NPC-like", "Astrocyte",
                "Oligodendrocyte", "OPC", "Neuron", "Endothelial", "Mural cell", "TAM-MG",
                "TAM-BDM", "Mono", "CD4/CD8", "Neutrophil", "DC", "RG"]
N_NEIGHBOURS, N_PERMUTATIONS, SEED = 10, 200, 0


def composition_xenium338(cells):
    """Composition of the nine hBrain-338 sections from the level-2 labels and neuron call."""
    frame = cells.copy()
    frame["cls"] = frame.anno_lev_2.astype(str).map(MAP_338)
    frame.loc[~frame.filtered_in, "cls"] = np.nan
    frame.loc[frame.neuron_final, "cls"] = "Neurons"
    frame = frame.dropna(subset=["cls"])
    rows = []
    for sample, section in frame.groupby("sample_id"):
        timepoint = ("initial" if section.condition.iloc[0].startswith("initial")
                     else "recurrence")
        for label, n in section.cls.value_counts().items():
            rows.append(dict(platform="Xenium 338", sample_id=sample,
                             patient=section.patient.iloc[0], timepoint=timepoint,
                             days=int(section.days.iloc[0]), region="whole section",
                             cls=label, n=int(n), frac=n / len(section), n_total=len(section)))
    return rows


def composition_atlas5k():
    """Composition of the Xenium 5K cores from the atlas level-2 labels."""
    atlas = pd.read_csv(data_path("xenium_atlas", "annotation_cells.csv.gz"),
                        usecols=["sample_id", "patient", "level2", "level3"])
    atlas["cls"] = atlas.level2.map(MAP_ATLAS)
    atlas = atlas.dropna(subset=["cls"])
    sheet = pd.read_csv(data_path("xenium_atlas", "sample_sheet_xenium.csv")).set_index(
        "sample_id")
    rows = []
    for sample, core in atlas.groupby("sample_id"):
        # the matched initial/recurrence TMA is the only project of the sheet that carries a
        # region annotation; its controls are excluded here and treated as normal brain below
        annotated = (sample in sheet.index and pd.notna(sheet.loc[sample, "tumour_region"])
                     and str(sheet.loc[sample, "is_control"]) != "True")
        if annotated:
            timepoint = ("initial" if sheet.loc[sample, "primary_recurrence"] == "primary"
                         else "recurrence")
            days = 0 if timepoint == "initial" else sheet.loc[sample, "recurrence_interval_d"]
            region = sheet.loc[sample, "tumour_region"]
            patient = sheet.loc[sample, "patient"]
        elif sample.startswith("Son_"):
            timepoint, days, region = "control", np.nan, "normal brain"
            patient = sample.split("_")[1]
        else:
            timepoint, days, region, patient = "unknown", np.nan, "core", sample
        for label, n in core.cls.value_counts().items():
            rows.append(dict(platform="Xenium 5K", sample_id=sample, patient=patient,
                             timepoint=timepoint, days=days, region=region, cls=label,
                             n=int(n), frac=n / len(core), n_total=len(core)))
    return rows


def composition_merfish():
    """Composition of the MERFISH 500 GBM cores from the transferred atlas labels."""
    labels = pd.read_parquet(data_path("merfish", "merfish_labels.parquet"))
    labels["cls"] = labels.level2.map(MAP_ATLAS)
    labels = labels.dropna(subset=["cls"])
    sheet = pd.read_csv(data_path("merfish", "sample_sheet_merfish.csv")).set_index(
        "sample_id")
    rows = []
    for sample, core in labels.groupby("sample_id"):
        if sample not in sheet.index or not str(
                sheet.loc[sample, "diagnosis_clean"]).startswith("GBM"):
            continue
        timepoint = ("recurrence" if sheet.loc[sample, "primary_recurrence_PR"] == "R"
                     else "initial")
        days = 0 if timepoint == "initial" else sheet.loc[sample, "PFS_d"]
        for label, n in core.cls.value_counts().items():
            rows.append(dict(platform="MERFISH 500", sample_id=sample,
                             patient=str(sheet.loc[sample, "patient"]).replace("_/", "/"),
                             timepoint=timepoint, days=days,
                             region=sheet.loc[sample, "histology_region"], cls=label,
                             n=int(n), frac=n / len(core), n_total=len(core),
                             qc=bool(sheet.loc[sample, "qc_pass"])))
    return rows


def composition_visium(sections):
    """Composition of the Visium sections from the cell2location q05 abundances per spot."""
    visium = sections[sections.platform == "Visium"].set_index("sample_id")
    rows = []
    files = sorted(Path(data_path("visium_processed")).glob("*_adata_annotated.h5ad"))
    for path in files:
        sample = path.name.replace("_adata_annotated.h5ad", "")
        if sample not in visium.index:
            continue
        abundance = ad.read_h5ad(path).obsm["q05_cell_abundance_w_sf"]
        abundance.columns = [c.replace("q05cell_abundance_w_sf_", "")
                             for c in abundance.columns]
        total = abundance.sum(0)
        total.index = total.index.map(lambda c: MAP_VISIUM.get(c, "Other"))
        aggregated = total.groupby(level=0).sum()
        for label, value in aggregated.items():
            rows.append(dict(platform="Visium", sample_id=sample,
                             patient=str(visium.loc[sample, "patient"]),
                             timepoint=visium.loc[sample, "timepoint"],
                             days=visium.loc[sample, "days_after_surgery"],
                             region="whole section", cls=label, n=float(value),
                             frac=value / aggregated.sum(), n_total=float(aggregated.sum())))
    return rows


def paired_composition(composition):
    """Patient-level initial-to-re-resection change per platform, region type and class."""
    frame = composition[composition.timepoint.isin(["initial", "recurrence"])
                        & composition.patient.notna()].copy()
    frame["region_type"] = frame.region.replace(REGION_TYPE)
    grouped = (frame.groupby(["platform", "patient", "region_type", "timepoint", "cls"])
               .agg(frac=("frac", "mean"), days=("days", "max"),
                    n_sections=("sample_id", "nunique")).reset_index())
    wide = grouped.pivot_table(index=["platform", "patient", "region_type", "cls"],
                               columns="timepoint", values=["frac", "days", "n_sections"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.dropna(subset=["frac_initial", "frac_recurrence"]).reset_index()
    wide["delta"] = wide.frac_recurrence - wide.frac_initial
    wide["log2fc"] = np.log2((wide.frac_recurrence + 1e-3) / (wide.frac_initial + 1e-3))
    return wide


def neighbourhood_enrichment(cells):
    """Permutation z-scores of the label pairs per section, and their paired difference."""
    frame = cells.copy()
    frame["label"] = frame.anno_lev_2.astype(str)
    frame.loc[~frame.filtered_in, "label"] = "Unassigned"
    frame.loc[frame.neuron_final, "label"] = "Neuron"
    rows = []
    for sample, section in frame.groupby("sample_id", sort=True):
        section = section[section.label.isin(NHOOD_LABELS)].copy()
        adata = ad.AnnData(obs=section[["label"]].reset_index(drop=True))
        adata.obsm["spatial"] = section[["x", "y"]].values
        adata.obs["label"] = adata.obs.label.astype("category")
        sq.gr.spatial_neighbors(adata, coord_type="generic", n_neighs=N_NEIGHBOURS)
        sq.gr.nhood_enrichment(adata, cluster_key="label", n_perms=N_PERMUTATIONS, seed=SEED,
                               show_progress_bar=False)
        z = adata.uns["label_nhood_enrichment"]["zscore"]
        count = adata.uns["label_nhood_enrichment"]["count"]
        categories = list(adata.obs.label.cat.categories)
        for i, source in enumerate(categories):
            for j, target in enumerate(categories):
                rows.append(dict(sample_id=sample, condition=section.condition.iloc[0],
                                 days=int(section.days.iloc[0]),
                                 patient=section.patient.iloc[0], source=source,
                                 target=target, z=float(z[i, j]), count=int(count[i, j]),
                                 n_source=int((section.label == source).sum()),
                                 n_target=int((section.label == target).sum())))
        print(f"{sample}: {len(section)} labelled cells", flush=True)
    long = pd.DataFrame(rows)
    paired = long.pivot_table(index=["patient", "source", "target"], columns="condition",
                              values="z").dropna().reset_index()
    paired["dz"] = paired["early re-resection"] - paired["initial resection"]
    consistency = (paired.groupby(["source", "target"])
                   .agg(n_pairs=("dz", "size"), n_up=("dz", lambda v: int((v > 0).sum())),
                        mean_dz=("dz", "mean"), median_dz=("dz", "median")).reset_index())
    return long, paired, consistency


def main():
    sections = pd.read_csv(results_path("insitu", "sections.csv"))
    cells = pd.read_parquet(results_path("insitu", "cells_annotated.parquet"),
                            columns=["sample_id", "x", "y", "anno_lev_2", "filtered_in",
                                     "neuron_final", "patient", "days", "condition"])

    rows = composition_xenium338(cells)
    rows += composition_atlas5k()
    rows += composition_merfish()
    rows += composition_visium(sections)
    composition = pd.DataFrame(rows)
    composition.to_csv(results_path("insitu", "composition_long.csv"), index=False)
    paired = paired_composition(composition)
    paired.to_csv(results_path("insitu", "composition_paired.csv"), index=False)
    print(paired.groupby(["platform", "region_type", "cls"])
          .agg(n_pairs=("patient", "nunique"),
               n_up=("delta", lambda v: int((v > 0).sum())),
               median_delta=("delta", "median")).to_string())

    long, paired_dz, consistency = neighbourhood_enrichment(cells)
    long.to_csv(results_path("insitu", "nhood_xenium338_long.csv"), index=False)
    paired_dz.to_csv(results_path("insitu", "nhood_xenium338_paired_dz.csv"), index=False)
    consistency.to_csv(results_path("insitu", "nhood_xenium338_consistency.csv"), index=False)
    print(consistency.sort_values("mean_dz").to_string())


if __name__ == "__main__":
    main()
