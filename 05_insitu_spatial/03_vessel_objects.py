"""Detect vessel objects, the perivascular zone and the vessel metrics of every in situ platform.

A vessel object is a DBSCAN cluster (eps 20 um, min 4 cells) of vascular cells; a cell is
perivascular when it lies <= 30 um from a cell of a vessel object. Vascular cells are defined
per platform: on the 338-gene panel an Endothelial or Mural cell label with >= 2 PECAM1 counts
or any cell with >= 4 PECAM1 counts, on the 5K atlas and on MERFISH an Endothelial or Pericyte
label or any cell with >= 3 PECAM1 counts (both panels detect PECAM1 less sensitively).
Tissue area comes from a 100-um grid counting bins with >= 5 cells. The perivascular
enrichment of a class is log2 of its fraction within 30 um over its fraction beyond 30 um.

Inputs:  results/insitu/cells_annotated.parquet, results/insitu/counts.npz,
         results/insitu/genes.txt, results/insitu/sections.csv, xenium_atlas, merfish
Outputs: results/insitu/vessels_<platform>_objects.csv, vessels_<platform>_metrics.csv,
         perivascular_<platform>_composition.csv, dist_<platform>_cells.parquet,
         dist_<platform>_gene_profiles.csv, atlas5k_cells.parquet, merfish_cells.parquet,
         perivascular_enrichment_long.csv, perivascular_enrichment_paired.csv,
         vessel_metrics_all_platforms.csv, vessel_metrics_paired.csv, stats_perivascular.md
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from common.gene_sets import VESSEL_MARKER

EPS_UM, MIN_SAMPLES, PERIVASCULAR_UM = 20.0, 4, 30.0
DISTANCE_BINS = [0, 15, 30, 50, 75, 100, 150, 200, 300, 1e9]

GENES_338 = ["PECAM1", "FN1", "IGFBP7", "COL1A2", "SPARC", "VEGFA", "CA9", "NDRG1", "HILPDA",
             "SLC2A1", "CD2", "CD27", "CD4", "CCL5", "CD163", "CD68", "AQP4", "CD44", "CHI3L1"]
GENES_5K = ["PECAM1", "VWF", "CLDN5", "FN1", "IGFBP7", "COL1A2", "COL1A1", "SPARC", "VEGFA",
            "CA9", "NDRG1", "HILPDA", "SLC2A1", "ADM", "BNIP3", "CD2", "CD27", "CD4", "CD3E",
            "CCL5", "CD163", "CD68", "AQP4", "CD44", "CHI3L1", "SERPINA3", "C3", "TNC",
            "ANGPT2", "ESM1", "PLVAP", "ABCB1", "GFAP", "VIM", "MKI67"]
GENES_MERFISH = ["PECAM1", "FN1", "VEGFA", "COL4A1", "PDGFRB", "SPP1", "CD163", "CD2", "CD4",
                 "CD3E", "AQP4", "GFAP", "CD44", "VWF", "CLDN5", "IGFBP7", "SPARC", "COL1A1",
                 "COL1A2", "CA9", "HILPDA", "SLC2A1", "NDRG1"]
PROFILE_CLASSES_338 = ["Astrocyte", "TAM-MG", "TAM-BDM", "AC-like", "MES-like", "OPC-like",
                       "Oligodendrocyte", "Mural cell"]
PROFILE_CLASSES_ATLAS = ["Astrocytes", "TAMs", "AC-gliosis-like", "AC-progenitor-like",
                         "Gliosis-like", "Hypoxic", "OPC-NPC-like", "Oligodendrocytes", "T cells"]

COARSE_338 = {"AC-like": "AC-like", "MES-like": "MES-like", "OPC-like": "OPC/NPC-like",
              "NPC-like": "OPC/NPC-like", "RG": "OPC/NPC-like", "Astrocyte": "Astrocytes",
              "Oligodendrocyte": "Oligodendrocytes", "OPC": "OPCs", "Neuron": "Neurons",
              "TAM-MG": "TAM-MG", "TAM-BDM": "TAM-BDM", "Mono": "Monocytes", "DC": "DC",
              "CD4/CD8": "T cells", "NK": "T cells", "B cell": "B/plasma",
              "Plasma B": "B/plasma", "Neutrophil": "Neutrophils", "Mast": "Other"}
COARSE_ATLAS = {"AC-gliosis-like": "AC-like", "AC-progenitor-like": "AC-like",
                "Gliosis-like": "MES-like", "Hypoxic": "MES-like",
                "NPC-neuronal-like": "OPC/NPC-like", "OPC-NPC-like": "OPC/NPC-like",
                "OPC-neuronal-like": "OPC/NPC-like", "Proliferative": "OPC/NPC-like",
                "Astrocytes": "Astrocytes", "Oligodendrocytes": "Oligodendrocytes",
                "OPCs": "OPCs", "Neurons (Exc)": "Neurons", "Neurons (Inh)": "Neurons",
                "TAMs": "TAM", "T cells": "T cells", "Plasma cells": "B/plasma",
                "Neutrophils": "Neutrophils"}
REGION_TYPE = {"whole section": "section", "tumor": "tumour core",
               "infiltration": "infiltration", "brain": "brain", "CT": "tumour core",
               "MVP": "tumour core", "PAN": "tumour core", "HC": "tumour core",
               "NC": "tumour core", "LE": "infiltration", "PAN/MVP": "tumour core"}
METRIC_COLUMNS = ["vessel_density_per_mm2", "vascular_cell_density_per_mm2",
                  "endothelial_fraction", "frac_cells_within_30um"]


def vessel_geometry(xy, vascular):
    """DBSCAN vessel objects and the distance of every cell to the nearest vessel cell."""
    labels = np.full(len(xy), -1)
    if vascular.sum() >= MIN_SAMPLES:
        labels[np.where(vascular)[0]] = DBSCAN(
            eps=EPS_UM, min_samples=MIN_SAMPLES).fit_predict(xy[vascular])
    in_vessel = labels >= 0
    if in_vessel.sum():
        dist = cKDTree(xy[in_vessel]).query(xy, k=1)[0]
    else:
        dist = np.full(len(xy), np.nan)
    dist[in_vessel] = 0.0
    return labels, in_vessel, dist


def tissue_area_mm2(xy):
    """Tissue area from a 100-um grid, counting bins that hold at least five cells."""
    gx = np.floor(xy[:, 0] / 100).astype(int)
    gy = np.floor(xy[:, 1] / 100).astype(int)
    occupancy = pd.Series(1, index=pd.MultiIndex.from_arrays([gx, gy])).groupby(
        level=[0, 1]).sum()
    return (occupancy >= 5).sum() * 0.01


def composition_rows(sample, classes, non_vascular, dist):
    """Class composition of the non-vascular cells inside and outside the perivascular zone."""
    rows = []
    zones = [("perivascular", non_vascular & (dist <= PERIVASCULAR_UM)),
             ("distant", non_vascular & (dist > PERIVASCULAR_UM))]
    for zone, mask in zones:
        for label, n in pd.Series(classes[mask]).value_counts().items():
            rows.append(dict(sample_id=sample, zone=zone, label=label, n=int(n),
                             frac=n / mask.sum()))
    return rows


def gene_profile_rows(sample, classes, in_vessel, dist, norm, gene_names, profile_classes,
                      min_cells):
    """Mean expression per section, class and distance-to-vessel bin."""
    rows = []
    bin_id = np.digitize(dist, DISTANCE_BINS[1:-1])
    for label in profile_classes:
        of_class = (classes == label) & ~in_vessel
        for b in range(len(DISTANCE_BINS) - 1):
            mask = of_class & (bin_id == b)
            if mask.sum() < min_cells:
                continue
            row = dict(sample_id=sample, label=label, bin=b, bin_lo=DISTANCE_BINS[b],
                       bin_hi=DISTANCE_BINS[b + 1], n=int(mask.sum()))
            row.update({g: float(np.nanmean(norm[mask, j])) for j, g in enumerate(gene_names)})
            rows.append(row)
    return rows


def run_xenium338():
    """Vessel objects and metrics on the nine hBrain-338 sections."""
    cells = pd.read_parquet(results_path("insitu", "cells_annotated.parquet"),
                            columns=["sample_id", "cell_id", "x", "y", "anno_lev_2",
                                     "filtered_in", "total_counts", "cell_area",
                                     "neuron_final", "condition", "days", "patient"])
    cells["label"] = cells.anno_lev_2.astype(str)
    cells.loc[~cells.filtered_in, "label"] = "Unassigned"
    cells.loc[cells.neuron_final, "label"] = "Neuron"
    counts = sp.load_npz(results_path("insitu", "counts.npz")).tocsr()
    genes = [g.strip() for g in results_path("insitu", "genes.txt").read_text().split("\n")]
    assert counts.shape[0] == len(cells), (counts.shape, len(cells))
    gene_index = {g: i for i, g in enumerate(genes)}
    cells[VESSEL_MARKER] = np.asarray(counts[:, gene_index[VESSEL_MARKER]].todense()).ravel()
    profile_genes = [g for g in GENES_338 if g in gene_index]

    objects, metrics, composition, distances, profiles = [], [], [], [], []
    for sample, section in cells.groupby("sample_id", sort=True):
        xy = section[["x", "y"]].values
        vascular = ((section.label.isin(["Endothelial", "Mural cell"])
                     & (section[VESSEL_MARKER] >= 2)) | (section[VESSEL_MARKER] >= 4)).values
        labels, in_vessel, dist = vessel_geometry(xy, vascular)
        classes = section.label.values
        n_objects = len(np.unique(labels[in_vessel]))
        for obj in np.unique(labels[in_vessel]):
            mask = labels == obj
            objects.append(dict(sample_id=sample, obj=int(obj), n_cells=int(mask.sum()),
                                cx=xy[mask, 0].mean(), cy=xy[mask, 1].mean(),
                                extent_um=float(np.ptp(xy[mask], axis=0).max()),
                                n_endo=int((classes[mask] == "Endothelial").sum()),
                                n_mural=int((classes[mask] == "Mural cell").sum())))
        area = tissue_area_mm2(xy)
        n_labelled = (classes != "Unassigned").sum()
        metrics.append(dict(
            sample_id=sample, condition=section.condition.iloc[0],
            days=int(section.days.iloc[0]), patient=section.patient.iloc[0],
            n_cells=len(section), n_labelled=int(n_labelled), tissue_area_mm2=area,
            n_vessel_objects=n_objects, vessel_density_per_mm2=n_objects / area,
            n_vascular_cells_in_objects=int(in_vessel.sum()),
            vascular_cell_density_per_mm2=in_vessel.sum() / area,
            endothelial_fraction=float((classes == "Endothelial").sum() / n_labelled),
            mural_fraction=float((classes == "Mural cell").sum() / n_labelled),
            median_dist_to_vessel_um=float(np.nanmedian(dist[~in_vessel])),
            frac_cells_within_30um=float(np.nanmean(dist[~in_vessel] <= PERIVASCULAR_UM))))
        non_vascular = ((~in_vessel) & (classes != "Unassigned")
                        & ~np.isin(classes, ["Endothelial", "Mural cell"]))
        composition += composition_rows(sample, classes, non_vascular, dist)
        distances.append(pd.DataFrame(dict(
            sample_id=sample, cell_id=section.cell_id.values, label=classes, dist_um=dist,
            in_vessel=in_vessel, perivascular=(dist <= PERIVASCULAR_UM) & ~in_vessel)))
        # expression per 100 transcripts for the genes of the distance profile
        sub = counts[section.index.values][:, [gene_index[g] for g in profile_genes]].toarray()
        total = section.total_counts.values.astype(float)
        total[total == 0] = np.nan
        norm = sub / total[:, None] * 100
        profiles += gene_profile_rows(sample, classes, in_vessel, dist, norm, profile_genes,
                                      PROFILE_CLASSES_338, min_cells=20)
        print(f"{sample}: {int(vascular.sum())} vascular cells, {n_objects} objects, "
              f"{area:.1f} mm2", flush=True)

    pd.DataFrame(objects).to_csv(results_path("insitu", "vessels_xenium338_objects.csv"),
                                 index=False)
    pd.DataFrame(metrics).to_csv(results_path("insitu", "vessels_xenium338_metrics.csv"),
                                 index=False)
    pd.DataFrame(composition).to_csv(
        results_path("insitu", "perivascular_xenium338_composition.csv"), index=False)
    pd.concat(distances).to_parquet(results_path("insitu", "dist_xenium338_cells.parquet"),
                                    index=False)
    pd.DataFrame(profiles).to_csv(
        results_path("insitu", "dist_xenium338_gene_profiles.csv"), index=False)


def read_atlas_counts(path, wanted):
    """Read the atlas cell table and the counts of selected genes from the CSR layer."""
    with h5py.File(path, "r") as handle:
        obs_group = handle["obs"]

        def categorical(key):
            group = obs_group[key]
            return pd.Categorical.from_codes(group["codes"][:],
                                             group["categories"][:].astype(str))

        obs = pd.DataFrame({
            "sample_id": categorical("sample_id"), "patient": categorical("patient"),
            "group": categorical("group"), "level1": categorical("level1"),
            "level2": categorical("level2"), "level3": categorical("level3"),
            "level4": categorical("level4"), "x": obs_group["x"][:], "y": obs_group["y"][:],
            "total_counts": obs_group["total_counts"][:]})
        obs["cell"] = obs_group["_index"][:].astype(str)
        var = handle["var"][handle["var"].attrs["_index"]][:].astype(str)
        gene_index = {g: i for i, g in enumerate(var)}
        genes = [g for g in wanted if g in gene_index]
        columns = np.array([gene_index[g] for g in genes])
        layer = handle["layers"]["counts"]
        indptr = layer["indptr"][:]
        n_cells = len(indptr) - 1
        sub = np.zeros((n_cells, len(columns)), dtype=np.float32)
        column_map = -np.ones(len(var), dtype=np.int64)
        column_map[columns] = np.arange(len(columns))
        chunk = 50000
        for start in range(0, n_cells, chunk):
            end = min(n_cells, start + chunk)
            lo, hi = indptr[start], indptr[end]
            indices = layer["indices"][lo:hi]
            data = layer["data"][lo:hi]
            keep = column_map[indices] >= 0
            rows = np.repeat(np.arange(start, end), np.diff(indptr[start:end + 1]))
            np.add.at(sub, (rows[keep], column_map[indices[keep]]), data[keep])
            print(f"read {end} / {n_cells}", flush=True)
    return obs, pd.DataFrame(sub, columns=genes), genes


def run_atlas5k():
    """Vessel metrics on the Xenium 5K atlas cores."""
    obs, expression, genes = read_atlas_counts(
        data_path("xenium_atlas", "atlas_annotated.h5ad"), GENES_5K)
    obs = pd.concat([obs.reset_index(drop=True), expression], axis=1)
    obs["ct"] = obs.level3.astype(str)

    metrics, composition, distances, profiles = [], [], [], []
    for sample, core in obs.groupby("sample_id", observed=True, sort=True):
        xy = core[["x", "y"]].values
        vascular = (core.ct.isin(["Endothelial", "Pericytes"])
                    | (core[VESSEL_MARKER] >= 3)).values
        obj_labels, in_vessel, dist = vessel_geometry(xy, vascular)
        n_objects = len(np.unique(obj_labels[in_vessel]))
        area = tissue_area_mm2(xy)
        classes = core.ct.values
        n_labelled = (classes != "Undefined").sum()
        metrics.append(dict(
            sample_id=sample, patient=str(core.patient.iloc[0]), group=str(core.group.iloc[0]),
            n_cells=len(core), tissue_area_mm2=area, n_vessel_objects=n_objects,
            vessel_density_per_mm2=n_objects / area if area else np.nan,
            vascular_cell_density_per_mm2=in_vessel.sum() / area if area else np.nan,
            endothelial_fraction=(classes == "Endothelial").sum() / n_labelled,
            pericyte_fraction=(classes == "Pericytes").sum() / n_labelled,
            vlmc_fraction=(classes == "VLMC").sum() / n_labelled,
            median_dist_to_vessel_um=float(np.nanmedian(dist[~in_vessel])),
            frac_cells_within_30um=float(np.nanmean(dist[~in_vessel] <= PERIVASCULAR_UM))))
        non_vascular = ((~in_vessel) & (classes != "Undefined")
                        & ~np.isin(classes, ["Endothelial", "Pericytes", "VLMC"]))
        composition += composition_rows(sample, classes, non_vascular, dist)
        distances.append(pd.DataFrame(dict(
            sample_id=sample, cell=core.cell.values, level3=classes,
            level2=core.level2.astype(str).values, dist_um=dist, in_vessel=in_vessel,
            perivascular=(dist <= PERIVASCULAR_UM) & ~in_vessel)))
        total = core.total_counts.values.astype(float)
        total[total == 0] = np.nan
        norm = core[genes].values / total[:, None] * 100
        profiles += gene_profile_rows(sample, classes, in_vessel, dist, norm, genes,
                                      PROFILE_CLASSES_ATLAS, min_cells=15)
        print(f"{sample}: {int(vascular.sum())} vascular cells, {n_objects} objects, "
              f"{area:.2f} mm2", flush=True)

    pd.DataFrame(metrics).to_csv(results_path("insitu", "vessels_atlas5k_metrics.csv"),
                                 index=False)
    pd.DataFrame(composition).to_csv(
        results_path("insitu", "perivascular_atlas5k_composition.csv"), index=False)
    pd.concat(distances).to_parquet(results_path("insitu", "dist_atlas5k_cells.parquet"),
                                    index=False)
    pd.DataFrame(profiles).to_csv(results_path("insitu", "dist_atlas5k_gene_profiles.csv"),
                                  index=False)
    keep = obs.drop(columns=genes).assign(**{VESSEL_MARKER: obs[VESSEL_MARKER]})
    keep.to_parquet(results_path("insitu", "atlas5k_cells.parquet"), index=False)


def run_merfish():
    """Vessel metrics on the MERFISH 500 cores, using the transferred atlas labels."""
    with h5py.File(data_path("merfish", "merfish_cells.h5ad"), "r") as handle:
        obs_group = handle["obs"]

        def categorical(key):
            group = obs_group[key]
            return pd.Categorical.from_codes(group["codes"][:],
                                             group["categories"][:].astype(str))

        obs = pd.DataFrame({"cell": obs_group["_index"][:].astype(str),
                            "sample_id": categorical("sample_id"),
                            "patient": categorical("patient"),
                            "x": obs_group["x"][:], "y": obs_group["y"][:]})
        var = handle["var"][handle["var"].attrs["_index"]][:].astype(str)
        gene_index = {g: i for i, g in enumerate(var)}
        genes = [g for g in GENES_MERFISH if g in gene_index]
        matrix = handle["X"]
        expression = sp.csr_matrix((matrix["data"][:], matrix["indices"][:],
                                    matrix["indptr"][:]),
                                   shape=tuple(matrix.attrs["shape"]))
        sub = expression[:, [gene_index[g] for g in genes]].toarray()
        total = np.asarray(expression.sum(1)).ravel()
    labels = pd.read_parquet(data_path("merfish", "merfish_labels.parquet"))
    obs = obs.set_index("cell").join(labels[["level2", "level3"]]).reset_index()
    obs["total_counts"] = total
    for j, gene in enumerate(genes):
        obs[gene] = sub[:, j]
    obs["ct"] = obs.level3.astype(str).replace("nan", "Undefined")

    metrics, composition, distances, profiles = [], [], [], []
    for sample, core in obs.groupby("sample_id", observed=True, sort=True):
        xy = core[["x", "y"]].values
        vascular = (core.ct.isin(["Endothelial", "Pericytes"])
                    | (core[VESSEL_MARKER] >= 3)).values
        obj_labels, in_vessel, dist = vessel_geometry(xy, vascular)
        n_objects = len(np.unique(obj_labels[in_vessel]))
        area = tissue_area_mm2(xy)
        classes = core.ct.values
        n_labelled = (classes != "Undefined").sum()
        outside = (~in_vessel).sum()
        metrics.append(dict(
            sample_id=sample, patient=str(core.patient.iloc[0]), n_cells=len(core),
            tissue_area_mm2=area, n_vessel_objects=n_objects,
            vessel_density_per_mm2=n_objects / area if area else np.nan,
            vascular_cell_density_per_mm2=in_vessel.sum() / area if area else np.nan,
            endothelial_fraction=(classes == "Endothelial").sum() / max(n_labelled, 1),
            pericyte_fraction=(classes == "Pericytes").sum() / max(n_labelled, 1),
            vlmc_fraction=(classes == "VLMC").sum() / max(n_labelled, 1),
            median_dist_to_vessel_um=(float(np.nanmedian(dist[~in_vessel])) if outside
                                      else np.nan),
            frac_cells_within_30um=(float(np.nanmean(dist[~in_vessel] <= PERIVASCULAR_UM))
                                    if outside else np.nan)))
        non_vascular = ((~in_vessel) & (classes != "Undefined")
                        & ~np.isin(classes, ["Endothelial", "Pericytes", "VLMC"]))
        composition += composition_rows(sample, classes, non_vascular, dist)
        distances.append(pd.DataFrame(dict(
            sample_id=sample, cell=core.cell.values, level3=classes, dist_um=dist,
            in_vessel=in_vessel, perivascular=(dist <= PERIVASCULAR_UM) & ~in_vessel)))
        total_counts = core.total_counts.values.astype(float)
        total_counts[total_counts == 0] = np.nan
        norm = core[genes].values / total_counts[:, None] * 100
        profiles += gene_profile_rows(sample, classes, in_vessel, dist, norm, genes,
                                      PROFILE_CLASSES_ATLAS, min_cells=15)
        print(f"{sample}: {int(vascular.sum())} vascular cells, {n_objects} objects, "
              f"{area:.2f} mm2", flush=True)

    pd.DataFrame(metrics).to_csv(results_path("insitu", "vessels_merfish_metrics.csv"),
                                 index=False)
    pd.DataFrame(composition).to_csv(
        results_path("insitu", "perivascular_merfish_composition.csv"), index=False)
    pd.concat(distances).to_parquet(results_path("insitu", "dist_merfish_cells.parquet"),
                                    index=False)
    pd.DataFrame(profiles).to_csv(results_path("insitu", "dist_merfish_gene_profiles.csv"),
                                  index=False)
    columns = ["cell", "sample_id", "patient", "x", "y", "level2", "level3", "total_counts",
               VESSEL_MARKER]
    obs[columns].to_parquet(results_path("insitu", "merfish_cells.parquet"), index=False)


def perivascular_enrichment(platform, composition_file, metrics_file, mapping):
    """Per section and coarse class: log2 of the perivascular over the distant fraction."""
    composition = pd.read_csv(results_path("insitu", composition_file))
    metrics = pd.read_csv(results_path("insitu", metrics_file))
    composition["cls"] = composition.label.map(mapping)
    composition = composition.dropna(subset=["cls"])
    grouped = composition.groupby(["sample_id", "zone", "cls"]).n.sum().reset_index()
    grouped["frac"] = grouped.n / grouped.groupby(["sample_id", "zone"]).n.transform("sum")
    wide = grouped.pivot_table(index=["sample_id", "cls"], columns="zone",
                               values=["frac", "n"]).reset_index()
    # the pivot yields frac/n for the alphabetically sorted zones (distant, perivascular)
    wide.columns = ["sample_id", "cls", "frac_distant", "frac_peri", "n_distant", "n_peri"]
    wide = wide.fillna({"n_peri": 0, "n_distant": 0, "frac_peri": 0, "frac_distant": 0})
    wide["log2_enrichment"] = np.log2((wide.frac_peri + 1e-3) / (wide.frac_distant + 1e-3))
    wide["platform"] = platform
    metrics["platform"] = platform
    return wide, metrics


def vessel_statistics():
    """Paired vessel metrics, perivascular enrichment and the written statistics summary."""
    sources = [("Xenium 338", "perivascular_xenium338_composition.csv",
                "vessels_xenium338_metrics.csv", COARSE_338),
               ("Xenium 5K", "perivascular_atlas5k_composition.csv",
                "vessels_atlas5k_metrics.csv", COARSE_ATLAS),
               ("MERFISH 500", "perivascular_merfish_composition.csv",
                "vessels_merfish_metrics.csv", COARSE_ATLAS)]
    enrichments, metric_tables = [], []
    for platform, composition_file, metrics_file, mapping in sources:
        if not (results_path("insitu", composition_file).exists()
                and results_path("insitu", metrics_file).exists()):
            continue
        wide, metrics = perivascular_enrichment(platform, composition_file, metrics_file,
                                                mapping)
        enrichments.append(wide)
        metric_tables.append(metrics)
        print(f"loaded {platform}: {len(wide)} class rows, {len(metrics)} sections")
    enrichment = pd.concat(enrichments)
    metrics = pd.concat(metric_tables)

    sections = pd.read_csv(results_path("insitu", "sections.csv")).set_index("sample_id")
    for frame in (enrichment, metrics):
        frame["patient"] = frame.sample_id.map(sections.patient)
        frame["timepoint"] = frame.sample_id.map(sections.timepoint)
        frame["days"] = frame.sample_id.map(sections.days_after_surgery)
        frame["region_type"] = frame.sample_id.map(sections.region).map(
            lambda r: REGION_TYPE.get(r, r))
        frame["diagnosis"] = frame.sample_id.map(sections.diagnosis)
        frame["qc"] = frame.sample_id.map(sections.qc).astype(str)
    is_gbm = enrichment.diagnosis.astype(str).str.startswith("GBM")
    enrichment = enrichment[is_gbm & ~enrichment.qc.str.startswith("fail")]
    gbm_metrics = metrics[metrics.diagnosis.astype(str).str.startswith("GBM")
                          & ~metrics.qc.str.startswith("fail")].copy()
    enrichment = enrichment[(enrichment.n_peri + enrichment.n_distant) >= 50]
    enrichment.to_csv(results_path("insitu", "perivascular_enrichment_long.csv"), index=False)
    metrics.to_csv(results_path("insitu", "vessel_metrics_all_platforms.csv"), index=False)

    paired_enrichment = (enrichment[enrichment.timepoint.isin(["initial", "recurrence"])]
                         .groupby(["platform", "patient", "region_type", "timepoint", "cls"])
                         .agg(e=("log2_enrichment", "mean"), days=("days", "max"))
                         .reset_index())
    pivot = paired_enrichment.pivot_table(
        index=["platform", "patient", "region_type", "cls"], columns="timepoint",
        values=["e", "days"])
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.dropna(subset=["e_initial", "e_recurrence"]).reset_index()
    pivot["delta"] = pivot.e_recurrence - pivot.e_initial
    pivot.to_csv(results_path("insitu", "perivascular_enrichment_paired.csv"), index=False)

    paired_metrics = (gbm_metrics[gbm_metrics.timepoint.isin(["initial", "recurrence"])]
                      .groupby(["platform", "patient", "region_type", "timepoint"])
                      [METRIC_COLUMNS + ["days"]].mean().reset_index())
    metric_pivot = paired_metrics.pivot_table(
        index=["platform", "patient", "region_type"], columns="timepoint",
        values=METRIC_COLUMNS + ["days"])
    metric_pivot.columns = [f"{a}_{b}" for a, b in metric_pivot.columns]
    metric_pivot = metric_pivot.dropna(
        subset=["vessel_density_per_mm2_initial",
                "vessel_density_per_mm2_recurrence"]).reset_index()
    metric_pivot.to_csv(results_path("insitu", "vessel_metrics_paired.csv"), index=False)
    write_statistics(metric_pivot, gbm_metrics, pivot, enrichment)


def write_statistics(metric_pivot, gbm_metrics, paired_enrichment, enrichment):
    """Markdown summary of the paired vessel metrics and the perivascular enrichment."""
    lines = ["# Perivascular and vascular statistics\n",
             "## Vessel density, paired initial -> re-resection (patient level, "
             "region-matched)\n"]
    for (platform, region), frame in metric_pivot.groupby(["platform", "region_type"]):
        for column in METRIC_COLUMNS:
            a = frame[f"{column}_initial"].values
            b = frame[f"{column}_recurrence"].values
            finite = np.isfinite(a) & np.isfinite(b)
            a, b = a[finite], b[finite]
            if len(a) < 3:
                continue
            p = stats.wilcoxon(b, a).pvalue if len(a) >= 5 and np.any(b != a) else np.nan
            ratio = np.median(np.log2((b + 1e-3) / (a + 1e-3)))
            lines.append(
                f"- {platform} / {region} / {column}: n = {len(a)} pairs, "
                f"{int((b > a).sum())} up, median initial {np.median(a):.3g}, "
                f"median re-resection {np.median(b):.3g}, "
                f"median paired log2 ratio {ratio:.2f}, Wilcoxon p = {p:.3g}")
    lines.append("\n## Vessel density versus days after surgery (all post-surgical GBM "
                 "sections, per platform; Spearman)\n")
    post = gbm_metrics[(gbm_metrics.timepoint == "recurrence") & gbm_metrics.days.notna()]
    for platform, frame in post.groupby("platform"):
        for column in METRIC_COLUMNS:
            ok = frame[column].notna()
            if ok.sum() < 5:
                continue
            rho, p = stats.spearmanr(np.log10(frame.days[ok]), frame[column][ok])
            lines.append(f"- {platform} / {column}: n = {ok.sum()} sections, "
                         f"rho = {rho:.2f}, p = {p:.3g}")
    lines.append("\n## Perivascular enrichment, paired change (delta log2 enrichment, "
                 "re-resection minus initial)\n")
    summary = (paired_enrichment.groupby(["platform", "region_type", "cls"])
               .agg(n_pairs=("delta", "size"),
                    n_up=("delta", lambda v: int((v > 0).sum())),
                    median_delta=("delta", "median"),
                    median_initial=("e_initial", "median"),
                    median_recurrence=("e_recurrence", "median")).reset_index())

    def wilcoxon_p(values):
        values = values.dropna()
        return stats.wilcoxon(values).pvalue if len(values) >= 5 and np.any(values != 0) \
            else np.nan

    summary["wilcoxon_p"] = paired_enrichment.groupby(
        ["platform", "region_type", "cls"]).delta.apply(wilcoxon_p).values
    lines.append(summary.to_markdown(index=False, floatfmt=".3g"))
    lines.append("\n## Perivascular enrichment by time point (section level, median log2 "
                 "enrichment)\n")
    windows = enrichment[enrichment.timepoint.isin(
        ["initial", "recurrence", "control (normal brain)"])].copy()
    windows["win"] = pd.cut(windows.days, [-1, 0, 100, 200, 1e5],
                            labels=["initial", "1-100 d", "101-200 d", "> 200 d"]).astype(str)
    windows.loc[windows.timepoint.str.startswith("control"), "win"] = "normal brain"
    lines.append(windows.groupby(["platform", "cls", "win"]).log2_enrichment.median()
                 .unstack("win").round(2).to_markdown())
    text = "\n".join(lines)
    results_path("insitu", "stats_perivascular.md").write_text(text)
    print(text)


def main():
    run_xenium338()
    run_atlas5k()
    run_merfish()
    vessel_statistics()


if __name__ == "__main__":
    main()
