"""Hypoxic, glycolytic and neuronal programmes of the in situ sections in relation to vessels,
zones and neuron neighbourhoods.

Per-cell scores are set counts per 100 transcripts; a cell counts as hypoxic when it carries
at least two transcripts of the hypoxia-induced glycolytic set. The scores are summarised per
section, cell class, distance-to-vessel bin and niche, and the 5K atlas cores contribute the
share of the hypoxic malignant state and the hypoxia profile near (< 30 um) versus far
(> 100 um) from vessels. The neuron part describes the composition of the 15 nearest labelled
neighbours of every neuron against a zone-matched reference of non-neuronal cells
(log2 observed/expected), the programme scores of neurons by section and zone, and the genes
that separate neurons of the infiltrative edge from neurons of the tumour core.

Inputs:  results/insitu/counts.npz, results/insitu/genes.txt,
         results/insitu/cells_annotated.parquet, results/insitu/niches_cells.parquet,
         results/insitu/vessels_xenium338_metrics.csv,
         results/insitu/dist_atlas5k_gene_profiles.csv, results/insitu/sections.csv,
         xenium_atlas
Outputs: results/insitu/hypoxia_xenium338_summary.csv, hypoxia_xenium338_niches.csv,
         hypoxia_xenium338_sections.csv, hypoxia_atlas5k_cores.csv, stats_hypoxia.md,
         neuron_neighbourhood_percell.csv, neuron_neighbourhood_composition.csv,
         neuron_neighbourhood_enrichment.csv, neuron_programmes_by_section_zone.csv,
         neurons_scored.parquet, programmes_edge_vs_core.csv, genes_edge_vs_core_neurons.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from common.gene_sets import INSITU_HYPOXIA
from common.stats import cliffs_delta, fdr

# glycolytic enzymes of the 338-gene panel, reported next to the hypoxia set
GLYCOLYSIS_338 = ["GAPDH", "GPI", "HK1", "HK2", "PGM2"]
MALIGNANT_338 = ["AC-like", "MES-like", "OPC-like", "NPC/RG-like"]
MALIGNANT_ATLAS = ["AC-gliosis-like", "AC-progenitor-like", "Gliosis-like", "OPC-NPC-like",
                   "Hypoxic"]
HYPOXIA_ATLAS = ["CA9", "NDRG1", "SLC2A1", "VEGFA", "ADM", "BNIP3"]
# programmes scored on the neurons of the 338-gene panel (panel-restricted gene sets)
NEURON_PROGRAMMES = {
    "glycolysis_hypoxia": ["HK1", "HK2", "GPI", "GAPDH", "PGM2", "PGM3", "SLC2A1", "CA9",
                           "NDRG1", "HILPDA", "VEGFA", "PLIN2"],
    "oxidative_stress": ["HMOX1", "PRDX2", "MGST1", "MT1G", "NUPR1", "IER3"],
    "activity": ["VGF", "NR4A2", "NRN1", "NPTXR", "GAP43", "STMN2"],
    "inflammation_IFN": ["IFI27", "MX1", "TNFAIP3", "HLA-DRB5"],
    "lipid_APOE": ["APOE", "APOD", "LPL", "ELOVL2", "PLIN2"],
}
NEIGHBOURS_K = 15
REFERENCE_POOL = 3000
MIN_REFERENCE_CELLS = 50
# the section that carries enough neurons in both zones for the edge-versus-core contrast
MAIN_SECTION = "GX0001-1"
EARLY_DAYS = 30


def load_counts(n_cells):
    """Cached count matrix and gene order of the 338-gene sections."""
    counts = sp.load_npz(results_path("insitu", "counts.npz")).tocsr()
    genes = np.array(results_path("insitu", "genes.txt").read_text().split("\n"))
    assert counts.shape[0] == n_cells, (counts.shape, n_cells)
    return counts, genes, {g: i for i, g in enumerate(genes)}


def hypoxia_xenium338(lines):
    """Hypoxia and glycolysis per cell, distance bin, niche and section."""
    cells = pd.read_parquet(results_path("insitu", "cells_annotated.parquet"),
                            columns=["sample_id", "cell_id", "total_counts"])
    counts, _, gene_index = load_counts(len(cells))
    total = np.asarray(counts.sum(1)).ravel()
    cells["hyp"] = np.asarray(
        counts[:, [gene_index[g] for g in INSITU_HYPOXIA]].sum(1)).ravel()
    cells["gly"] = np.asarray(
        counts[:, [gene_index[g] for g in GLYCOLYSIS_338]].sum(1)).ravel()
    for gene in INSITU_HYPOXIA:
        cells[gene] = counts[:, gene_index[gene]].toarray().ravel()
    cells["tot"] = total
    cells["hyp100"] = cells.hyp / np.maximum(total, 1) * 100
    cells["gly100"] = cells.gly / np.maximum(total, 1) * 100
    cells["hypoxic"] = cells.hyp >= 2

    niches = pd.read_parquet(results_path("insitu", "niches_cells.parquet"))
    cells = cells.merge(niches, on=["sample_id", "cell_id"], how="inner")
    cells["bin"] = pd.cut(cells.dist_um.fillna(1e4), [-1, 30, 100, 1e9],
                          labels=["0-30", "30-100", ">100"])
    cells["grp"] = np.where(cells.cls.isin(MALIGNANT_338), "Malignant", cells.cls)

    sections = pd.read_csv(results_path("insitu", "sections.csv"))
    sections = sections[sections.platform == "Xenium 338"].set_index("sample_id")
    days = sections.days_after_surgery.astype(int).to_dict()

    summary = cells.groupby(["sample_id", "grp", "bin"], observed=True).agg(
        n=("hyp", "size"), hyp100=("hyp100", "mean"), gly100=("gly100", "mean"),
        frac_hypoxic=("hypoxic", "mean"),
        **{g: (g, "mean") for g in INSITU_HYPOXIA}).reset_index()
    summary["days"] = summary.sample_id.map(days)
    summary.to_csv(results_path("insitu", "hypoxia_xenium338_summary.csv"), index=False)

    by_niche = cells[cells.niche >= 0].groupby(
        ["sample_id", "niche_name", "grp"], observed=True).agg(
        n=("hyp", "size"), hyp100=("hyp100", "mean"),
        frac_hypoxic=("hypoxic", "mean")).reset_index()
    by_niche["days"] = by_niche.sample_id.map(days)
    by_niche.to_csv(results_path("insitu", "hypoxia_xenium338_niches.csv"), index=False)

    vessels = pd.read_csv(results_path("insitu", "vessels_xenium338_metrics.csv")).set_index(
        "sample_id")
    rows = []
    for sample, section in cells.groupby("sample_id"):
        malignant = section[section.grp == "Malignant"]
        near = malignant[malignant.bin == "0-30"]
        far = malignant[malignant.bin == ">100"]
        tams = section[section.grp.isin(["TAM-MG", "TAM-BDM"])]
        rows.append(dict(
            sample_id=sample, patient=sample.split("-")[0], days=days[sample],
            n_malignant=len(malignant), hyp100_malignant=malignant.hyp100.mean(),
            frac_hypoxic_malignant=malignant.hypoxic.mean(),
            hyp100_mal_near=near.hyp100.mean(), hyp100_mal_far=far.hyp100.mean(),
            log2_far_over_near=np.log2((far.hyp100.mean() + 0.01)
                                       / (near.hyp100.mean() + 0.01)),
            frac_hypoxic_mal_near=near.hypoxic.mean(),
            frac_hypoxic_mal_far=far.hypoxic.mean(),
            mes_share=(malignant.cls == "MES-like").mean(),
            hyp100_astro=section[section.grp == "Astrocyte"].hyp100.mean(),
            hyp100_tam=tams.hyp100.mean(),
            hyp100_vascular=section[section.grp == "Vascular"].hyp100.mean(),
            VEGFA_malignant=malignant.VEGFA.mean() / np.maximum(malignant.tot.mean(), 1) * 100,
            vessel_density=vessels.loc[sample, "vessel_density_per_mm2"],
            frac_within_30=vessels.loc[sample, "frac_cells_within_30um"],
            median_dist=vessels.loc[sample, "median_dist_to_vessel_um"]))
    section_table = pd.DataFrame(rows)
    section_table.to_csv(results_path("insitu", "hypoxia_xenium338_sections.csv"), index=False)

    lines += ["## 338-gene sections, malignant cells, section level\n",
              section_table.round(3).to_string(), "\n"]
    patient_days = section_table.groupby("patient").days.max()
    for column in ["hyp100_malignant", "frac_hypoxic_malignant", "log2_far_over_near",
                   "mes_share", "hyp100_astro", "hyp100_tam", "VEGFA_malignant"]:
        pivot = section_table.pivot_table(
            index="patient", columns=section_table.days.gt(0).map({False: "i", True: "r"}),
            values=column).dropna()
        delta = pivot.r - pivot.i
        early = delta[[patient_days[p] <= EARLY_DAYS for p in delta.index]]
        rho, p = stats.spearmanr(section_table.vessel_density, section_table[column])
        lines.append(
            f"- {column}: paired {len(delta)}, {int((delta > 0).sum())} up, median delta "
            f"{delta.median():+.3f}; early {len(early)}: {int((early > 0).sum())} up, "
            f"median {early.median():+.3f}; Spearman versus vessel density across "
            f"{len(section_table)} sections rho = {rho:+.2f}, p = {p:.2g}")
    lines.append("\n## Distance gradient (malignant cells): hypoxia score near (0-30 um) "
                 "versus far (> 100 um) per section\n")
    for _, row in section_table.iterrows():
        lines.append(
            f"- {row['sample_id']} ({row.days} d): near {row.hyp100_mal_near:.3f}, "
            f"far {row.hyp100_mal_far:.3f}, log2 far/near {row.log2_far_over_near:+.2f}; "
            f"hypoxic cells near {row.frac_hypoxic_mal_near:.3f}, "
            f"far {row.frac_hypoxic_mal_far:.3f}")
    return lines


def hypoxia_atlas5k(lines):
    """Hypoxic malignant state and the hypoxia gradient of the 5K atlas cores."""
    sections = pd.read_csv(results_path("insitu", "sections.csv")).set_index("sample_id")
    atlas = pd.read_csv(data_path("xenium_atlas", "annotation_cells.csv.gz"),
                        usecols=["sample_id", "level1", "level3"])
    profiles = pd.read_csv(results_path("insitu", "dist_atlas5k_gene_profiles.csv"))
    hypoxia_genes = [g for g in HYPOXIA_ATLAS if g in profiles.columns]

    def weighted_mean(frame):
        if frame.n.sum() < 50:
            return np.nan
        return (frame[hypoxia_genes].sum(1) * frame.n).sum() / frame.n.sum()

    rows = []
    for sample, core in atlas.groupby("sample_id"):
        malignant = core[core.level1 == "Malignant"]
        if len(malignant) < 100 or sample not in sections.index:
            continue
        core_profile = profiles[(profiles.sample_id == sample)
                                & profiles.label.isin(MALIGNANT_ATLAS)]
        near = weighted_mean(core_profile[core_profile.bin_hi <= 30])
        far = weighted_mean(core_profile[core_profile.bin_lo >= 100])
        ratio = (np.log2((far + 1e-3) / (near + 1e-3))
                 if np.isfinite(near) and np.isfinite(far) else np.nan)
        rows.append(dict(sample_id=sample, patient=sections.loc[sample, "patient"],
                         timepoint=sections.loc[sample, "timepoint"],
                         days=sections.loc[sample, "days_after_surgery"],
                         region=sections.loc[sample, "region"],
                         diagnosis=sections.loc[sample, "diagnosis"],
                         qc=sections.loc[sample, "qc"], n_malignant=len(malignant),
                         hypoxic_share=(malignant.level3 == "Hypoxic").mean(),
                         hyp_near=near, hyp_far=far, log2_far_over_near=ratio))
    cores = pd.DataFrame(rows)
    cores = cores[cores.diagnosis.astype(str).str.startswith("GBM")
                  & ~cores.qc.astype(str).str.startswith("fail")]
    cores.to_csv(results_path("insitu", "hypoxia_atlas5k_cores.csv"), index=False)

    lines.append(f"\n## 5K atlas ({len(cores)} GBM cores): hypoxic malignant state and "
                 f"hypoxia genes ({', '.join(hypoxia_genes)}) near versus far from vessels\n")
    for column in ["hypoxic_share", "log2_far_over_near"]:
        for region in ["tumor", "infiltration"]:
            paired = (cores[(cores.region == region)
                            & cores.timepoint.isin(["initial", "recurrence"])]
                      .groupby(["patient", "timepoint"])[column].mean().unstack().dropna())
            if len(paired) < 3:
                continue
            delta = paired.recurrence - paired.initial
            p = stats.wilcoxon(delta).pvalue if len(delta) >= 5 else np.nan
            lines.append(
                f"- {column} / {region}: paired n = {len(delta)}, "
                f"{int((delta > 0).sum())} up, median delta {delta.median():+.3f}, "
                f"Wilcoxon p = {p:.3g}; initial median {paired.initial.median():.3f}, "
                f"recurrence {paired.recurrence.median():.3f}")
        initial = cores[cores.timepoint == "initial"][column].dropna()
        recurrence = cores[cores.timepoint == "recurrence"][column].dropna()
        p = stats.mannwhitneyu(initial, recurrence).pvalue
        lines.append(f"- {column} all cores: initial median {initial.median():.3f} "
                     f"(n={len(initial)}), recurrence {recurrence.median():.3f} "
                     f"(n={len(recurrence)}), MWU p = {p:.3g}")
    higher_far = int((cores.log2_far_over_near > 0).sum())
    lines.append(f"- gradient sign: {higher_far} of "
                 f"{int(cores.log2_far_over_near.notna().sum())} cores have higher hypoxia "
                 f"far from vessels than near")
    return lines


def neuron_neighbourhoods(cells):
    """Composition of the 15 nearest labelled neighbours of each neuron, and its enrichment."""
    per_cell, enrichment = [], []
    for sample, section in cells.groupby("sample_id"):
        label = section.cls2.values
        labelled = label != "Unassigned"
        xy = section[["x", "y"]].values
        tree = cKDTree(xy[labelled])
        labels = label[labelled]
        is_neuron = section.neuron_final.values
        if is_neuron.sum() == 0:
            continue
        _, idx = tree.query(xy[is_neuron], k=NEIGHBOURS_K + 1)
        neighbours = labels[idx[:, 1:]]  # the neuron itself is labelled and is dropped here
        zones = section.zone.values[is_neuron]
        cell_ids = section.cell_id.values[is_neuron]
        for i, (zone, row) in enumerate(zip(zones, neighbours)):
            fractions = pd.Series(row).value_counts() / NEIGHBOURS_K
            per_cell.append(dict(sample_id=sample, zone=zone, cell_id=cell_ids[i],
                                 **fractions.to_dict()))
        # reference: non-neuronal labelled cells of the same zone and section
        rng = np.random.default_rng(0)
        for zone in np.unique(zones):
            pool = np.where(labelled & (section.zone.values == zone) & ~is_neuron)[0]
            if len(pool) < MIN_REFERENCE_CELLS:
                continue
            drawn = rng.choice(pool, min(REFERENCE_POOL, len(pool)), replace=False)
            _, ref_idx = tree.query(xy[drawn], k=NEIGHBOURS_K + 1)
            reference = pd.Series(labels[ref_idx[:, 1:]].ravel()).value_counts(normalize=True)
            observed = pd.Series(neighbours[zones == zone].ravel()).value_counts(
                normalize=True)
            for label_name in sorted(set(reference.index) | set(observed.index)):
                enrichment.append(dict(
                    sample_id=sample, zone=zone, n_neurons=int((zones == zone).sum()),
                    neighbour=label_name, frac_neuron_nb=observed.get(label_name, 0),
                    frac_reference_nb=reference.get(label_name, 0),
                    log2_enrichment=np.log2((observed.get(label_name, 0) + 0.005)
                                            / (reference.get(label_name, 0) + 0.005))))
    per_cell = pd.DataFrame(per_cell).fillna(0)
    per_cell.to_csv(results_path("insitu", "neuron_neighbourhood_percell.csv"), index=False)
    composition = per_cell.groupby(["sample_id", "zone"]).mean(numeric_only=True)
    composition["n_neurons"] = per_cell.groupby(["sample_id", "zone"]).size()
    composition.to_csv(results_path("insitu", "neuron_neighbourhood_composition.csv"))
    pd.DataFrame(enrichment).to_csv(
        results_path("insitu", "neuron_neighbourhood_enrichment.csv"), index=False)
    big = composition[composition.n_neurons >= 10]
    print("mean neighbourhood composition (sections/zones with >= 10 neurons):")
    print(big[[c for c in big.columns if c != "n_neurons"]].T.round(2)
          .loc[lambda t: t.max(1) > 0.02].to_string())
    return composition


def neuron_programmes(cells, counts, genes, gene_index):
    """Programme scores of the neurons and the edge-versus-core contrasts."""
    is_neuron = cells.neuron_final.values
    index = np.where(is_neuron)[0]
    total = np.asarray(counts.sum(1)).ravel()
    expression = (sp.diags(100.0 / np.maximum(total[index], 1))
                  @ counts[index]).log1p().toarray()
    neurons = cells.iloc[index].copy().reset_index(drop=True)
    for name, gene_set in NEURON_PROGRAMMES.items():
        ids = [gene_index[g] for g in gene_set if g in gene_index]
        neurons[name] = expression[:, ids].mean(1)
        print(f"{name}: {[genes[i] for i in ids]}")
    keys = ["sample_id", "condition", "days", "zone"]
    grouped = neurons.groupby(keys)[list(NEURON_PROGRAMMES)].median()
    grouped["n"] = neurons.groupby(keys).size()
    grouped.to_csv(results_path("insitu", "neuron_programmes_by_section_zone.csv"))
    print("\nprogramme medians by section and zone:")
    print(grouped[grouped.n >= 10].round(3).to_string())

    section = neurons[neurons.sample_id == MAIN_SECTION]
    edge = section[section.zone == "infiltrative edge"]
    core = section[section.zone == "tumour core"]
    rows = []
    for name in NEURON_PROGRAMMES:
        p = stats.mannwhitneyu(edge[name], core[name], alternative="two-sided").pvalue
        rho, rho_p = stats.spearmanr(section[name], section.f_tumour100)
        rows.append(dict(programme=name, n_edge=len(edge), n_core=len(core),
                         median_edge=edge[name].median(), median_core=core[name].median(),
                         cliff_delta_edge_vs_core=cliffs_delta(edge[name], core[name]),
                         p=p, spearman_vs_tumour_fraction=rho, p_spearman=rho_p))
    result = pd.DataFrame(rows)
    result["q"] = fdr(result.p)
    result.to_csv(results_path("insitu", "programmes_edge_vs_core.csv"), index=False)
    print(f"\nneurons of {MAIN_SECTION}, edge versus core:")
    print(result.round(4).to_string())

    in_section = (neurons.sample_id == MAIN_SECTION).values
    edge_expression = expression[in_section & (neurons.zone == "infiltrative edge").values]
    core_expression = expression[in_section & (neurons.zone == "tumour core").values]
    rows = []
    for j, gene in enumerate(genes):
        a, b = edge_expression[:, j], core_expression[:, j]
        if (a > 0).mean() < 0.1 and (b > 0).mean() < 0.1:
            continue
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append(dict(gene=gene, mean_edge=a.mean(), mean_core=b.mean(),
                         frac_edge=(a > 0).mean(), frac_core=(b > 0).mean(),
                         log2FC=np.log2((np.expm1(a).mean() + 0.01)
                                        / (np.expm1(b).mean() + 0.01)),
                         cliff=cliffs_delta(a, b), p=p))
    de = pd.DataFrame(rows)
    de["q"] = fdr(de.p)
    de = de.sort_values("p")
    de.to_csv(results_path("insitu", "genes_edge_vs_core_neurons.csv"), index=False)
    print(f"\ntop genes, edge versus core neurons ({MAIN_SECTION}):")
    print(de.head(25).round(3).to_string())
    neurons.to_parquet(results_path("insitu", "neurons_scored.parquet"), index=False)


def main():
    lines = ["# Hypoxia, glycolysis and neuronal programmes\n"]
    lines = hypoxia_xenium338(lines)
    lines = hypoxia_atlas5k(lines)
    text = "\n".join(lines)
    results_path("insitu", "stats_hypoxia.md").write_text(text)
    print(text)

    cells = pd.read_parquet(results_path("insitu", "cells_annotated.parquet"))
    counts, genes, gene_index = load_counts(len(cells))
    neuron_neighbourhoods(cells)
    neuron_programmes(cells, counts, genes, gene_index)


if __name__ == "__main__":
    main()
