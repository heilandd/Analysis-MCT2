"""Programmes of the Xenium 5K atlas cores: every cell class against normal brain, and the
neurons against their local malignant burden, with a transcript-spillover control.

Scores are set counts per 100 transcripts per cell, averaged per core and class over cores
with at least 30 cells of that class; tumour and infiltration cores are compared with
normal-brain cores and, paired by patient, recurrence with initial resection. For the neurons
the local malignant fraction within 100 um bins each cell as uninfiltrated (< 5 %), low
(5-30 %) or high (> 30 %), programme scores are the mean log counts per 100 transcripts, and
the genes raised in infiltrated neurons are only accepted when malignant cells do not express
them more strongly than uninfiltrated neurons do, which excludes misassigned transcripts.

Inputs:  xenium_atlas, results/insitu/sections.csv
Outputs: results/insitu/atlas5k_celltype_scores.csv, atlas5k_celltype_effects.csv,
         stats_atlas5k_celltype.md, atlas_cores_neurons.csv,
         atlas_level2_mean_expression.csv, atlas_neurons_scored.parquet,
         atlas_neuron_programmes_per_core.csv, atlas_neuron_programmes_core_contrasts.csv,
         atlas_neuron_programme_vs_malignant_fraction_per_core.csv,
         atlas_neuron_programme_vs_malignant_fraction_summary.csv,
         atlas_genes_infiltrated_vs_uninfiltrated_neurons.csv,
         atlas_activity_induced_state_per_core.csv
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
from scipy import stats
from scipy.spatial import cKDTree

from common.stats import cliffs_delta, fdr

CHUNK = 50000
MIN_CELLS_PER_CLASS = 30
RADIUS_UM = 100
CLASSES = ["Neurons", "Astrocytes", "Oligodendrocytes", "OPCs", "Vascular-associated",
           "Myeloid", "Lymphocytes", "Malignant"]
# programmes scored per cell class on the 5K panel
CELLTYPE_SETS = {
    "hypoxia": ["CA9", "VEGFA", "SLC2A1", "NDRG1", "HK2", "PGK1", "LDHA", "PDK1", "EGLN3",
                "P4HA1", "BNIP3", "ADM"],
    "stress_injury": ["ATF3", "DDIT3", "CDKN1A", "NR4A1", "XBP1", "ATF4", "SOCS3", "BAX",
                      "BBC3", "PMAIP1"],
    "regeneration": ["GAP43", "SOX11", "GAL", "STMN2", "TUBB3"],
    "activity": ["NPAS4", "ARC", "BDNF", "EGR3", "NPTX2", "VGF", "SCG2"],
    "lactate": ["SLC16A1", "LDHA"],
}
# programmes scored on the atlas neurons (SLC16A7 is absent from the 5K panel)
NEURON_SETS = {
    "activity_IEG": ["NPAS4", "ARC", "BDNF", "NPTX2", "EGR3", "EGR2", "EGR4", "NR4A1",
                     "NR4A2", "NR4A3", "JUNB", "IER2", "HOMER1", "VGF", "FOSL2", "DUSP1",
                     "PTGS2", "BTG2"],
    "lactate_handling": ["SLC16A1", "LDHA", "PDK1", "BSG", "PFKFB3", "SLC2A1", "SLC2A3",
                         "HK2", "PKM", "ENO1", "ENO2", "PGK1", "ALDOA", "GAPDH", "TPI1",
                         "PGAM1"],
    "hypoxia": ["VEGFA", "CA9", "ADM", "BNIP3", "NDRG1", "HILPDA", "EPAS1", "ANKRD37",
                "P4HA1", "EGLN3", "BNIP3L", "DDIT4"],
    "oxphos_mito": ["NDUFA4", "COX4I1", "COX6C", "COX7C", "ATP5F1E", "UQCRB", "CYCS", "SDHB",
                    "ATP5MC3", "NDUFB9", "COX5A", "UQCRH"],
    "oxidative_stress": ["HMOX1", "PRDX2", "MGST1", "MT1G", "MT2A", "MT1X", "NUPR1", "IER3",
                         "SOD2", "TXNIP", "GPX1", "NQO1"],
    "neuronal_identity": ["SNAP25", "SLC17A7", "SYT1", "GAD1", "GAD2", "RBFOX3", "NEFL",
                          "NEFM", "CAMK2A", "SYP"],
}
REPORT_GENES = ["SLC16A1", "LDHA", "NPAS4", "ARC", "BDNF", "NPTX2", "EGR3", "PDK1", "HK2",
                "VEGFA"]
SHEET_COLUMNS = ["sample_id", "patient", "tumour_region", "primary_recurrence",
                 "recurrence_interval_d", "PFS1_d", "OS_d", "MGMT_promoter", "project"]


def celltype_programmes():
    """Programme scores per core and cell class, and the contrasts against normal brain."""
    genes = sorted(set(sum(CELLTYPE_SETS.values(), [])))
    with h5py.File(data_path("xenium_atlas", "atlas_annotated.h5ad"), "r") as handle:
        var = handle["var"]["_index"][:].astype(str)
        present = set(var)
        gene_index = {g: int(np.where(var == g)[0][0]) for g in genes if g in present}

        def column(key):
            entry = handle["obs"][key]
            if isinstance(entry, h5py.Group):
                return pd.Categorical.from_codes(entry["codes"][:],
                                                 entry["categories"][:].astype(str))
            return entry[:]

        obs = pd.DataFrame({k: column(k) for k in
                            ["sample_id", "patient", "group", "level1", "level2", "level3"]})
        obs["total_counts"] = handle["obs"]["total_counts"][:]
        layer = handle["layers"]["counts"]
        indptr = layer["indptr"][:]
        n_cells = len(obs)
        columns = np.array(list(gene_index.values()))
        order = np.argsort(columns)
        expression = np.zeros((n_cells, len(gene_index)), dtype=np.float32)
        for start in range(0, n_cells, CHUNK):
            end = min(n_cells, start + CHUNK)
            lo, hi = indptr[start], indptr[end]
            block = sp.csr_matrix((layer["data"][lo:hi], layer["indices"][lo:hi],
                                   indptr[start:end + 1] - lo),
                                  shape=(end - start, len(var)))
            expression[start:end] = block[:, columns[order]].toarray()
            print(f"read {end} / {n_cells}", flush=True)
        expression = expression[:, np.argsort(order)]
    frame = pd.DataFrame(expression, columns=list(gene_index.keys()))
    for name, gene_set in CELLTYPE_SETS.items():
        present_genes = [g for g in gene_set if g in frame]
        obs[name] = (frame[present_genes].sum(1).values
                     / np.maximum(obs.total_counts.values, 1) * 100)

    sections = pd.read_csv(results_path("insitu", "sections.csv")).set_index("sample_id")
    obs["cls"] = np.where(obs.level1 == "Malignant", "Malignant", obs.level2.astype(str))
    scores = obs.groupby(["sample_id", "cls"]).agg(
        n=("hypoxia", "size"),
        **{k: (k, "mean") for k in CELLTYPE_SETS}).reset_index()
    scores = scores[scores.n >= MIN_CELLS_PER_CLASS]
    scores["group"] = scores.sample_id.map(
        obs.groupby("sample_id").group.first().astype(str))
    for key, source in [("patient", "patient"), ("timepoint", "timepoint"),
                        ("days", "days_after_surgery"), ("region", "region")]:
        scores[key] = scores.sample_id.map(sections[source])
    scores["diagnosis"] = scores.sample_id.map(sections.diagnosis).astype(str)
    scores["qc"] = scores.sample_id.map(sections.qc).astype(str)
    scores.to_csv(results_path("insitu", "atlas5k_celltype_scores.csv"), index=False)

    normal = scores[scores.group.str.startswith("normal")]
    tumour = scores[scores.diagnosis.str.startswith("GBM")
                    & scores.region.isin(["tumor", "infiltration"])
                    & ~scores.qc.str.startswith("fail")]
    lines = ["# 5K atlas: programmes per cell class\n",
             f"normal-brain cores {normal.sample_id.nunique()}, GBM tumour/infiltration "
             f"cores {tumour.sample_id.nunique()}\n",
             "## GBM cores versus normal brain, per class (Cliff's delta over cores, MWU p)\n"]
    rows = []
    for name in CELLTYPE_SETS:
        parts = []
        for cls in CLASSES:
            a = tumour[tumour.cls == cls][name]
            b = normal[normal.cls == cls][name]
            if len(a) >= 3 and len(b) >= 3:
                delta = cliffs_delta(a, b)
                p = stats.mannwhitneyu(a, b).pvalue
                parts.append(f"{cls} delta={delta:+.2f} (p={p:.2g}; {a.median():.2f} vs "
                             f"{b.median():.2f})")
                rows.append(dict(score=name, cls=cls, contrast="GBM vs normal", delta=delta,
                                 p=p, med_gbm=a.median(), med_normal=b.median(), n_gbm=len(a),
                                 n_normal=len(b)))
            elif len(a) >= 3:
                parts.append(f"{cls} GBM median {a.median():.2f} (no normal)")
        lines.append(f"- {name}: " + "; ".join(parts))
    lines.append("\n## Recurrence versus initial (paired by patient, tumour cores)\n")
    for name in CELLTYPE_SETS:
        parts = []
        for cls in CLASSES:
            paired = (tumour[(tumour.cls == cls) & (tumour.region == "tumor")
                             & tumour.timepoint.isin(["initial", "recurrence"])]
                      .groupby(["patient", "timepoint"])[name].mean().unstack().dropna())
            if len(paired) < 3:
                continue
            delta = paired.recurrence - paired.initial
            p = stats.wilcoxon(delta).pvalue if len(delta) >= 5 else np.nan
            parts.append(f"{cls} n={len(delta)}, {int((delta > 0).sum())} up, "
                         f"delta={delta.median():+.2f} (p={p:.2g})")
            rows.append(dict(score=name, cls=cls, contrast="recurrence vs initial (paired)",
                             delta=delta.median(), p=p, n_gbm=len(delta),
                             n_normal=int((delta > 0).sum())))
        lines.append(f"- {name}: " + "; ".join(parts))
    pd.DataFrame(rows).to_csv(results_path("insitu", "atlas5k_celltype_effects.csv"),
                              index=False)
    text = "\n".join(lines)
    results_path("insitu", "stats_atlas5k_celltype.md").write_text(text)
    print(text)


def local_malignant_fraction(obs):
    """Share of malignant cells among the labelled cells within 100 um, per core."""
    obs["f_malignant100"] = np.nan
    obs["n100"] = 0
    for _, core in obs.groupby("sample_id"):
        labelled = core.level2.values != "Undefined"
        points = core[["x", "y"]].values
        tree = cKDTree(points[labelled])
        labels = core.level2.values[labelled]
        neighbours = tree.query_ball_point(points, RADIUS_UM)
        is_malignant = labels == "Malignant"
        obs.loc[core.index, "n100"] = [len(v) for v in neighbours]
        obs.loc[core.index, "f_malignant100"] = [
            is_malignant[v].mean() if len(v) else np.nan for v in neighbours]
    return obs


def core_contrasts(cores):
    """Region and time-point contrasts of the neuron programmes over TMA cores."""
    big = cores[cores.n_neurons >= 20]
    print("\ncores with >= 20 neurons by region and time point:")
    print(pd.crosstab(big.tumour_region, big.primary_recurrence))
    rows = []
    for name in NEURON_SETS:
        contrasts = [
            ("infiltration vs brain cores", big[big.tumour_region == "infiltration"][name],
             big[big.tumour_region == "brain"][name]),
            ("tumour vs brain cores", big[big.tumour_region == "tumor"][name],
             big[big.tumour_region == "brain"][name]),
            ("recurrence vs primary (all cores)",
             big[big.primary_recurrence == "recurrence"][name],
             big[big.primary_recurrence == "primary"][name]),
            ("recurrence vs primary (infiltration cores)",
             big[(big.primary_recurrence == "recurrence")
                 & (big.tumour_region == "infiltration")][name],
             big[(big.primary_recurrence == "primary")
                 & (big.tumour_region == "infiltration")][name]),
        ]
        for label, a, b in contrasts:
            if len(a) >= 3 and len(b) >= 3:
                rows.append(dict(programme=name, contrast=label, n_A=len(a), n_B=len(b),
                                 median_A=a.median(), median_B=b.median(),
                                 cliff_delta=cliffs_delta(a, b),
                                 p=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue))
    result = pd.DataFrame(rows)
    result["q"] = fdr(result.p)
    result.to_csv(results_path("insitu", "atlas_neuron_programmes_core_contrasts.csv"),
                  index=False)
    print("\ncore-level contrasts:")
    print(result.round(4).to_string())


def infiltration_de(neurons, expression, genes):
    """Genes separating neurons of infiltrated from neurons of uninfiltrated neighbourhoods."""
    high = neurons.infiltrated == "high (>30%)"
    low = neurons.infiltrated == "uninfiltrated (<5%)"
    expressed = np.asarray((expression > 0).mean(0)).ravel()
    keep = np.where(expressed >= 0.05)[0]
    a = expression[np.where(high)[0]][:, keep].toarray()
    b = expression[np.where(low)[0]][:, keep].toarray()
    print(f"\nneurons in high-infiltration neighbourhoods: {int(high.sum())}, "
          f"uninfiltrated: {int(low.sum())}")
    rows = []
    for j, gene_column in enumerate(keep):
        delta = (cliffs_delta(a[:, j][:4000], b[:, j][:4000]) if len(a) > 4000
                 else cliffs_delta(a[:, j], b[:, j]))
        rows.append(dict(gene=genes[gene_column], mean_hi=a[:, j].mean(),
                         mean_lo=b[:, j].mean(), frac_hi=(a[:, j] > 0).mean(),
                         frac_lo=(b[:, j] > 0).mean(),
                         log2FC=np.log2((np.expm1(a[:, j]).mean() + 0.01)
                                        / (np.expm1(b[:, j]).mean() + 0.01)),
                         cliff=delta,
                         p=stats.mannwhitneyu(a[:, j], b[:, j],
                                              alternative="two-sided").pvalue))
    de = pd.DataFrame(rows)
    de["q"] = fdr(de.p)
    de = de.sort_values("p")
    # replication: per-core mean difference for cores with >= 10 neurons in both bins
    differences = []
    for _, core in neurons.groupby("sample_id"):
        high_index = core.index[core.infiltrated == "high (>30%)"]
        low_index = core.index[core.infiltrated == "uninfiltrated (<5%)"]
        if len(high_index) >= 10 and len(low_index) >= 10:
            differences.append(np.asarray(expression[high_index][:, keep].mean(0)).ravel()
                               - np.asarray(expression[low_index][:, keep].mean(0)).ravel())
    differences = np.array(differences)
    print(f"cores with both bins: {len(differences)}")
    if len(differences) >= 3:
        de = de.set_index("gene")
        agreeing = (np.sign(differences)
                    == np.sign(de.loc[genes[keep], "log2FC"].values)).sum(0)
        de.loc[genes[keep], "n_cores_replicating"] = agreeing
        de.loc[genes[keep], "n_cores"] = len(differences)
        de = de.reset_index()
    return de


def spillover_control(de, counts, obs, genes):
    """Flag genes whose rise in infiltrated neurons could come from malignant transcripts."""
    total = np.asarray(counts.sum(1)).ravel()
    norm = (sp.diags(1e2 / np.maximum(total, 1)) @ counts).log1p().tocsr()
    categories = pd.Categorical(obs.level2.astype(str))
    indicator = sp.csr_matrix((np.ones(len(categories)),
                               (categories.codes, np.arange(len(categories)))),
                              shape=(len(categories.categories), len(categories)))
    per_class = np.asarray(indicator.sum(1)).ravel()
    mean = np.asarray((indicator @ norm).todense()) / per_class[:, None]
    profile = pd.DataFrame(mean.T, index=genes, columns=categories.categories)
    profile.to_csv(results_path("insitu", "atlas_level2_mean_expression.csv"))
    de["mean_malignant"] = profile.loc[de.gene, "Malignant"].values
    de["mean_neurons_all"] = profile.loc[de.gene, "Neurons"].values
    de["malignant_over_neuron_log2"] = np.log2((np.expm1(de.mean_malignant) + 0.01)
                                               / (np.expm1(de.mean_lo) + 0.01))
    de["spillover_robust_up"] = ((de.log2FC > 0.5) & (de.q < 0.05)
                                 & (de.malignant_over_neuron_log2 <= 0)
                                 & (de.n_cores_replicating >= 3))
    de["spillover_possible"] = (de.log2FC > 0) & (de.malignant_over_neuron_log2 > 1)
    columns = ["gene", "mean_hi", "mean_lo", "log2FC", "cliff", "q", "n_cores_replicating",
               "malignant_over_neuron_log2"]
    print("\nup in infiltrated neurons, replicated in >= 3 cores and not explicable by "
          "spillover:")
    print(de[de.spillover_robust_up].sort_values("log2FC", ascending=False).head(40)[columns]
          .round(3).to_string())
    print("\ndown in infiltrated neurons, replicated in >= 3 cores:")
    print(de[(de.log2FC < -0.5) & (de.q < 0.05) & (de.n_cores_replicating >= 3)]
          .sort_values("log2FC").head(30)[columns[:-1]].round(3).to_string())
    return de


def atlas_neurons():
    """Programmes of the atlas neurons against their local malignant burden."""
    sheet = pd.read_csv(data_path("xenium_atlas", "sample_sheet_xenium.csv"))
    with h5py.File(data_path("xenium_atlas", "atlas_annotated.h5ad"), "r") as handle:
        obs = read_elem(handle["obs"])
        var = read_elem(handle["var"])
        counts = read_elem(handle["layers"]["counts"]).tocsr()
        xy = read_elem(handle["obsm"]["spatial"])
    genes = np.array(var.index)
    gene_index = {g: i for i, g in enumerate(genes)}
    obs["x"] = xy[:, 0]
    obs["y"] = xy[:, 1]
    obs = obs.merge(sheet[SHEET_COLUMNS].rename(columns={"patient": "patient_sheet"}),
                    on="sample_id", how="left")
    print(f"cells {len(obs)} | level2 counts: {obs.level2.value_counts().to_dict()}")

    # one row per core: cells, neurons and malignant cells
    per_core = obs.groupby(["sample_id", "project", "tumour_region", "primary_recurrence",
                            "recurrence_interval_d"], dropna=False).agg(
        n_cells=("level2", "size"),
        n_neurons=("level2", lambda v: (v == "Neurons").sum()),
        n_malignant=("level2", lambda v: (v == "Malignant").sum())).reset_index()
    per_core.to_csv(results_path("insitu", "atlas_cores_neurons.csv"), index=False)

    obs = local_malignant_fraction(obs)
    index = np.where((obs.level2 == "Neurons").values)[0]
    total = np.asarray(counts.sum(1)).ravel()
    expression = (sp.diags(1e2 / np.maximum(total[index], 1)) @ counts[index]).log1p().tocsr()
    neurons = obs.iloc[index].copy().reset_index(drop=True)
    for name, gene_set in NEURON_SETS.items():
        ids = [gene_index[g] for g in gene_set if g in gene_index]
        neurons[name] = np.asarray(expression[:, ids].mean(1)).ravel()
        print(f"{name}: {[genes[i] for i in ids]}")
    for gene in REPORT_GENES:
        if gene in gene_index:
            neurons[gene] = np.asarray(expression[:, gene_index[gene]].todense()).ravel()
    neurons["infiltrated"] = pd.cut(
        neurons.f_malignant100, [-0.01, 0.05, 0.3, 1.0],
        labels=["uninfiltrated (<5%)", "low (5-30%)", "high (>30%)"])
    neurons.to_parquet(results_path("insitu", "atlas_neurons_scored.parquet"), index=False)

    keys = ["sample_id", "patient_sheet", "tumour_region", "primary_recurrence",
            "recurrence_interval_d", "project"]
    grouped = neurons.groupby(keys, dropna=False)
    cores = grouped[list(NEURON_SETS)].median()
    cores["n_neurons"] = grouped.size()
    cores["median_f_malignant100"] = grouped.f_malignant100.median()
    cores = cores.reset_index()
    cores.to_csv(results_path("insitu", "atlas_neuron_programmes_per_core.csv"), index=False)
    core_contrasts(cores)

    # within each core: programme against the local malignant fraction
    rows = []
    for sample, core in neurons.groupby("sample_id"):
        if len(core) < 30 or core.f_malignant100.std() == 0:
            continue
        for name in NEURON_SETS:
            rho, p = stats.spearmanr(core[name], core.f_malignant100)
            rows.append(dict(sample_id=sample, programme=name, n=len(core), rho=rho, p=p))
    correlations = pd.DataFrame(rows)
    correlations.to_csv(
        results_path("insitu", "atlas_neuron_programme_vs_malignant_fraction_per_core.csv"),
        index=False)
    summary = correlations.groupby("programme").agg(
        n_cores=("rho", "size"), median_rho=("rho", "median"),
        frac_positive=("rho", lambda v: (v > 0).mean()))
    summary["p_wilcoxon_rho_vs_0"] = [
        stats.wilcoxon(correlations[correlations.programme == p].rho).pvalue
        for p in summary.index]
    summary.to_csv(
        results_path("insitu", "atlas_neuron_programme_vs_malignant_fraction_summary.csv"))
    print("\nwithin-core Spearman of programme versus malignant fraction within 100 um:")
    print(summary.round(4).to_string())

    de = infiltration_de(neurons, expression, genes)
    de = spillover_control(de, counts, obs, genes)
    de.to_csv(results_path("insitu", "atlas_genes_infiltrated_vs_uninfiltrated_neurons.csv"),
              index=False)

    # share of neurons in the activity-induced state per core
    activity = neurons.level4.astype(str).str.contains("activity-induced")
    state = (neurons.assign(act=activity)
             .groupby(["sample_id", "tumour_region", "primary_recurrence"], dropna=False)
             .act.agg(["mean", "size"]).reset_index())
    state = state[state["size"] >= 20]
    state.to_csv(results_path("insitu", "atlas_activity_induced_state_per_core.csv"),
                 index=False)
    print("\nfraction of neurons in the activity-induced state per core, by region:")
    print(state.groupby("tumour_region")["mean"].describe().round(3).to_string())


def main():
    celltype_programmes()
    atlas_neurons()


if __name__ == "__main__":
    main()
