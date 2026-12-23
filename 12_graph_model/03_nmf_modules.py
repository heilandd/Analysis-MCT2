"""Factorises the subgraph pseudobulk profiles into gene modules, associates the module activity
of each section with the time groups and with the predicted time, and tests the top genes of each
module for pathway enrichment.

Inputs:
    visium_subgraph_pseudobulk  AnnData of the subgraph pseudobulk profiles, with obs columns
        Sample_ID, timepoint (predicted time of the stored model) and time_real (days)
    msigdb_hallmark_gmt         Hallmark gene sets in GMT format
Outputs:
    results/graph_model/nmf_module_activity.csv   module share per subgraph
    results/graph_model/nmf_top_genes.csv         top genes per module
    results/graph_model/nmf_module_traits.csv     module-trait association per module
    results/graph_model/nmf_enrichment.csv        pathway enrichment of the top genes
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import warnings

import anndata as ad
import gseapy as gp
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.decomposition import NMF

N_MODULES = 30
N_HVG = 3000
NMF_MAX_ITER = 600
N_TOP_GENES = 200
N_TOP_GENES_REPORTED = 50
TARGET_SUM = 1e6
EARLY_DAYS_MAX = 100
N_PERMUTATIONS = 10000
SEED = 0
SAMPLE_SUFFIX = r"_(T|TC|R1|R2|R|ER|ER_LE|ER_ST)$"
MODULES = [f"M{i}" for i in range(N_MODULES)]


def module_activity(adata):
    """Non-negative factorisation of the highly variable genes into module shares per subgraph."""
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat")
    x = adata[:, adata.var.highly_variable].X
    x = x.toarray() if hasattr(x, "toarray") else x
    genes = adata.var_names[adata.var.highly_variable]
    nmf = NMF(n_components=N_MODULES, init="nndsvda", max_iter=NMF_MAX_ITER, random_state=SEED)
    w = nmf.fit_transform(x)
    activity = pd.DataFrame(w, index=adata.obs_names, columns=MODULES)
    activity = activity.div(activity.sum(1).replace(0, np.nan), axis=0)
    top = {m: list(genes[np.argsort(nmf.components_[i])[::-1][:N_TOP_GENES]])
           for i, m in enumerate(MODULES)}
    return activity, top


def section_activity(activity, obs):
    """Mean module share per section, with the patient and the time group."""
    activity = activity.copy()
    activity["Sample_ID"] = obs.Sample_ID.values
    activity["pred_time"] = obs.timepoint.values
    activity["days"] = obs.time_real.values
    sections = activity.groupby("Sample_ID").mean(numeric_only=True).reset_index()
    sections["patient"] = sections.Sample_ID.str.replace(SAMPLE_SUFFIX, "", regex=True)
    sections["group"] = np.where(sections.days == 0, "initial",
                                 np.where(sections.days <= EARLY_DAYS_MAX, "early", "late"))
    return activity, sections


def permutation_pvalues(sections, module, rng, n_permutations=N_PERMUTATIONS):
    """Permutation p of the Kruskal statistic and of the early-vs-initial rank-sum statistic."""
    values = sections[module].values
    groups = sections.group.values
    masks = {g: groups == g for g in ("initial", "early", "late")}
    observed_h = stats.kruskal(*[values[masks[g]] for g in masks]).statistic
    observed_u = stats.mannwhitneyu(values[masks["early"]], values[masks["initial"]]).statistic
    n_early, n_initial = masks["early"].sum(), masks["initial"].sum()
    centre = n_early * n_initial / 2
    hits_h = 0
    hits_u = 0
    for _ in range(n_permutations):
        permuted = rng.permutation(groups)
        m = {g: permuted == g for g in masks}
        h = stats.kruskal(*[values[m[g]] for g in m]).statistic
        u = stats.mannwhitneyu(values[m["early"]], values[m["initial"]]).statistic
        hits_h += h >= observed_h
        hits_u += abs(u - centre) >= abs(observed_u - centre)
    return ((hits_h + 1) / (n_permutations + 1), (hits_u + 1) / (n_permutations + 1))


def module_traits(sections, rng):
    """Group medians, group comparisons and the correlation with time, per module."""
    rows = []
    for module in MODULES:
        initial = sections[sections.group == "initial"][module]
        early = sections[sections.group == "early"][module]
        late = sections[sections.group == "late"][module]
        recurrent = sections[sections.days > 0]
        rho_days, p_days = stats.spearmanr(recurrent[module], np.log1p(recurrent.days))
        p_perm_kruskal, p_perm_early = permutation_pvalues(sections, module, rng)
        rows.append({
            "module": module,
            "med_initial": initial.median(), "med_early": early.median(),
            "med_late": late.median(),
            "p_early_vs_initial": stats.mannwhitneyu(early, initial).pvalue,
            "p_late_vs_initial": stats.mannwhitneyu(late, initial).pvalue,
            "p_early_vs_late": stats.mannwhitneyu(early, late).pvalue,
            "kruskal_p": stats.kruskal(initial, early, late).pvalue,
            "p_perm_kruskal": p_perm_kruskal,
            "p_perm_early_vs_initial": p_perm_early,
            "rho_pred_time": stats.spearmanr(sections[module], sections.pred_time)[0],
            "rho_logdays_rec": rho_days, "p_logdays_rec": p_days,
        })
    return pd.DataFrame(rows).sort_values("kruskal_p")


def enrichment(top, background, gmt):
    """Over-representation of the top genes of every module in the Hallmark sets."""
    columns = ["module", "Term", "Adjusted P-value", "Odds Ratio", "Overlap", "Genes"]
    results = []
    for module, genes in top.items():
        try:
            enriched = gp.enrich(gene_list=genes, gene_sets=str(gmt), background=background,
                                 outdir=None, verbose=False).results
        except Exception as exc:  # a module whose genes miss the background entirely
            print(f"  {module}: no enrichment ({exc})")
            continue
        enriched["module"] = module
        results.append(enriched[columns])
    return pd.concat(results) if results else pd.DataFrame(columns=columns)


def main():
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    adata = ad.read_h5ad(data_path("visium_subgraph_pseudobulk"))
    print(f"{adata.n_obs} subgraph profiles, {adata.n_vars} genes")

    activity, top = module_activity(adata)
    activity, sections = section_activity(activity, adata.obs)
    activity.to_csv(results_path("graph_model", "nmf_module_activity.csv"))
    pd.DataFrame({m: genes[:N_TOP_GENES_REPORTED] for m, genes in top.items()}).to_csv(
        results_path("graph_model", "nmf_top_genes.csv"), index=False
    )

    traits = module_traits(sections, rng)
    traits.to_csv(results_path("graph_model", "nmf_module_traits.csv"), index=False)

    enriched = enrichment(top, list(adata.var_names), data_path("msigdb_hallmark_gmt"))
    enriched.to_csv(results_path("graph_model", "nmf_enrichment.csv"), index=False)

    print("sections per group:")
    print(sections.group.value_counts().to_string())
    significant = traits[traits.kruskal_p < 0.05]
    print(f"\n{len(significant)} of {N_MODULES} modules with Kruskal p < 0.05:")
    reported = ["module", "med_initial", "med_early", "med_late", "kruskal_p",
                "p_perm_kruskal", "p_perm_early_vs_initial"]
    print(significant[reported].round(4).to_string(index=False))
    print(f"\n{len(enriched)} enrichment results, "
          f"{int((enriched['Adjusted P-value'] < 0.05).sum())} at adjusted p < 0.05")


if __name__ == "__main__":
    main()
