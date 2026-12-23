"""Pseudobulk every section x compartment and run prerank GSEA on the early and late contrasts.

Inputs:  visium_cohort (counts layer of the merged cohort h5ad),
         results/visium_human/compartment_spots.parquet,
         msigdb (h.all / c5.go.bp / c2.cp.reactome GMT files),
         enrichr_sets (enrichr_<library>_stroke_sets.json)
Outputs: results/visium_human/pseudobulk_counts.parquet, pseudobulk_meta.csv,
         gsea_compartments.csv, gsea_ranking_<compartment>_<contrast>.csv
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import json

import gseapy as gp
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy import stats

OUT = "visium_human"
BLOCK = 10000  # spots accumulated into the pseudobulk at a time
MIN_SPOTS = 20  # spots a section x compartment needs to enter a contrast
MIN_COUNTS, MIN_SECTIONS = 10, 3  # a gene needs >= 10 counts in >= 3 pseudobulk profiles
PERMUTATIONS, MIN_SIZE, MAX_SIZE, SEED, THREADS = 1000, 10, 600, 0, 8
MIN_OVERLAP = 10  # genes a set needs in the ranking to be tested
COMPARTMENTS = ["Neuron", "Astrocyte", "Oligodendrocyte", "Vascular", "Immune", "Tumour"]
INITIAL, EARLY, LATE = "initial", "early (7-10 d)", "late (>100 d)"

# curated GO BP and Reactome terms covering hypoxia, oxidative stress, respiration, glycolysis,
# lactate transport, the unfolded-protein response, axonogenesis, synaptic transmission and
# neuron death; all other tested sets are the 50 Hallmark sets and the brain-ischaemia sets
CURATED = [
    "GOBP_CELLULAR_RESPONSE_TO_HYPOXIA", "GOBP_RESPONSE_TO_HYPOXIA",
    "GOBP_CELLULAR_RESPONSE_TO_OXIDATIVE_STRESS", "GOBP_RESPONSE_TO_OXIDATIVE_STRESS",
    "GOBP_OXIDATIVE_PHOSPHORYLATION", "GOBP_AEROBIC_RESPIRATION",
    "GOBP_MITOCHONDRIAL_ELECTRON_TRANSPORT_NADH_TO_UBIQUINONE", "GOBP_GLYCOLYTIC_PROCESS",
    "GOBP_LACTATE_METABOLIC_PROCESS", "GOBP_LACTATE_TRANSMEMBRANE_TRANSPORT",
    "GOBP_MONOCARBOXYLIC_ACID_TRANSPORT",
    "GOBP_ENDOPLASMIC_RETICULUM_UNFOLDED_PROTEIN_RESPONSE", "GOBP_RESPONSE_TO_UNFOLDED_PROTEIN",
    "GOBP_AXONOGENESIS", "GOBP_AXON_REGENERATION", "GOBP_REGULATION_OF_NEURON_DEATH",
    "GOBP_NEURON_DEATH", "GOBP_CHEMICAL_SYNAPTIC_TRANSMISSION",
    "GOBP_REGULATION_OF_SYNAPTIC_PLASTICITY", "GOBP_RESPONSE_TO_WOUNDING",
    "GOBP_RESPONSE_TO_ISCHEMIA",
    "GOBP_INTRINSIC_APOPTOTIC_SIGNALING_PATHWAY_IN_RESPONSE_TO_HYPOXIA", "GOBP_GLIOGENESIS",
    "GOBP_NEURON_PROJECTION_REGENERATION", "REACTOME_CELLULAR_RESPONSE_TO_HYPOXIA",
    "REACTOME_RESPIRATORY_ELECTRON_TRANSPORT",
    "REACTOME_AEROBIC_RESPIRATION_AND_RESPIRATORY_ELECTRON_TRANSPORT", "REACTOME_GLYCOLYSIS",
    "REACTOME_UNFOLDED_PROTEIN_RESPONSE_UPR", "REACTOME_CELLULAR_RESPONSES_TO_STRESS",
    "REACTOME_NEURONAL_SYSTEM", "REACTOME_AXON_GUIDANCE",
]
ISCHAEMIA_LIBRARIES = ["DisGeNET", "Jensen_DISEASES"]
ISCHAEMIA_TERMS = ["Hypoxia-Ischemia, Brain", "Anoxia-Ischemia, Brain",
                   "Infarction, Middle Cerebral Artery", "Brain ischemia", "Brain infarction",
                   "Transient cerebral ischemia"]
MIN_ISCHAEMIA_GENES = 15


def read_gmt(path):
    """Gene-set name -> gene list from a GMT file."""
    with open(path) as fh:
        return {line.split("\t")[0]: [g for g in line.rstrip("\n").split("\t")[2:] if g]
                for line in fh}


def gene_sets():
    """Hallmark, the curated GO BP / Reactome terms and the brain-ischaemia sets."""
    hallmark = read_gmt(data_path("msigdb", "h.all.2024.1.Hs.gmt"))
    go_bp = read_gmt(data_path("msigdb", "c5.go.bp.2024.1.Hs.gmt"))
    reactome = read_gmt(data_path("msigdb", "c2.cp.reactome.2024.1.Hs.gmt"))
    sets = dict(hallmark)
    sets.update({k: go_bp[k] for k in CURATED if k in go_bp})
    sets.update({k: reactome[k] for k in CURATED if k in reactome})
    for library in ISCHAEMIA_LIBRARIES:
        exported = json.load(open(data_path("enrichr_sets", f"enrichr_{library}_stroke_sets.json")))
        for term in ISCHAEMIA_TERMS:
            if term in exported and len(exported[term]) >= MIN_ISCHAEMIA_GENES:
                sets[f"{library}: {term}"] = exported[term]
    return sets


def pseudobulk(keys):
    """Sum the cohort counts of every spot into its section x compartment profile."""
    with h5py.File(data_path("visium_cohort"), "r") as fh:
        obs = fh["obs"]["_index"][:].astype(str)
        var = fh["var"]["_index"][:].astype(str)
        key = pd.Series([keys.get(o) for o in obs], dtype="object")
        assigned = np.flatnonzero(key.notna())
        groups = pd.Categorical(key)
        design = sparse.csr_matrix(
            (np.ones(assigned.size), (assigned, groups.codes[assigned])),
            shape=(len(obs), len(groups.categories)))
        layer = fh["layers"]["counts"]
        indptr = layer["indptr"][:]
        total = np.zeros((len(groups.categories), var.size), dtype=np.float64)
        for start in range(0, len(obs), BLOCK):
            stop = min(len(obs), start + BLOCK)
            lo, hi = indptr[start], indptr[stop]
            block = sparse.csr_matrix(
                (layer["data"][lo:hi], layer["indices"][lo:hi], indptr[start:stop + 1] - lo),
                shape=(stop - start, var.size))
            total += (design[start:stop].T @ block).toarray()
    return pd.DataFrame(total, index=groups.categories, columns=var)


def rank_welch(counts, keys_a, keys_b):
    """Rank genes by the Welch t statistic of group a against group b on log2 CPM."""
    profiles = pd.concat([counts.loc[keys_a], counts.loc[keys_b]])
    expressed = (profiles >= MIN_COUNTS).sum(0) >= MIN_SECTIONS
    profiles = profiles.loc[:, expressed]
    cpm = np.log2(profiles.div(profiles.sum(1), axis=0) * 1e6 + 1)
    a, b = cpm.loc[keys_a], cpm.loc[keys_b]
    t, p = stats.ttest_ind(a, b, axis=0, equal_var=False)
    return (pd.DataFrame({"t": t, "log2FC": (a.mean(0) - b.mean(0)).values, "p": p},
                         index=cpm.columns).dropna().sort_values("t", ascending=False))


def prerank(ranking, label, sets):
    """gseapy prerank on the Welch t ranking, restricted to sets with enough genes ranked."""
    ranked = ranking["t"].rename_axis("gene").reset_index()
    ranked.columns = ["gene", "score"]
    tested = {k: v for k, v in sets.items()
              if len(set(v) & set(ranking.index)) >= MIN_OVERLAP}
    result = gp.prerank(rnk=ranked, gene_sets=tested, permutation_num=PERMUTATIONS,
                       min_size=MIN_SIZE, max_size=MAX_SIZE, seed=SEED, threads=THREADS,
                       outdir=None, verbose=False).res2d
    result["contrast"] = label
    return (result[["contrast", "Term", "NES", "FDR q-val", "NOM p-val", "Lead_genes"]]
            .rename(columns={"FDR q-val": "FDR", "NOM p-val": "p"}))


# --- pseudobulk profiles -----------------------------------------------------------
spots = pd.read_parquet(results_path(OUT, "compartment_spots.parquet"),
                        columns=["obs_name", "Sample_ID", "compartment", "group", "patient",
                                 "timepoint"])
spots["key"] = spots.Sample_ID.astype(str) + "|" + spots.compartment.astype(str)
counts = pseudobulk(dict(zip(spots.obs_name.astype(str), spots.key)))
counts.to_parquet(results_path(OUT, "pseudobulk_counts.parquet"))

meta = spots.groupby(["Sample_ID", "compartment"]).agg(
    n_spots=("obs_name", "size"), group=("group", "first"), patient=("patient", "first"),
    days=("timepoint", "first")).reset_index()
meta["key"] = meta.Sample_ID + "|" + meta.compartment
meta.to_csv(results_path(OUT, "pseudobulk_meta.csv"), index=False)
print(f"pseudobulk profiles: {counts.shape[0]} x {counts.shape[1]} genes")

# --- GSEA per compartment ------------------------------------------------------------
sets = gene_sets()
print(f"gene sets: {len(sets)}")
meta = meta[meta.n_spots >= MIN_SPOTS]
results = []
for compartment in COMPARTMENTS:
    frame = meta[meta.compartment == compartment]
    initial = frame[frame.group == INITIAL].key.tolist()
    early = frame[frame.group == EARLY].key.tolist()
    late = frame[frame.group == LATE].key.tolist()
    if len(early) >= 2 and len(initial) >= 3:
        ranking = rank_welch(counts, early, initial)
        ranking.to_csv(results_path(OUT, f"gsea_ranking_{compartment}_early_vs_initial.csv"))
        results.append(prerank(ranking, f"{compartment}: {EARLY} vs {INITIAL}", sets))
        print(f"{compartment} early: {len(early)} vs {len(initial)} profiles", flush=True)
    # only the neuron compartment has enough late sections for the second contrast
    if compartment == "Neuron" and len(late) >= 3:
        ranking = rank_welch(counts, late, initial)
        ranking.to_csv(results_path(OUT, f"gsea_ranking_{compartment}_late_vs_initial.csv"))
        results.append(prerank(ranking, f"{compartment}: {LATE} vs {INITIAL}", sets))
gsea = pd.concat(results)
gsea.to_csv(results_path(OUT, "gsea_compartments.csv"), index=False)

for label, frame in gsea.groupby("contrast", sort=False):
    frame = frame.sort_values("NES")
    significant = frame[frame.FDR.astype(float) < 0.1]
    print(f"\n{label}: {len(significant)} sets at FDR < 0.1 of {len(frame)} tested")
    for row in pd.concat([significant.head(5), significant.tail(5)]).drop_duplicates().itertuples():
        print(f"- {row.Term}: NES {float(row.NES):+.2f}, FDR {float(row.FDR):.3g}")
